# Copyright (c) 2026 UnoC-727
# SPDX-License-Identifier: MIT

"""GLIC compatibility model for the official CVPR 2026 MSE checkpoints.

The graph feature aggregation and Haar-wavelet auxiliary transforms preserve
the author release's model arithmetic while using CompressAI's current
entropy-model and actual-coding APIs. The upstream MIT notice is retained in
``third_party/glic/LICENSE``.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, cast

import pywt
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from torch import Tensor

from compressai.entropy_models import EntropyBottleneck
from compressai.latent_codecs import (
    ChannelGroupsLatentCodec,
    CheckerboardLatentCodec,
    GaussianConditionalLatentCodec,
)
from compressai.latent_codecs.base import LatentCodec
from compressai.layers import (
    CheckerboardMaskedConv2d,
    sequential_channel_ramp,
    subpel_conv3x3,
)
from compressai.models.sensetime import Elic2022Official
from compressai.models.utils import conv
from compressai.ops import quantize_ste
from compressai.registry import register_model

__all__ = ["GLIC"]


class _LayerNormFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: Tensor, weight: Tensor, bias: Tensor, eps: float) -> Tensor:
        ctx.eps = eps
        _, channels, _, _ = x.size()
        mean = x.mean(1, keepdim=True)
        variance = (x - mean).pow(2).mean(1, keepdim=True)
        normalized = (x - mean) / (variance + eps).sqrt()
        ctx.save_for_backward(normalized, variance, weight)
        return weight.view(1, channels, 1, 1) * normalized + bias.view(
            1, channels, 1, 1
        )

    @staticmethod
    def backward(ctx, grad_output: Tensor):
        normalized, variance, weight = ctx.saved_tensors
        grad = grad_output * weight.view(1, -1, 1, 1)
        mean_grad = grad.mean(dim=1, keepdim=True)
        mean_grad_normalized = (grad * normalized).mean(dim=1, keepdim=True)
        grad_input = (
            1.0
            / torch.sqrt(variance + ctx.eps)
            * (grad - normalized * mean_grad_normalized - mean_grad)
        )
        return (
            grad_input,
            (grad_output * normalized).sum(dim=3).sum(dim=2).sum(dim=0),
            grad_output.sum(dim=3).sum(dim=2).sum(dim=0),
            None,
        )


class _LayerNorm2d(nn.Module):
    def __init__(self, channels: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        return _LayerNormFunction.apply(x, self.weight, self.bias, self.eps)


class _GatedFFN(nn.Module):
    def __init__(self, channels: int, expansion_factor: float = 4):
        super().__init__()
        hidden_channels = int(channels * expansion_factor)
        self.project_in = nn.Conv2d(
            channels, hidden_channels * 2, kernel_size=1, bias=False
        )
        self.project_out = nn.Conv2d(
            hidden_channels, channels, kernel_size=1, bias=False
        )

    def forward(self, x: Tensor) -> Tensor:
        x1, x2 = self.project_in(x).chunk(2, dim=1)
        return self.project_out(F.gelu(x1) * x2)


class _DepthwiseConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, slope: float = 0.01):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 1),
            nn.LeakyReLU(negative_slope=slope, inplace=True),
        )
        self.depth_conv = nn.Conv2d(
            in_channels, in_channels, 5, padding=2, groups=in_channels
        )
        self.conv2 = nn.Conv2d(in_channels, out_channels, 1)
        self.adaptor = (
            None
            if in_channels == out_channels
            else nn.Conv2d(in_channels, out_channels, 1)
        )

    def forward(self, x: Tensor) -> Tensor:
        identity = x if self.adaptor is None else self.adaptor(x)
        return self.conv2(self.depth_conv(self.conv1(x))) + identity


class _GatedTransformCNN(nn.Module):
    def __init__(
        self,
        dim: int,
        dim_out: int,
        expansion_factor: float = 4,
        **kwargs: Any,
    ):
        super().__init__()
        self.norm2 = _LayerNorm2d(dim_out)
        self.mixer = _DepthwiseConv(dim, dim_out)
        self.mlp = _GatedFFN(dim_out, expansion_factor=expansion_factor)

    def forward(self, x: Tensor) -> Tensor:
        x = self.mixer(x)
        return x + self.mlp(self.norm2(x))


class _OLP(nn.Module):
    """Author orthogonal-linear-projection layer used by the wavelet branch."""

    def __init__(self, in_features: int, out_dim: int, bias: bool = True):
        super().__init__()
        self.linear = nn.Linear(in_features, out_dim, bias=bias)
        self.in_dim = in_features
        self.out_dim = out_dim
        self.identity_matrix = torch.eye(min(in_features, out_dim))

    def loss(self) -> Tensor:
        kernel_matrix = self.linear.weight
        if self.in_dim > self.out_dim:
            gram_matrix = torch.mm(kernel_matrix, kernel_matrix.t())
        else:
            gram_matrix = torch.mm(kernel_matrix.t(), kernel_matrix)
        return F.mse_loss(gram_matrix, self.identity_matrix.to(gram_matrix.device))

    def forward(self, x: Tensor) -> Tensor:
        return self.linear(x)


class _DWTFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: Tensor, w_ll: Tensor, w_lh: Tensor, w_hl: Tensor, w_hh: Tensor):
        x = x.contiguous()
        ctx.save_for_backward(w_ll, w_lh, w_hl, w_hh)
        ctx.shape = x.shape
        channels = x.shape[1]
        padding = w_ll.shape[-1] // 4
        bands = [
            F.conv2d(
                x,
                weight.expand(channels, -1, -1, -1),
                stride=2,
                groups=channels,
                padding=padding,
            )
            for weight in (w_ll, w_lh, w_hl, w_hh)
        ]
        return torch.cat(bands, dim=1)

    @staticmethod
    def backward(ctx, grad_output: Tensor):
        grad_input = None
        if ctx.needs_input_grad[0]:
            w_ll, w_lh, w_hl, w_hh = ctx.saved_tensors
            batch, channels, height, width = ctx.shape
            grad_output = grad_output.view(batch, 4, -1, height // 2, width // 2)
            grad_output = grad_output.transpose(1, 2).reshape(
                batch, -1, height // 2, width // 2
            )
            filters = torch.cat([w_ll, w_lh, w_hl, w_hh], dim=0).repeat(
                channels, 1, 1, 1
            )
            grad_input = F.conv_transpose2d(
                grad_output,
                filters,
                stride=2,
                groups=channels,
                padding=w_ll.shape[-1] // 4,
            )
        return grad_input, None, None, None, None


class _IDWTFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: Tensor, filters: Tensor) -> Tensor:
        ctx.save_for_backward(filters)
        ctx.shape = x.shape
        batch, _, height, width = x.shape
        x = x.view(batch, 4, -1, height, width).transpose(1, 2)
        channels = x.shape[1]
        x = x.reshape(batch, -1, height, width)
        return F.conv_transpose2d(
            x, filters.repeat(channels, 1, 1, 1), stride=2, groups=channels
        )

    @staticmethod
    def backward(ctx, grad_output: Tensor):
        grad_input = None
        if ctx.needs_input_grad[0]:
            (filters,) = ctx.saved_tensors
            batch, channels, height, width = ctx.shape
            channels //= 4
            grad_output = grad_output.contiguous()
            w_ll, w_lh, w_hl, w_hh = torch.unbind(filters, dim=0)
            bands = [
                F.conv2d(
                    grad_output,
                    weight.unsqueeze(1).expand(channels, -1, -1, -1),
                    stride=2,
                    groups=channels,
                )
                for weight in (w_ll, w_lh, w_hl, w_hh)
            ]
            grad_input = torch.cat(bands, dim=1)
        return grad_input, None


class _DWT2d(nn.Module):
    def __init__(self, wave: str = "haar"):
        super().__init__()
        wavelet = pywt.Wavelet(wave)
        dec_hi = torch.tensor(wavelet.dec_hi[::-1])
        dec_lo = torch.tensor(wavelet.dec_lo[::-1])
        for name, first, second in (
            ("w_ll", dec_lo, dec_lo),
            ("w_lh", dec_lo, dec_hi),
            ("w_hl", dec_hi, dec_lo),
            ("w_hh", dec_hi, dec_hi),
        ):
            self.register_buffer(
                name,
                (first.unsqueeze(0) * second.unsqueeze(1))
                .unsqueeze(0)
                .unsqueeze(0)
                .to(torch.float32),
            )

    def forward(self, x: Tensor) -> Tensor:
        return _DWTFunction.apply(x, self.w_ll, self.w_lh, self.w_hl, self.w_hh)


class _IDWT2d(nn.Module):
    def __init__(self, wave: str = "haar"):
        super().__init__()
        wavelet = pywt.Wavelet(wave)
        rec_hi = torch.tensor(wavelet.rec_hi)
        rec_lo = torch.tensor(wavelet.rec_lo)
        filters = torch.cat(
            [
                (first.unsqueeze(0) * second.unsqueeze(1)).unsqueeze(0).unsqueeze(1)
                for first, second in (
                    (rec_lo, rec_lo),
                    (rec_lo, rec_hi),
                    (rec_hi, rec_lo),
                    (rec_hi, rec_hi),
                )
            ],
            dim=0,
        )
        self.register_buffer("filters", filters.to(torch.float32))

    def forward(self, x: Tensor) -> Tensor:
        return _IDWTFunction.apply(x, self.filters)


class _WLS(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.dwt = _DWT2d(wave="haar")
        self.OLP = _OLP(in_dim * 4, out_dim)
        self.scaling_factors = nn.Parameter(
            torch.cat(
                [
                    torch.zeros(1, 1, in_dim) + 0.5,
                    torch.zeros(1, 1, in_dim) + 0.5,
                    torch.zeros(1, 1, in_dim) + 0.5,
                    torch.zeros(1, 1, in_dim),
                ],
                dim=2,
            )
        )

    def forward(self, x: Tensor) -> Tensor:
        x = self.dwt(x)
        batch, _, height, width = x.shape
        x = x.view(batch, -1, height * width).permute(0, 2, 1)
        x = self.OLP(x * torch.exp(self.scaling_factors))
        return x.view(batch, height, width, -1).permute(0, 3, 1, 2)


class _IWLS(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.idwt = _IDWT2d(wave="haar")
        self.OLP = _OLP(in_dim, out_dim * 4)
        self.scaling_factors = nn.Parameter(
            torch.cat(
                [
                    torch.zeros(1, 1, out_dim) + 0.5,
                    torch.zeros(1, 1, out_dim) + 0.5,
                    torch.zeros(1, 1, out_dim) + 0.5,
                    torch.zeros(1, 1, out_dim),
                ],
                dim=2,
            )
        )

    def forward(self, x: Tensor) -> Tensor:
        batch, _, height, width = x.shape
        x = x.view(batch, -1, height * width).permute(0, 2, 1)
        x = self.OLP(x) / torch.exp(self.scaling_factors)
        x = x.view(batch, height, width, -1).permute(0, 3, 1, 2)
        return self.idwt(x)


def _cosine_similarity(
    x_sample: Tensor, y_sample: Tensor, graph: Optional[Tensor] = None
) -> Tensor:
    similarity = torch.einsum(
        "a b m c, a b n c -> a b m n",
        F.normalize(x_sample, dim=-1),
        F.normalize(y_sample, dim=-1),
    )
    if graph is not None:
        similarity = similarity + (-100.0) * (~graph)
    return similarity


def _local_sampling(
    x: Tensor,
    group_size: Tuple[int, int],
    unfold_dict: Optional[Mapping[str, Any]],
    output: int = 0,
    tensor_format: str = "bhwc",
):
    if output != 1:
        if tensor_format == "bhwc":
            grouped = rearrange(
                x,
                "b (numh sh) (numw sw) c -> (b numh numw) (sh sw) c",
                sh=group_size[0],
                sw=group_size[1],
            )
        else:
            grouped = rearrange(
                x,
                "b c (numh sh) (numw sw) -> (b numh numw) (sh sw) c",
                sh=group_size[0],
                sw=group_size[1],
            )
        if output == 0:
            return grouped

    if tensor_format == "bhwc":
        x = rearrange(x, "b h w c -> b c h w")
    if unfold_dict is None:
        raise ValueError("Local graph sampling requires an unfold specification.")
    sampled = rearrange(
        F.unfold(x, **unfold_dict),
        "b (c kh kw) locations -> (b locations) (kh kw) c",
        kh=unfold_dict["kernel_size"][0],
        kw=unfold_dict["kernel_size"][1],
    )
    if output == 1:
        return sampled
    assert grouped.size(0) == sampled.size(0)
    return grouped, sampled


def _global_sampling(
    x: Tensor,
    group_size: Tuple[int, int],
    sample_size: Optional[Tuple[int, int]],
    output: int = 0,
    tensor_format: str = "bhwc",
):
    if output != 1:
        if tensor_format == "bchw":
            grouped = rearrange(
                x,
                "b c (sh numh) (sw numw) -> (b numh numw) (sh sw) c",
                sh=group_size[0],
                sw=group_size[1],
            )
        else:
            grouped = rearrange(
                x,
                "b (sh numh) (sw numw) c -> (b numh numw) (sh sw) c",
                sh=group_size[0],
                sw=group_size[1],
            )
        if output == 0:
            return grouped

    if sample_size is None:
        raise ValueError("Global graph sampling requires a sample size.")
    if tensor_format == "bchw":
        sampled = rearrange(
            x,
            "b c (sh extrah numh) (sw extraw numw) -> b extrah numh extraw numw c sh sw",
            sh=sample_size[0],
            sw=sample_size[1],
            extrah=1,
            extraw=1,
        )
    else:
        sampled = rearrange(
            x,
            "b (sh extrah numh) (sw extraw numw) c -> b extrah numh extraw numw c sh sw",
            sh=sample_size[0],
            sw=sample_size[1],
            extrah=1,
            extraw=1,
        )
    _, _, numh, _, numw, channels, sample_h, sample_w = sampled.shape
    ratio_h = sample_size[0] // group_size[0]
    ratio_w = sample_size[1] // group_size[1]
    sampled = (
        sampled.expand(
            sampled.shape[0], ratio_h, numh, ratio_w, numw, channels, sample_h, sample_w
        )
        .reshape(-1, channels, sample_h * sample_w)
        .permute(0, 2, 1)
    )
    if output == 1:
        return sampled
    assert grouped.size(0) == sampled.size(0)
    return grouped, sampled


def _gaussian_blur(x: Tensor, kernel_size: int = 5, sigma: float = 1.0) -> Tensor:
    squeeze_channel = x.dim() == 3
    if squeeze_channel:
        x = x.unsqueeze(1)
    _, channels, _, _ = x.shape
    coordinates = torch.arange(kernel_size, device=x.device, dtype=x.dtype)
    coordinates = coordinates - (kernel_size - 1) / 2
    kernel = torch.exp(-0.5 * (coordinates / sigma) ** 2)
    kernel = kernel / kernel.sum()
    kernel_x = kernel.view(1, 1, 1, kernel_size).expand(channels, 1, 1, kernel_size)
    kernel_y = kernel.view(1, 1, kernel_size, 1).expand(channels, 1, kernel_size, 1)
    padding = kernel_size // 2
    x = F.conv2d(
        F.pad(x, (padding, padding, 0, 0), mode="replicate"), kernel_x, groups=channels
    )
    x = F.conv2d(
        F.pad(x, (0, 0, padding, padding), mode="replicate"), kernel_y, groups=channels
    )
    return x.squeeze(1) if squeeze_channel else x


def _sobel_gradients(x: Tensor, shape: Tuple[int, int]) -> Tensor:
    batch, _, channels = x.shape
    height, width = shape
    x = x.view(batch, height, width, channels).permute(0, 3, 1, 2)
    sobel_x = (
        torch.tensor(
            [[1, 0, -1], [2, 0, -2], [1, 0, -1]], dtype=x.dtype, device=x.device
        ).view(1, 1, 3, 3)
        / 4
    )
    sobel_y = (
        torch.tensor(
            [[1, 2, 1], [0, 0, 0], [-1, -2, -1]], dtype=x.dtype, device=x.device
        ).view(1, 1, 3, 3)
        / 4
    )
    sobel_x = sobel_x.repeat(channels, 1, 1, 1)
    sobel_y = sobel_y.repeat(channels, 1, 1, 1)
    x = F.pad(x, (1, 1, 1, 1), mode="replicate")
    gradient_x = F.conv2d(x, sobel_x, groups=channels)
    gradient_y = F.conv2d(x, sobel_y, groups=channels)
    magnitude = torch.sqrt(gradient_x.pow(2) + gradient_y.pow(2) + 1e-9)
    magnitude = _gaussian_blur(magnitude, kernel_size=3, sigma=0.8)
    return torch.sqrt((magnitude.pow(2)).mean(1))


class _DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: Tensor) -> Tensor:
        if not self.training or self.drop_prob == 0.0:
            return x
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        return x.div(keep_prob) * random_tensor.floor_()


class _GraphAggregator(nn.Module):
    def __init__(
        self,
        dim: int,
        window_size: Tuple[int, int],
        num_heads: int,
        unfold_dict: Mapping[str, Tuple[int, int]],
        bias: bool = True,
        inner_dim: Optional[int] = None,
    ):
        super().__init__()
        self.dim = dim
        self.group_size = window_size
        self.num_heads = num_heads
        self.inner_dim = inner_dim or dim
        self.unfold_dict = dict(unfold_dict)
        self.sample_size = self.unfold_dict["kernel_size"]
        self.graph_switch = True
        self.logit_scale = nn.Parameter(torch.log(10 * torch.ones((num_heads, 1, 1))))
        self.proj_group = nn.Linear(dim, self.inner_dim, bias=bias)
        self.proj_sample = nn.Linear(dim, self.inner_dim * 2, bias=bias)
        self.proj = nn.Linear(self.inner_dim, dim)
        self.cpb_mlp = nn.Sequential(
            nn.Linear(2, 512, bias=True),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_heads, bias=False),
        )

        relative_h = torch.arange(
            -(self.sample_size[0] - 1), self.group_size[0], dtype=torch.float32
        )
        relative_w = torch.arange(
            -(self.sample_size[1] - 1), self.group_size[1], dtype=torch.float32
        )
        relative_table = (
            torch.stack(torch.meshgrid(relative_h, relative_w, indexing="ij"))
            .permute(1, 2, 0)
            .contiguous()
            .unsqueeze(0)
        )
        relative_table[:, :, :, 0] /= self.group_size[0] - 1
        relative_table[:, :, :, 1] /= self.group_size[1] - 1
        relative_table *= 8
        relative_table = (
            torch.sign(relative_table)
            * torch.log2(torch.abs(relative_table) + 1.0)
            / math.log2(8)
        )
        self.register_buffer("relative_coords_table", relative_table)
        self.register_buffer("relative_position_index", self._relative_position_index())
        self.relative_position_bias_table: Optional[Tensor] = None

    def _relative_position_index(self) -> Tensor:
        group_h, group_w = self.group_size
        sample_h, sample_w = self.sample_size
        group_coords = torch.stack(
            torch.meshgrid(torch.arange(group_h), torch.arange(group_w), indexing="ij")
        ).flatten(1)
        sample_coords = torch.stack(
            torch.meshgrid(
                torch.arange(sample_h), torch.arange(sample_w), indexing="ij"
            )
        ).flatten(1)
        relative_coords = sample_coords[:, None, :] - group_coords[:, :, None]
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()
        relative_coords[:, :, 0] += group_h - sample_h + 1
        relative_coords[:, :, 0] *= group_w + sample_w - 1
        relative_coords[:, :, 1] += group_w - sample_w + 1
        return relative_coords.sum(-1)

    def _relative_position_bias(self) -> Tensor:
        if self.training and self.relative_position_bias_table is not None:
            self.relative_position_bias_table = None
        if not self.training and self.relative_position_bias_table is not None:
            bias_table = self.relative_position_bias_table
        else:
            bias_table = self.cpb_mlp(self.relative_coords_table).view(
                -1, self.num_heads
            )
        if not self.training and self.relative_position_bias_table is None:
            self.relative_position_bias_table = bias_table
        bias = bias_table[self.relative_position_index.view(-1)].view(
            self.group_size[0] * self.group_size[1],
            self.sample_size[0] * self.sample_size[1],
            -1,
        )
        return 16 * torch.sigmoid(bias.permute(2, 0, 1).contiguous()).unsqueeze(0)

    def _correlation(self, x1: Tensor, x2: Tensor, graph: Tensor) -> Tensor:
        if self.graph_switch:
            assert x1.size(-2) == graph.size(-2) and x2.size(-2) == graph.size(-1)
        scale = torch.exp(torch.clamp(self.logit_scale, max=4.6052))
        correlation = _cosine_similarity(x1, x2, graph if self.graph_switch else None)
        return F.softmax(correlation * scale + self._relative_position_bias(), dim=-1)

    def forward(
        self, x_complete: Tensor, graph: Tensor, sampling_method: int
    ) -> Tensor:
        if sampling_method == 0:
            x = _local_sampling(
                x_complete, self.group_size, None, output=0, tensor_format="bhwc"
            )
        else:
            x = _global_sampling(
                x_complete, self.group_size, None, output=0, tensor_format="bhwc"
            )
        batch_windows, tokens, _ = x.shape
        projected_dim = self.inner_dim
        x1 = rearrange(
            self.proj_group(x),
            "b n (heads c) -> b heads n c",
            b=batch_windows,
            n=tokens,
            heads=self.num_heads,
        )
        if sampling_method == 0:
            sampled = _local_sampling(
                self.proj_sample(x_complete),
                self.group_size,
                self.unfold_dict,
                output=1,
                tensor_format="bhwc",
            )
        else:
            sampled = _global_sampling(
                self.proj_sample(x_complete),
                self.group_size,
                self.sample_size,
                output=1,
                tensor_format="bhwc",
            )
        x2, features = rearrange(
            sampled,
            "b n (split heads c) -> split b heads n c",
            split=2,
            heads=self.num_heads,
            c=projected_dim // self.num_heads,
        )
        x = (self._correlation(x1, x2, graph) @ features).transpose(1, 2)
        return self.proj(x.reshape(batch_windows, tokens, projected_dim))


class _GraphDepthwiseFeedForward(nn.Module):
    def __init__(self, channels: int, expansion_factor: float):
        super().__init__()
        self.hidden_features = channels
        hidden_channels = int(channels * expansion_factor)
        self.project_in = nn.Conv2d(channels, hidden_channels * 2, 1, bias=False)
        self.conv = nn.Conv2d(
            hidden_channels * 2,
            hidden_channels * 2,
            3,
            padding=1,
            groups=hidden_channels * 2,
            bias=False,
        )
        self.project_out = nn.Conv2d(hidden_channels, channels, 1, bias=False)

    def forward(self, x: Tensor, x_size: Tuple[int, int]) -> Tensor:
        x = (
            x.transpose(1, 2)
            .view(x.shape[0], self.hidden_features, x_size[0], x_size[1])
            .contiguous()
        )
        x1, x2 = self.conv(self.project_in(x)).chunk(2, dim=1)
        x = self.project_out(F.gelu(x1) * x2)
        return x.flatten(2).transpose(1, 2).contiguous()


class _GraphAttentionLayer(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        unfold_dict: Mapping[str, Tuple[int, int]],
        window_size: int = 7,
        sampling_method: int = 0,
        expansion_factor: float = 4.0,
        bias: bool = True,
        drop_path: float = 0.0,
        inner_dim: Optional[int] = None,
    ):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.sampling_method = sampling_method
        self.norm1 = nn.LayerNorm(dim)
        self.grapher = _GraphAggregator(
            dim,
            window_size=(window_size, window_size),
            num_heads=num_heads,
            bias=bias,
            unfold_dict=unfold_dict,
            inner_dim=inner_dim,
        )
        self.drop_path = _DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = _GraphDepthwiseFeedForward(dim, expansion_factor=expansion_factor)

    def forward(
        self, x: Tensor, x_size: Tuple[int, int], graph: Tuple[Tensor, Tensor]
    ) -> Tensor:
        height, width = x_size
        batch, _, channels = x.shape
        shortcut = x
        x = x.view(batch, height, width, channels)
        x = self.grapher(
            self.norm1(x),
            graph=graph[self.sampling_method],
            sampling_method=self.sampling_method,
        )
        if self.sampling_method:
            x = rearrange(
                x,
                "(b numh numw) (sh sw) c -> b (sh numh sw numw) c",
                numh=height // self.window_size,
                numw=width // self.window_size,
                sh=self.window_size,
                sw=self.window_size,
            )
        else:
            x = rearrange(
                x,
                "(b numh numw) (sh sw) c -> b (numh sh numw sw) c",
                numh=height // self.window_size,
                numw=width // self.window_size,
                sh=self.window_size,
                sw=self.window_size,
            )
        x = shortcut + self.drop_path(x)
        return x + self.drop_path(self.mlp(self.norm2(x), x_size))


class _GraphLayerStack(nn.Module):
    def __init__(
        self,
        dim: int,
        depth: int,
        num_heads: int,
        window_size: int,
        stages: Sequence[str],
        unfold_dict: Mapping[str, Tuple[int, int]],
        mlp_ratio: float = 4.0,
        bias: bool = True,
        drop_path: float = 0.0,
        inner_dim: Optional[int] = None,
    ):
        super().__init__()
        if len(stages) < depth:
            raise ValueError("GLIC graph stages must cover every graph block.")
        methods = {"GN": 0, "GS": 1}
        try:
            self.blocks = nn.ModuleList(
                [
                    _GraphAttentionLayer(
                        dim=dim,
                        num_heads=num_heads,
                        window_size=window_size,
                        sampling_method=methods[stages[index]],
                        expansion_factor=mlp_ratio,
                        bias=bias,
                        drop_path=drop_path,
                        unfold_dict=unfold_dict,
                        inner_dim=inner_dim,
                    )
                    for index in range(depth)
                ]
            )
        except KeyError as error:
            raise ValueError(f"Unknown GLIC graph stage: {error.args[0]}") from error

    def forward(
        self, x: Tensor, x_size: Tuple[int, int], graph: Tuple[Tensor, Tensor]
    ) -> Tensor:
        for block in self.blocks:
            x = block(x, x_size, graph)
        return x


class _GFA(nn.Module):
    def __init__(
        self,
        dim: int,
        depth: int,
        num_heads: int,
        window_size: int,
        sample_size: int,
        graph_flags: bool,
        top_k: int,
        diff_scales: float,
        stages: Sequence[str],
        mlp_ratio: float = 4.0,
    ):
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.sample_size = sample_size
        self.padding_size = (sample_size - window_size) // 2
        self.unfold_dict = {
            "kernel_size": (sample_size, sample_size),
            "stride": (window_size, window_size),
            "padding": (self.padding_size, self.padding_size),
        }
        self.num_head = num_heads
        self.graph_flag = graph_flags
        self.top_k = top_k
        self.graph_switch = True
        self.diff_scale = diff_scales
        self.residual_group = _GraphLayerStack(
            dim=dim,
            depth=depth,
            num_heads=num_heads,
            window_size=window_size,
            mlp_ratio=mlp_ratio,
            unfold_dict=self.unfold_dict,
            stages=stages,
        )
        self.tensors: Optional[Tuple[Tensor, Tensor]] = None
        self.tolerance = 5

    @torch.no_grad()
    def _calculate_graph(
        self, x: Tensor, x_size: Tuple[int, int]
    ) -> Tuple[Tensor, Tensor]:
        if not self.graph_switch:
            raise RuntimeError("GLIC requires graph construction for this checkpoint.")
        if self.tensors is None:
            self.tensors = (
                torch.tensor(
                    [[0.5, 1.0, 0.0], [0.0, 0.0, 0.0], [0.5, 0.0, 1.0]],
                    dtype=torch.float32,
                    device=x.device,
                ),
                torch.tensor(
                    [[0.5, 0.0, 1.0], [0.5, 1.0, 0.0], [0.0, 0.0, 0.0]],
                    dtype=torch.float32,
                    device=x.device,
                ),
            )
        differences = _sobel_gradients(x, x_size)
        if self.diff_scale != 0:
            mean = differences.mean(dim=(-2, -1), keepdim=True)
            differences = mean + (differences - mean) / self.diff_scale
        local_differences = rearrange(
            differences,
            "b (numh wh) (numw ww) -> (b numh numw) (wh ww)",
            wh=self.window_size,
            ww=self.window_size,
        )
        global_differences = rearrange(
            differences,
            "b (sh numh) (sw numw) -> (b numh numw) (sh sw)",
            sh=self.window_size,
            sw=self.window_size,
        )
        return (
            self._calculate_graph_for_sampling(
                x, x_size, sampling_method=0, differences=local_differences
            ),
            self._calculate_graph_for_sampling(
                x, x_size, sampling_method=1, differences=global_differences
            ),
        )

    @torch.no_grad()
    def _calculate_graph_for_sampling(
        self,
        x: Tensor,
        x_size: Tuple[int, int],
        sampling_method: int,
        differences: Tensor,
    ) -> Tensor:
        x = rearrange(x, "b (h w) c -> b c h w", h=x_size[0], w=x_size[1])
        if sampling_method:
            x_sample, y_sample = _global_sampling(
                x,
                group_size=(self.window_size, self.window_size),
                sample_size=(self.sample_size, self.sample_size),
                output=2,
                tensor_format="bchw",
            )
        else:
            x_sample, y_sample = _local_sampling(
                x,
                group_size=(self.window_size, self.window_size),
                unfold_dict=self.unfold_dict,
                output=2,
                tensor_format="bchw",
            )
        assert x_sample.size(0) == y_sample.size(0)
        similarity = _cosine_similarity(
            x_sample.unsqueeze(1), y_sample.unsqueeze(1)
        ).squeeze(1)
        allocation = (
            (differences / differences.sum(dim=-1, keepdim=True))
            * similarity.size(1)
            * self.top_k
        )
        allocation = torch.clamp(allocation, 1, similarity.size(-1))
        min_bound = torch.min(similarity, dim=-1, keepdim=True)[0]
        max_bound = torch.ones_like(min_bound)
        threshold = torch.cat(
            [similarity.mean(dim=-1, keepdim=True), min_bound, max_bound], dim=-1
        )
        assert self.tensors is not None
        for _ in range(self.tolerance):
            allocated = (similarity > threshold[..., 0:1]).sum(dim=-1)
            threshold = torch.where(
                (allocated > allocation).unsqueeze(-1),
                threshold @ self.tensors[0],
                threshold @ self.tensors[1],
            )
        return (similarity > threshold[..., 0:1]).unsqueeze(1)

    def forward(self, x: Tensor, x_size: Tuple[int, int]) -> Tensor:
        x = x.flatten(2).transpose(1, 2)
        graph = self._calculate_graph(x, x_size)
        x = self.residual_group(x, x_size, graph)
        return x.transpose(1, 2).view(x.shape[0], self.dim, x_size[0], x_size[1])


class _GLICAnalysisTransform(nn.Module):
    def __init__(self, M: int = 320):
        super().__init__()
        embed_dim0, embed_dim1, embed_dim2 = 128, 192, 192
        self.AuxT_enc = nn.Sequential(
            _WLS(3, embed_dim0),
            _WLS(embed_dim0, embed_dim1),
            _WLS(embed_dim1, embed_dim2),
            _WLS(embed_dim2, M),
        )
        self.g1 = nn.Sequential(
            *[_GatedTransformCNN(embed_dim0, embed_dim0) for _ in range(3)]
        )
        self.g2 = _GFA(
            dim=embed_dim1,
            depth=5,
            num_heads=8,
            window_size=8,
            sample_size=16,
            graph_flags=True,
            top_k=64,
            diff_scales=1.5,
            stages=("GN", "GS", "GN", "GS", "GN", "GS"),
        )
        self.g3 = _GFA(
            dim=embed_dim2,
            depth=5,
            num_heads=8,
            window_size=8,
            sample_size=16,
            graph_flags=True,
            top_k=64,
            diff_scales=1.5,
            stages=("GN", "GS", "GN", "GS", "GN", "GS"),
            mlp_ratio=2,
        )
        self.down0 = nn.Conv2d(3, embed_dim0, 3, stride=2, padding=1)
        self.down1 = nn.Conv2d(embed_dim0, embed_dim1, 3, stride=2, padding=1)
        self.down2 = nn.Conv2d(embed_dim1, embed_dim2, 3, stride=2, padding=1)
        self.down3 = nn.Conv2d(embed_dim2, M, 3, stride=2, padding=1)

    def forward(self, x: Tensor) -> Tensor:
        auxiliary = x
        x = self.g1(self.down0(x))
        auxiliary = self.AuxT_enc[0](auxiliary)
        x = x + auxiliary
        x = self.down1(x)
        x = self.g2(x, x.shape[-2:])
        auxiliary = self.AuxT_enc[1](auxiliary)
        x = x + auxiliary
        x = self.down2(x)
        x = self.g3(x, x.shape[-2:])
        auxiliary = self.AuxT_enc[2](auxiliary)
        x = x + auxiliary
        x = self.down3(x)
        auxiliary = self.AuxT_enc[3](auxiliary)
        return x + auxiliary

    def forward_energy(self, x: Tensor) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        auxiliary = x
        energies = []
        x = self.g1(self.down0(x))
        auxiliary = self.AuxT_enc[0](auxiliary)
        x = x + auxiliary
        energies.append(x)
        x = self.down1(x)
        x = self.g2(x, x.shape[-2:])
        auxiliary = self.AuxT_enc[1](auxiliary)
        x = x + auxiliary
        energies.append(x)
        x = self.down2(x)
        x = self.g3(x, x.shape[-2:])
        auxiliary = self.AuxT_enc[2](auxiliary)
        x = x + auxiliary
        energies.append(x)
        x = self.down3(x)
        auxiliary = self.AuxT_enc[3](auxiliary)
        return (x + auxiliary, *energies)


class _GLICSynthesisTransform(nn.Module):
    def __init__(self, M: int = 320):
        super().__init__()
        embed_dim1, embed_dim2, embed_dim3 = 128, 192, 192
        self.AuxT_dec = nn.Sequential(
            _IWLS(M, embed_dim3),
            _IWLS(embed_dim3, embed_dim2),
            _IWLS(embed_dim2, embed_dim1),
            _IWLS(embed_dim1, 3),
        )
        self.g1 = _GFA(
            dim=embed_dim3,
            depth=5,
            num_heads=8,
            window_size=8,
            sample_size=16,
            graph_flags=True,
            top_k=64,
            diff_scales=1.5,
            stages=("GN", "GS", "GN", "GS", "GN", "GS"),
            mlp_ratio=2,
        )
        self.g2 = _GFA(
            dim=embed_dim2,
            depth=5,
            num_heads=8,
            window_size=8,
            sample_size=16,
            graph_flags=True,
            top_k=64,
            diff_scales=1.5,
            stages=("GN", "GS", "GN", "GS", "GN", "GS"),
        )
        self.g3 = nn.Sequential(
            *[_GatedTransformCNN(embed_dim1, embed_dim1) for _ in range(3)]
        )
        self.up0 = subpel_conv3x3(M, embed_dim3, 2)
        self.up1 = subpel_conv3x3(embed_dim3, embed_dim2, 2)
        self.up2 = subpel_conv3x3(embed_dim2, embed_dim1, 2)
        self.up3 = subpel_conv3x3(embed_dim1, 3, 2)

    def forward(self, x: Tensor) -> Tensor:
        auxiliary = x
        x = self.up0(x)
        x = self.g1(x, x.shape[-2:])
        auxiliary = self.AuxT_dec[0](auxiliary)
        x = x + auxiliary
        x = self.up1(x)
        x = self.g2(x, x.shape[-2:])
        auxiliary = self.AuxT_dec[1](auxiliary)
        x = x + auxiliary
        x = self.g3(self.up2(x))
        auxiliary = self.AuxT_dec[2](auxiliary)
        x = x + auxiliary
        x = self.up3(x)
        auxiliary = self.AuxT_dec[3](auxiliary)
        return x + auxiliary


class _GLICHyperLatentCodec(LatentCodec):
    """Released hyper branch that produces entropy parameters for ``y``."""

    def __init__(
        self,
        entropy_bottleneck: EntropyBottleneck,
        h_a: nn.Module,
        h_s: nn.Module,
        quantizer: str = "noise",
    ):
        super().__init__()
        self.entropy_bottleneck = entropy_bottleneck
        self.h_a = h_a
        self.h_s = h_s
        self.quantizer = quantizer

    def forward(self, y: Tensor) -> Dict[str, Any]:
        z = self.h_a(y)
        z_hat, z_likelihoods = self.entropy_bottleneck(z)
        if self.quantizer == "ste":
            medians = self.entropy_bottleneck._get_medians()
            z_hat = quantize_ste(z - medians) + medians
        return {"likelihoods": {"z": z_likelihoods}, "params": self.h_s(z_hat)}

    def compress(self, y: Tensor) -> Dict[str, Any]:
        z = self.h_a(y)
        shape = z.shape[1:]
        strings = self.entropy_bottleneck.compress(z)
        z_hat = self.entropy_bottleneck.decompress(strings, shape[1:])
        return {"strings": [strings], "shape": shape, "params": self.h_s(z_hat)}

    def decompress(
        self, strings: List[List[bytes]], shape: Tuple[int, ...], **kwargs: Any
    ) -> Dict[str, Any]:
        (z_strings,) = strings
        z_hat = self.entropy_bottleneck.decompress(z_strings, shape[1:])
        return {"params": self.h_s(z_hat)}


class _GLICHyperpriorLatentCodec(LatentCodec):
    """Keep the released pre-2025 ``hyper`` codec protocol and state layout.

    Newer :class:`HyperpriorLatentCodec` normalizes its side-information entry
    to ``z`` and expects that entry to return ``y_hat``. The official GLIC
    checkpoint instead stores a legacy ``hyper`` codec that returns entropy
    parameters directly. Keeping this narrow wrapper avoids changing either
    checkpoint keys or the author coding protocol.
    """

    def __init__(self, latent_codec: Mapping[str, LatentCodec]):
        super().__init__()
        required = {"y", "hyper"}
        missing = required.difference(latent_codec)
        if missing:
            raise KeyError(f"Missing GLIC latent codec entries: {sorted(missing)}")
        self.y = latent_codec["y"]
        self.hyper = latent_codec["hyper"]
        self.latent_codec = dict(latent_codec)

    def forward(self, y: Tensor) -> Dict[str, Any]:
        hyper_out = self.hyper(y)
        y_out = self.y(y, hyper_out["params"])
        return {
            "likelihoods": {
                "y": y_out["likelihoods"]["y"],
                "z": hyper_out["likelihoods"]["z"],
            },
            "y_hat": y_out["y_hat"],
        }

    def compress(self, y: Tensor) -> Dict[str, Any]:
        hyper_out = self.hyper.compress(y)
        y_out = self.y.compress(y, hyper_out["params"])
        [z_strings] = hyper_out["strings"]
        return {
            "strings": [*y_out["strings"], z_strings],
            "shape": {"y": y_out["shape"], "hyper": hyper_out["shape"]},
            "y_hat": y_out["y_hat"],
        }

    def decompress(
        self,
        strings: List[List[bytes]],
        shape: Mapping[str, Tuple[int, ...]],
        **kwargs: Any,
    ) -> Dict[str, Any]:
        *y_strings, z_strings = strings
        assert all(len(y_string) == len(z_strings) for y_string in y_strings)
        hyper_out = self.hyper.decompress([z_strings], tuple(shape["hyper"]))
        y_out = self.y.decompress(y_strings, tuple(shape["y"]), hyper_out["params"])
        return {"y_hat": y_out["y_hat"]}


class _ParameterAggregationBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        dim_out: int,
        expansion_factor: float = 4,
        **kwargs: Any,
    ):
        super().__init__()
        self.norm2 = _LayerNorm2d(dim_out)
        self.mixer = nn.Conv2d(dim, dim_out, kernel_size=1, stride=1)
        self.mlp = _GatedFFN(dim_out, expansion_factor=expansion_factor)

    def forward(self, x: Tensor) -> Tensor:
        x = self.mixer(x)
        return x + self.mlp(self.norm2(x))


@register_model("glic")
class GLIC(Elic2022Official):
    """Official GLIC MSE architecture with standard CompressAI coding."""

    def __init__(
        self,
        N: int = 192,
        M: int = 320,
        groups: Optional[Sequence[int]] = None,
        **kwargs: Any,
    ):
        if groups is not None and sum(groups) != M:
            raise ValueError("groups must sum to M for GLIC's latent channels.")
        super().__init__(N=N, M=M, groups=groups, **kwargs)
        self.g_a = _GLICAnalysisTransform(M=M)
        self.g_s = _GLICSynthesisTransform(M=M)

        h_a = nn.Sequential(
            conv(M, N, kernel_size=3, stride=1),
            _GatedTransformCNN(N, N, expansion_factor=2),
            _GatedTransformCNN(N, N, expansion_factor=2),
            conv(N, N, kernel_size=3, stride=2),
            _GatedTransformCNN(N, N, expansion_factor=2),
            _GatedTransformCNN(N, N, expansion_factor=2),
            conv(N, N, kernel_size=3, stride=2),
        )
        h_s = nn.Sequential(
            subpel_conv3x3(N, N, 2),
            _GatedTransformCNN(N, N, expansion_factor=2),
            _GatedTransformCNN(N, N, expansion_factor=2),
            subpel_conv3x3(N, N, 2),
            _GatedTransformCNN(N, N, expansion_factor=2),
            _GatedTransformCNN(N, N, expansion_factor=2),
            conv(N, N * 2, kernel_size=3, stride=1),
        )
        channel_context = {
            "y{}".format(index): sequential_channel_ramp(
                sum(self.groups[:index]),
                self.groups[index] * 2,
                min_ch=N,
                num_layers=3,
                make_layer=_GatedTransformCNN,
                make_act=nn.Identity,
                kernel_size=5,
                stride=1,
                padding=2,
            )
            for index in range(1, len(self.groups))
        }
        spatial_context = [
            CheckerboardMaskedConv2d(
                self.groups[index],
                self.groups[index] * 2,
                kernel_size=5,
                stride=1,
                padding=2,
            )
            for index in range(len(self.groups))
        ]
        parameter_aggregation = [
            sequential_channel_ramp(
                self.groups[index] * 2 + (index > 0) * self.groups[index] * 2 + N * 2,
                self.groups[index] * 2,
                min_ch=N * 2,
                num_layers=3,
                make_layer=_ParameterAggregationBlock,
                make_act=nn.Identity,
                kernel_size=1,
                stride=1,
                padding=0,
            )
            for index in range(len(self.groups))
        ]
        scctx = {
            "y{}".format(index): CheckerboardLatentCodec(
                latent_codec={"y": GaussianConditionalLatentCodec(quantizer="ste")},
                context_prediction=spatial_context[index],
                entropy_parameters=parameter_aggregation[index],
            )
            for index in range(len(self.groups))
        }
        self.latent_codec = _GLICHyperpriorLatentCodec(
            latent_codec={
                "y": ChannelGroupsLatentCodec(
                    groups=self.groups,
                    channel_context=channel_context,
                    latent_codec=scctx,
                ),
                "hyper": _GLICHyperLatentCodec(
                    entropy_bottleneck=EntropyBottleneck(N),
                    h_a=h_a,
                    h_s=h_s,
                    quantizer="ste",
                ),
            }
        )

    def ortho_loss(self) -> Tensor:
        return cast(
            Tensor,
            sum(module.loss() for module in self.modules() if isinstance(module, _OLP)),
        )

    def forward(self, x: Tensor) -> Dict[str, Tensor]:
        y = self.g_a(x)
        y_out = self.latent_codec(y)
        return {"x_hat": self.g_s(y_out["y_hat"]), "likelihoods": y_out["likelihoods"]}

    def energy(self, x: Tensor) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        return self.g_a.forward_energy(x)
