"""CMIC compatibility model for the released ICLR 2026 MSE checkpoints.

The official CMIC repository at revision ``3b013032928b38403cf2c10f02a764cf4f664fa4``
has no declared license file.  This module is a narrow compatibility
implementation, not a vendored copy: it uses CompressAI's entropy and coding
interfaces, shared ``OLP`` primitive, and generic PyWavelets Haar layers while
preserving the released checkpoint layout.  In particular, the legacy
``hyper`` latent-codec protocol and PascalCase AuxT attributes are intentional
state-dict compatibility boundaries, allowing the raw author checkpoints to
strict-load without a converter.

The CUDA selective-scan kernel is an optional CMIC runtime dependency.  It is
isolated in the ``lic-cmic`` UV dependency group and is only required when a
CMIC instance is constructed.
"""

from __future__ import annotations

import math

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, cast

import torch
import torch.nn as nn
import torch.nn.functional as F

from einops import rearrange, repeat
from torch import Tensor
from torch.nn.init import trunc_normal_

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
from compressai.layers.wave.pywavelets import PyWaveletsDWT2D, PyWaveletsIDWT2D
from compressai.models._helpers.auxt import OLP
from compressai.models.sensetime import Elic2022Official
from compressai.models.utils import conv, deconv
from compressai.ops import quantize_ste
from compressai.registry import register_model

try:
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
except (ImportError, OSError) as error:
    selective_scan_fn = None  # type: ignore[assignment]
    _MAMBA_IMPORT_ERROR = error
else:
    _MAMBA_IMPORT_ERROR = None


__all__ = ["CMIC"]


def _require_selective_scan():
    if selective_scan_fn is not None:
        return selective_scan_fn
    raise ModuleNotFoundError(
        "CMIC requires the optional Mamba selective-scan runtime. Install the "
        "isolated dependency group with `uv sync --group lic-cmic` (or run "
        "with `uv run --group lic-cmic`)."
    ) from _MAMBA_IMPORT_ERROR


def _to_2tuple(value: int | Tuple[int, int]) -> Tuple[int, int]:
    return (value, value) if isinstance(value, int) else value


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
    def __init__(self, channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.eps = eps

    def forward(self, input_tensor: Tensor) -> Tensor:
        return _LayerNormFunction.apply(input_tensor, self.weight, self.bias, self.eps)


class _GatedFFN(nn.Module):
    def __init__(self, channels: int, expansion_factor: float = 4) -> None:
        super().__init__()
        hidden_channels = int(channels * expansion_factor)
        self.project_in = nn.Conv2d(
            channels, hidden_channels * 2, kernel_size=1, bias=False
        )
        self.project_out = nn.Conv2d(
            hidden_channels, channels, kernel_size=1, bias=False
        )

    def forward(self, input_tensor: Tensor) -> Tensor:
        first, second = self.project_in(input_tensor).chunk(2, dim=1)
        return self.project_out(F.gelu(first) * second)


class _ParamGated(nn.Module):
    def __init__(self, dim: int, dim_out: int, expansion_factor: float = 4, **_: Any):
        super().__init__()
        self.norm2 = _LayerNorm2d(dim_out)
        self.mixer = nn.Conv2d(dim, dim_out, kernel_size=1, stride=1)
        self.mlp = _GatedFFN(dim_out, expansion_factor=expansion_factor)

    def forward(self, input_tensor: Tensor) -> Tensor:
        output = self.mixer(input_tensor)
        return output + self.mlp(self.norm2(output))


class _DepthConvKernel5(nn.Module):
    def __init__(
        self, in_ch: int, out_ch: int, slope: float = 0.01, inplace: bool = True
    ) -> None:
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, 1),
            nn.LeakyReLU(negative_slope=slope, inplace=inplace),
        )
        self.depth_conv = nn.Conv2d(in_ch, in_ch, 5, padding=2, groups=in_ch)
        self.conv2 = nn.Conv2d(in_ch, out_ch, 1)
        self.adaptor = None if in_ch == out_ch else nn.Conv2d(in_ch, out_ch, 1)

    def forward(self, input_tensor: Tensor) -> Tensor:
        identity = input_tensor
        if self.adaptor is not None:
            identity = self.adaptor(identity)
        output = self.conv2(self.depth_conv(self.conv1(input_tensor)))
        return output + identity


class _GatedTransformCNN(nn.Module):
    def __init__(
        self, dim: int, dim_out: int, expansion_factor: float = 4, **_: Any
    ) -> None:
        super().__init__()
        self.norm2 = _LayerNorm2d(dim_out)
        self.mixer = _DepthConvKernel5(dim, dim_out)
        self.mlp = _GatedFFN(dim_out, expansion_factor=expansion_factor)

    def forward(self, input_tensor: Tensor) -> Tensor:
        output = self.mixer(input_tensor)
        return output + self.mlp(self.norm2(output))


class _ParamAggMask(nn.Module):
    def __init__(
        self, in_ch: int, out_ch: int, slope: float = 0.01, inplace: bool = False
    ) -> None:
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, 1),
            nn.LeakyReLU(negative_slope=slope, inplace=inplace),
        )
        self.depth_conv = CheckerboardMaskedConv2d(
            in_ch, in_ch, 5, padding=2, groups=in_ch
        )
        self.conv2 = nn.Conv2d(in_ch, out_ch, 1)
        self.adaptor = None if in_ch == out_ch else nn.Conv2d(in_ch, out_ch, 1)

    def forward(self, input_tensor: Tensor) -> Tensor:
        identity = input_tensor
        if self.adaptor is not None:
            identity = self.adaptor(identity)
        output = self.conv2(self.depth_conv(self.conv1(input_tensor)))
        return output + identity


class _ParamAggBlock(nn.Module):
    def __init__(
        self, dim: int, dim_out: int, expansion_factor: float = 4, **_: Any
    ) -> None:
        super().__init__()
        self.norm2 = _LayerNorm2d(dim_out)
        self.mixer = _ParamAggMask(dim, dim_out)
        self.mlp = _GatedFFN(dim_out, expansion_factor=expansion_factor)

    def forward(self, input_tensor: Tensor) -> Tensor:
        output = self.mixer(input_tensor)
        return output + self.mlp(self.norm2(output))


class _ParamAggBlockDouble(nn.Module):
    def __init__(
        self, dim: int, dim_out: int, expansion_factor: float = 4, **_: Any
    ) -> None:
        super().__init__()
        self.ly1 = _ParamAggBlock(dim, dim)
        self.ly2 = _ParamAggBlock(dim, dim_out)

    def forward(self, input_tensor: Tensor) -> Tensor:
        return self.ly2(self.ly1(input_tensor))


class _FixedCheckerboardLatentCodec(CheckerboardLatentCodec):
    """Preserve CMIC's released all-zero first-pass context convention."""

    @torch.no_grad()
    def _y_ctx_zero(self, y: Tensor) -> Tensor:
        with torch.no_grad():
            context = self.context_prediction(y.detach().clone())
        return y.new_zeros(context.shape)


class _CMICWLS(nn.Module):
    """Exact-backend WLS with released AuxT state-dict names.

    ``OLP`` deliberately retains its PascalCase name because the public CMIC
    checkpoints use it.  The module itself is CompressAI's shared primitive.
    """

    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.dwt = PyWaveletsDWT2D("haar")
        self.OLP = OLP(in_dim * 4, out_dim)
        self.scaling_factors = nn.Parameter(
            torch.cat(
                (
                    torch.full((1, 1, in_dim), 0.5),
                    torch.full((1, 1, in_dim), 0.5),
                    torch.full((1, 1, in_dim), 0.5),
                    torch.zeros((1, 1, in_dim)),
                ),
                dim=2,
            )
        )

    def forward(self, input_tensor: Tensor) -> Tensor:
        output = self.dwt(input_tensor)
        batch_size, _, height, width = output.shape
        output = output.view(batch_size, -1, height * width).permute(0, 2, 1)
        output = self.OLP(output * torch.exp(self.scaling_factors))
        return (
            output.view(batch_size, height, width, -1).permute(0, 3, 1, 2).contiguous()
        )


class _CMICiWLS(nn.Module):
    """Exact-backend inverse WLS with released AuxT state-dict names."""

    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.idwt = PyWaveletsIDWT2D("haar")
        self.OLP = OLP(in_dim, out_dim * 4)
        self.scaling_factors = nn.Parameter(
            torch.cat(
                (
                    torch.full((1, 1, out_dim), 0.5),
                    torch.full((1, 1, out_dim), 0.5),
                    torch.full((1, 1, out_dim), 0.5),
                    torch.zeros((1, 1, out_dim)),
                ),
                dim=2,
            )
        )

    def forward(self, input_tensor: Tensor) -> Tensor:
        batch_size, _, height, width = input_tensor.shape
        output = input_tensor.view(batch_size, -1, height * width).permute(0, 2, 1)
        output = self.OLP(output) / torch.exp(self.scaling_factors)
        output = output.view(batch_size, height, width, -1).permute(0, 3, 1, 2)
        return self.idwt(output.contiguous())


def _exists(value: Any) -> bool:
    return value is not None


def _is_empty(value: Tensor) -> bool:
    return value.nelement() == 0


def _expand_dim(value: Tensor, dim: int, amount: int) -> Tensor:
    value = value.unsqueeze(dim)
    shape = [-1] * len(value.shape)
    shape[dim] = amount
    return value.expand(*shape)


def _ema_inplace(moving_average: Tensor, new: Tensor, decay: float) -> None:
    if _is_empty(moving_average):
        moving_average.data.copy_(new)
        return
    moving_average.data.mul_(decay).add_(new, alpha=1 - decay)


def _batched_bincount(index: Tensor, num_classes: int, dim: int = -1) -> Tensor:
    shape = list(index.shape)
    shape[dim] = num_classes
    output = index.new_zeros(shape)
    return output.scatter_add_(dim, index, torch.ones_like(index, dtype=index.dtype))


def _center_iter(x: Tensor, means: Tensor, buckets: Optional[Tensor] = None) -> Tensor:
    batch, _, channels = x.shape
    clusters = means.shape[0]
    if not _exists(buckets):
        distances = torch.einsum("bld,cd->blc", x, means)
        _, buckets = torch.max(distances, dim=-1)
    assert buckets is not None
    bins = _batched_bincount(buckets, clusters).sum(0, keepdim=True)
    zero_mask = bins.long() == 0
    new_means = buckets.new_zeros(batch, clusters, channels, dtype=x.dtype)
    new_means.scatter_add_(-2, _expand_dim(buckets, -1, channels), x)
    new_means = new_means.sum(0) / bins.clamp(min=1).squeeze(0).unsqueeze(-1)
    new_means = F.normalize(new_means, dim=-1).type(x.dtype)
    return torch.where(zero_mask.squeeze(0).unsqueeze(-1), means, new_means)


def _index_reverse(index: Tensor) -> Tensor:
    inverse = torch.zeros_like(index)
    positions = torch.arange(index.shape[-1], device=index.device)
    for batch_index in range(index.shape[0]):
        inverse[batch_index, index[batch_index, :]] = positions
    return inverse


def _apply_permute(input_tensor: Tensor, index: Tensor) -> Tensor:
    dimensions = index.dim()
    if input_tensor.shape[:dimensions] != index.shape:
        raise ValueError(
            "CMIC token permutation shape mismatch: "
            f"input={tuple(input_tensor.shape)}, index={tuple(index.shape)}"
        )
    for _ in range(input_tensor.dim() - index.dim()):
        index = index.unsqueeze(-1)
    return torch.gather(
        input_tensor, dim=dimensions - 1, index=index.expand(input_tensor.shape)
    )


class _GatedCNNFFN(nn.Module):
    def __init__(self, channels: int, expansion_factor: float) -> None:
        super().__init__()
        self.hidden_features = channels
        hidden_channels = int(channels * expansion_factor)
        self.project_in = nn.Conv2d(
            channels, hidden_channels * 2, kernel_size=1, bias=False
        )
        self.conv = nn.Conv2d(
            hidden_channels * 2,
            hidden_channels * 2,
            kernel_size=3,
            padding=1,
            groups=hidden_channels * 2,
            bias=False,
        )
        self.project_out = nn.Conv2d(
            hidden_channels, channels, kernel_size=1, bias=False
        )

    def forward(self, input_tensor: Tensor, x_size: Tuple[int, int]) -> Tensor:
        height, width = x_size
        output = input_tensor.transpose(1, 2).view(
            input_tensor.shape[0], self.hidden_features, height, width
        )
        first, second = self.conv(self.project_in(output)).chunk(2, dim=1)
        output = self.project_out(F.gelu(first) * second)
        return output.flatten(2).transpose(1, 2).contiguous()


def _window_partition(input_tensor: Tensor, window_size: int) -> Tensor:
    batch, height, width, channels = input_tensor.shape
    output = input_tensor.view(
        batch,
        height // window_size,
        window_size,
        width // window_size,
        window_size,
        channels,
    )
    return (
        output.permute(0, 1, 3, 2, 4, 5)
        .contiguous()
        .view(-1, window_size, window_size, channels)
    )


def _window_reverse(
    windows: Tensor, window_size: int, height: int, width: int
) -> Tensor:
    batch = int(windows.shape[0] / (height * width / window_size / window_size))
    output = windows.view(
        batch,
        height // window_size,
        width // window_size,
        window_size,
        window_size,
        -1,
    )
    return output.permute(0, 1, 3, 2, 4, 5).contiguous().view(batch, height, width, -1)


class _WindowAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        window_size: Tuple[int, int],
        num_heads: int,
        qkv_bias: bool = True,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        self.qkv_bias = qkv_bias
        self.scale = (dim // num_heads) ** -0.5
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size[0] - 1) * (2 * window_size[1] - 1), num_heads)
        )
        self.proj = nn.Linear(dim, dim)
        trunc_normal_(self.relative_position_bias_table, std=0.02)
        self.softmax = nn.Softmax(dim=-1)

    def forward(
        self, qkv: Tensor, rpi: Any = None, mask: Optional[Tensor] = None
    ) -> Tensor:
        del rpi
        batches, tokens, channels_three = qkv.shape
        channels = channels_three // 3
        qkv = (
            qkv.reshape(batches, tokens, 3, self.num_heads, channels // self.num_heads)
            .permute(2, 0, 3, 1, 4)
            .contiguous()
        )
        query, key, value = qkv[0], qkv[1], qkv[2]
        attention = (query * self.scale) @ key.transpose(-2, -1)
        if mask is not None:
            windows = mask.shape[0]
            attention = attention.view(
                batches // windows, windows, self.num_heads, tokens, tokens
            ) + mask.unsqueeze(1).unsqueeze(0)
            attention = attention.view(-1, self.num_heads, tokens, tokens)
        output = (
            (self.softmax(attention) @ value)
            .transpose(1, 2)
            .reshape(batches, tokens, channels)
        )
        return self.proj(output)


class _TokenPermutation:
    def __init__(self, stable: bool = True) -> None:
        self.stable = stable

    def sort_indices(self, cluster_index: Tensor) -> Tuple[Tensor, Tensor]:
        _, sort_index = torch.sort(cluster_index, dim=-1, stable=self.stable)
        return sort_index, _index_reverse(sort_index)


class _PromptingOps:
    def __init__(self, cluster_num: int, ema_decay: float, n_iter: int) -> None:
        self.cluster_num = cluster_num
        self.ema_decay = ema_decay
        self.n_iter = n_iter

    def update_centroids(
        self, x: Tensor, means: Tensor, initted: Tensor, training: bool
    ) -> Tuple[Tensor, Tensor]:
        _, tokens, _ = x.shape
        if not bool(initted.item()):
            padding = (self.cluster_num - tokens % self.cluster_num) % self.cluster_num
            padded = F.pad(x, (0, 0, 0, padding))
            current_means = torch.mean(
                rearrange(
                    padded,
                    "b (clusters n) channels -> clusters (b n) channels",
                    clusters=self.cluster_num,
                ),
                dim=-2,
            ).detach()
        else:
            current_means = means.detach()

        if training:
            with torch.no_grad():
                for _ in range(self.n_iter - 1):
                    current_means = _center_iter(
                        F.normalize(x, dim=-1), F.normalize(current_means, dim=-1)
                    )

        current_means = current_means.detach()
        if training:
            with torch.no_grad():
                if not bool(initted.item()):
                    means.data.copy_(current_means)
                    initted.data.copy_(torch.tensor(True, device=initted.device))
                else:
                    _ema_inplace(means, current_means, self.ema_decay)
        return current_means, initted

    @staticmethod
    def hard_assign(x: Tensor, means: Tensor) -> Tensor:
        with torch.no_grad():
            scores = torch.einsum(
                "b i c, j c -> b i j",
                F.normalize(x, dim=-1),
                F.normalize(means, dim=-1),
            )
            return torch.argmax(scores, dim=-1)


class _SelectiveScan(nn.Module):
    def __init__(
        self,
        d_model: int,
        d_state: int = 16,
        expand: float = 2.0,
        dt_rank: int | str = "auto",
        dt_min: float = 0.001,
        dt_max: float = 0.1,
        dt_init: str = "random",
        dt_scale: float = 1.0,
        dt_init_floor: float = 1e-4,
        device: Any = None,
        dtype: Any = None,
        **_: Any,
    ) -> None:
        super().__init__()
        factory_kwargs = {"device": device, "dtype": dtype}
        self.d_model = d_model
        self.d_state = d_state
        self.expand = expand
        self.d_inner = int(expand * d_model)
        self.dt_rank = math.ceil(d_model / 16) if dt_rank == "auto" else int(dt_rank)
        self.x_proj = (
            nn.Linear(
                self.d_inner,
                self.dt_rank + self.d_state * 2,
                bias=False,
                **factory_kwargs,
            ),
        )
        self.x_proj_weight = nn.Parameter(
            torch.stack([layer.weight for layer in self.x_proj])
        )
        del self.x_proj
        self.dt_projs = (
            self._dt_init(
                self.dt_rank,
                self.d_inner,
                dt_scale,
                dt_init,
                dt_min,
                dt_max,
                dt_init_floor,
                **factory_kwargs,
            ),
        )
        self.dt_projs_weight = nn.Parameter(
            torch.stack([layer.weight for layer in self.dt_projs])
        )
        self.dt_projs_bias = nn.Parameter(
            torch.stack([layer.bias for layer in self.dt_projs])
        )
        del self.dt_projs
        self.A_logs = self._a_log_init(self.d_state, self.d_inner, copies=1, merge=True)
        self.Ds = self._d_init(self.d_inner, copies=1, merge=True)
        self.selective_scan = _require_selective_scan()

    @staticmethod
    def _dt_init(
        dt_rank: int,
        d_inner: int,
        dt_scale: float,
        dt_init: str,
        dt_min: float,
        dt_max: float,
        dt_init_floor: float,
        **factory_kwargs: Any,
    ) -> nn.Linear:
        projection = nn.Linear(dt_rank, d_inner, bias=True, **factory_kwargs)
        standard_deviation = dt_rank**-0.5 * dt_scale
        if dt_init == "constant":
            nn.init.constant_(projection.weight, standard_deviation)
        elif dt_init == "random":
            nn.init.uniform_(projection.weight, -standard_deviation, standard_deviation)
        else:
            raise NotImplementedError(f"Unsupported CMIC dt_init={dt_init!r}")
        delta = torch.exp(
            torch.rand(d_inner, **factory_kwargs)
            * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        ).clamp(min=dt_init_floor)
        inverse_delta = delta + torch.log(-torch.expm1(-delta))
        with torch.no_grad():
            projection.bias.copy_(inverse_delta)
        projection.bias._no_reinit = True  # type: ignore[attr-defined]
        return projection

    @staticmethod
    def _a_log_init(
        d_state: int,
        d_inner: int,
        copies: int = 1,
        device: Any = None,
        merge: bool = True,
    ) -> nn.Parameter:
        matrix = repeat(
            torch.arange(1, d_state + 1, dtype=torch.float32, device=device),
            "state -> channels state",
            channels=d_inner,
        ).contiguous()
        matrix = torch.log(matrix)
        if copies > 1:
            matrix = repeat(
                matrix, "channels state -> repeats channels state", repeats=copies
            )
            if merge:
                matrix = matrix.flatten(0, 1)
        parameter = nn.Parameter(matrix)
        parameter._no_weight_decay = True  # type: ignore[attr-defined]
        return parameter

    @staticmethod
    def _d_init(
        d_inner: int,
        copies: int = 1,
        device: Any = None,
        merge: bool = True,
    ) -> nn.Parameter:
        values = torch.ones(d_inner, device=device)
        if copies > 1:
            values = repeat(values, "channels -> repeats channels", repeats=copies)
            if merge:
                values = values.flatten(0, 1)
        parameter = nn.Parameter(values)
        parameter._no_weight_decay = True  # type: ignore[attr-defined]
        return parameter

    def forward_core(self, input_tensor: Tensor, prompt: Tensor) -> Tensor:
        batch, length, channels = input_tensor.shape
        copies = 1
        xs = (
            input_tensor.permute(0, 2, 1)
            .view(batch, copies, channels, length)
            .contiguous()
        )
        projected = torch.einsum(
            "b k d l, k c d -> b k c l",
            xs.view(batch, copies, -1, length),
            self.x_proj_weight,
        )
        dts, bs, cs = torch.split(
            projected, [self.dt_rank, self.d_state, self.d_state], dim=2
        )
        dts = torch.einsum(
            "b k r l, k d r -> b k d l",
            dts.view(batch, copies, -1, length),
            self.dt_projs_weight,
        )
        xs = xs.float().view(batch, -1, length)
        dts = dts.contiguous().float().view(batch, -1, length)
        bs = bs.float().view(batch, copies, -1, length)
        cs = cs.float().view(batch, copies, -1, length) + prompt
        output = self.selective_scan(
            xs,
            dts,
            -torch.exp(self.A_logs.float()).view(-1, self.d_state),
            bs,
            cs,
            self.Ds.float().view(-1),
            z=None,
            delta_bias=self.dt_projs_bias.float().view(-1),
            delta_softplus=True,
            return_last_state=False,
        ).view(batch, copies, -1, length)
        return output[:, 0]

    def forward(self, input_tensor: Tensor, prompt: Tensor, **_: Any) -> Tensor:
        batch, length, channels = prompt.shape
        prompt = prompt.permute(0, 2, 1).contiguous().view(batch, 1, channels, length)
        return self.forward_core(input_tensor, prompt).permute(0, 2, 1).contiguous()


class _ContentAdaptiveMamba(nn.Module):
    def __init__(
        self,
        dim: int,
        d_state: int,
        cluster_num: int = 64,
        inner_rank: int = 128,
        mlp_ratio: float = 2.0,
        n_iter: int = 5,
        ema_decay: float = 0.999,
        permute_stable: bool = True,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.cluster_num = cluster_num
        self.inner_rank = inner_rank
        self.d_state = d_state
        self.permutation = _TokenPermutation(stable=permute_stable)
        self.prompting = _PromptingOps(
            cluster_num=cluster_num, ema_decay=ema_decay, n_iter=n_iter
        )
        hidden = int(dim * mlp_ratio)
        self.expand = mlp_ratio
        # ``selectiveScan`` matches the released checkpoint namespace.
        self.selectiveScan = _SelectiveScan(d_model=hidden, d_state=d_state, expand=1)
        self.out_norm = nn.LayerNorm(hidden)
        self.act = nn.SiLU()
        self.out_proj = nn.Linear(hidden, dim, bias=True)
        self.in_proj = nn.Sequential(nn.Conv2d(dim, hidden, 1, 1, 0))
        self.CPE = nn.Sequential(nn.Conv2d(hidden, hidden, 3, 1, 1, groups=hidden))
        self.register_buffer("means", torch.randn(cluster_num, dim))
        self.register_buffer("initted", torch.tensor(False))
        self.cal_embedding = nn.Linear(dim, d_state)

    def forward(self, input_tensor: Tensor, x_size: Tuple[int, int]) -> Tensor:
        batch, tokens, channels = input_tensor.shape
        height, width = x_size
        input_2d = (
            input_tensor.permute(0, 2, 1)
            .reshape(batch, channels, height, width)
            .contiguous()
        )
        token_features = (
            input_2d.view(batch, channels, -1).permute(0, 2, 1).contiguous()
        )
        means, _ = self.prompting.update_centroids(
            x=token_features,
            means=self.means,
            initted=self.initted,
            training=self.training,
        )
        cluster_index = self.prompting.hard_assign(token_features, means)
        policy = F.one_hot(cluster_index, num_classes=self.cluster_num).float()
        prompt = torch.matmul(policy, self.cal_embedding(means))
        sort_index, inverse_index = self.permutation.sort_indices(cluster_index)
        scanned = self.in_proj(input_2d)
        scanned = scanned * torch.sigmoid(self.CPE(scanned))
        scan_channels = scanned.shape[1]
        scanned = scanned.view(batch, scan_channels, -1).permute(0, 2, 1).contiguous()
        semantic = _apply_permute(scanned, sort_index)
        output = self.selectiveScan(semantic, prompt)
        output = self.out_proj(self.out_norm(output))
        return _apply_permute(output, inverse_index)


class _CMICBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        d_state: int,
        num_heads: int,
        window_size: int,
        shift_size: int,
        inner_rank: int,
        cluster_num: int,
        convffn_kernel_size: int,
        mlp_ratio: float,
        qkv_bias: bool = True,
        norm_layer: type[nn.Module] = nn.LayerNorm,
    ) -> None:
        super().__init__()
        del convffn_kernel_size
        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        self.mlp_ratio = mlp_ratio
        self.norm1 = norm_layer(dim)
        self.norm2 = norm_layer(dim)
        self.norm3 = norm_layer(dim)
        self.norm4 = norm_layer(dim)
        self.wqkv = nn.Linear(dim, 3 * dim, bias=qkv_bias)
        self.win_mhsa = _WindowAttention(
            dim,
            window_size=_to_2tuple(window_size),
            num_heads=num_heads,
            qkv_bias=qkv_bias,
        )
        self.assm = _ContentAdaptiveMamba(
            dim,
            d_state,
            cluster_num=cluster_num,
            inner_rank=inner_rank,
            mlp_ratio=mlp_ratio,
        )
        self.convffn1 = _GatedCNNFFN(dim, expansion_factor=mlp_ratio)
        self.convffn2 = _GatedCNNFFN(dim, expansion_factor=mlp_ratio)

    def forward(
        self,
        input_tensor: Tensor,
        x_size: Tuple[int, int],
        params: Any = None,
        draw: bool = False,
    ) -> Tensor:
        del params, draw
        height, width = x_size
        batch, tokens, channels = input_tensor.shape
        shortcut = input_tensor
        qkv = self.wqkv(self.norm1(input_tensor)).reshape(
            batch, height, width, 3 * channels
        )
        windows = _window_partition(qkv, self.window_size).view(
            -1, self.window_size * self.window_size, 3 * channels
        )
        attended = self.win_mhsa(windows).view(
            -1, self.window_size, self.window_size, channels
        )
        output = _window_reverse(attended, self.window_size, height, width).view(
            batch, tokens, channels
        )
        output = output + shortcut
        output = self.convffn1(self.norm2(output), x_size) + output
        shortcut = output
        output = self.assm(self.norm3(output), x_size) + shortcut
        return self.convffn2(self.norm4(output), x_size) + output


class _BasicBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        d_state: int,
        depth: int,
        num_heads: int,
        window_size: int,
        inner_rank: int,
        cluster_num: int,
        convffn_kernel_size: int,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        norm_layer: type[nn.Module] = nn.LayerNorm,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.depth = depth
        self.layers = nn.ModuleList(
            [
                _CMICBlock(
                    dim=dim,
                    d_state=d_state,
                    num_heads=num_heads,
                    window_size=window_size,
                    shift_size=0,
                    inner_rank=inner_rank,
                    cluster_num=cluster_num,
                    convffn_kernel_size=convffn_kernel_size,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    norm_layer=norm_layer,
                )
                for _ in range(depth)
            ]
        )

    def forward(
        self,
        input_tensor: Tensor,
        x_size: Tuple[int, int],
        params: Any = None,
        draw: bool = False,
    ) -> Tensor:
        for layer in self.layers:
            input_tensor = layer(input_tensor, x_size, params, draw)
        return input_tensor


class _PatchEmbed(nn.Module):
    def __init__(
        self, in_chans: int = 3, embed_dim: int = 96, norm_layer: Any = None
    ) -> None:
        super().__init__()
        self.in_chans = in_chans
        self.embed_dim = embed_dim
        self.norm = norm_layer(embed_dim) if norm_layer is not None else None

    def forward(self, input_tensor: Tensor) -> Tensor:
        output = input_tensor.flatten(2).transpose(1, 2)
        return self.norm(output) if self.norm is not None else output


class _PatchUnEmbed(nn.Module):
    def __init__(
        self, in_chans: int = 3, embed_dim: int = 96, norm_layer: Any = None
    ) -> None:
        super().__init__()
        del norm_layer
        self.in_chans = in_chans
        self.embed_dim = embed_dim

    def forward(self, input_tensor: Tensor, x_size: Tuple[int, int]) -> Tensor:
        height, width = x_size
        return input_tensor.transpose(1, 2).view(
            input_tensor.shape[0], self.embed_dim, height, width
        )


class _CMICStage(nn.Module):
    def __init__(
        self,
        dim: int,
        d_state: int,
        depth: int,
        num_heads: int,
        window_size: int,
        inner_rank: int,
        cluster_num: int,
        convffn_kernel_size: int,
        mlp_ratio: float,
        qkv_bias: bool = True,
        norm_layer: type[nn.Module] = nn.LayerNorm,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.patch_embed = _PatchEmbed(in_chans=0, embed_dim=dim, norm_layer=None)
        self.patch_unembed = _PatchUnEmbed(in_chans=0, embed_dim=dim, norm_layer=None)
        self.residual_group = _BasicBlock(
            dim=dim,
            d_state=d_state,
            depth=depth,
            num_heads=num_heads,
            window_size=window_size,
            cluster_num=cluster_num,
            inner_rank=inner_rank,
            convffn_kernel_size=convffn_kernel_size,
            mlp_ratio=mlp_ratio,
            qkv_bias=qkv_bias,
            norm_layer=norm_layer,
        )

    def forward(
        self, input_tensor: Tensor, x_size: Tuple[int, int], draw: bool = False
    ) -> Tensor:
        output = input_tensor.flatten(2).transpose(1, 2)
        output = self.residual_group(output, x_size, draw=draw)
        return self.patch_unembed(output, x_size)


class _AnalysisCMIC(nn.Module):
    def __init__(self, N: int, M: int) -> None:
        super().__init__()
        del N
        embed_dim0, embed_dim1, embed_dim2 = 128, 192, 256
        # Released names are intentionally retained for direct raw strict-load.
        self.AuxT_enc = nn.Sequential(
            _CMICWLS(3, embed_dim0),
            _CMICWLS(embed_dim0, embed_dim1),
            _CMICWLS(embed_dim1, embed_dim2),
            _CMICWLS(embed_dim2, M),
        )
        self.g1 = nn.Sequential(
            _GatedTransformCNN(embed_dim0, embed_dim0, expansion_factor=3),
            _GatedTransformCNN(embed_dim0, embed_dim0, expansion_factor=3),
            _GatedTransformCNN(embed_dim0, embed_dim0, expansion_factor=3),
        )
        self.g2 = _CMICStage(
            dim=embed_dim1,
            d_state=8,
            depth=2,
            num_heads=8,
            window_size=8,
            inner_rank=32,
            cluster_num=64,
            convffn_kernel_size=3,
            mlp_ratio=3,
        )
        self.g3 = _CMICStage(
            dim=embed_dim2,
            d_state=8,
            depth=2,
            num_heads=8,
            window_size=8,
            inner_rank=32,
            cluster_num=64,
            convffn_kernel_size=3,
            mlp_ratio=3,
        )
        self.down0 = nn.Conv2d(3, embed_dim0, 3, stride=2, padding=1)
        self.down1 = nn.Conv2d(embed_dim0, embed_dim1, 3, stride=2, padding=1)
        self.down2 = nn.Conv2d(embed_dim1, embed_dim2, 3, stride=2, padding=1)
        self.down3 = nn.Conv2d(embed_dim2, M, 3, stride=2, padding=1)

    def forward(self, input_tensor: Tensor, draw: bool = False) -> Tensor:
        auxiliary = input_tensor
        output = self.g1(self.down0(input_tensor))
        auxiliary = self.AuxT_enc[0](auxiliary)
        output = output + auxiliary
        output = self.down1(output)
        output = self.g2(output, output.shape[-2:], draw)
        auxiliary = self.AuxT_enc[1](auxiliary)
        output = output + auxiliary
        output = self.down2(output)
        output = self.g3(output, output.shape[-2:], draw)
        auxiliary = self.AuxT_enc[2](auxiliary)
        output = output + auxiliary
        output = self.down3(output)
        auxiliary = self.AuxT_enc[3](auxiliary)
        return output + auxiliary


class _SynthesisCMIC(nn.Module):
    def __init__(self, N: int, M: int) -> None:
        super().__init__()
        del N
        embed_dim1, embed_dim2, embed_dim3 = 128, 192, 256
        self.AuxT_dec = nn.Sequential(
            _CMICiWLS(M, embed_dim3),
            _CMICiWLS(embed_dim3, embed_dim2),
            _CMICiWLS(embed_dim2, embed_dim1),
            _CMICiWLS(embed_dim1, 3),
        )
        self.g1 = _CMICStage(
            dim=embed_dim3,
            d_state=8,
            depth=2,
            num_heads=8,
            window_size=8,
            inner_rank=32,
            cluster_num=64,
            convffn_kernel_size=3,
            mlp_ratio=3,
        )
        self.g2 = _CMICStage(
            dim=embed_dim2,
            d_state=8,
            depth=2,
            num_heads=8,
            window_size=8,
            inner_rank=32,
            cluster_num=64,
            convffn_kernel_size=3,
            mlp_ratio=3,
        )
        self.g3 = nn.Sequential(
            _GatedTransformCNN(embed_dim1, embed_dim1, expansion_factor=3),
            _GatedTransformCNN(embed_dim1, embed_dim1, expansion_factor=3),
            _GatedTransformCNN(embed_dim1, embed_dim1, expansion_factor=3),
        )
        self.up0 = deconv(M, embed_dim3, kernel_size=3)
        self.up1 = deconv(embed_dim3, embed_dim2, kernel_size=3)
        self.up2 = deconv(embed_dim2, embed_dim1, kernel_size=3)
        self.up3 = subpel_conv3x3(embed_dim1, 3, 2)

    def forward(self, input_tensor: Tensor) -> Tensor:
        auxiliary = input_tensor
        output = self.up0(input_tensor)
        output = self.g1(output, output.shape[-2:])
        auxiliary = self.AuxT_dec[0](auxiliary)
        output = output + auxiliary
        output = self.up1(output)
        output = self.g2(output, output.shape[-2:])
        auxiliary = self.AuxT_dec[1](auxiliary)
        output = output + auxiliary
        output = self.g3(self.up2(output))
        auxiliary = self.AuxT_dec[2](auxiliary)
        output = output + auxiliary
        output = self.up3(output)
        auxiliary = self.AuxT_dec[3](auxiliary)
        return output + auxiliary


class _CMICHyperLatentCodec(LatentCodec):
    """Released hyper branch that supplies entropy parameters to ``y``."""

    def __init__(
        self,
        entropy_bottleneck: EntropyBottleneck,
        h_a: nn.Module,
        h_s: nn.Module,
        quantizer: str = "noise",
    ) -> None:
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
        self, strings: List[List[bytes]], shape: Tuple[int, ...], **_: Any
    ) -> Dict[str, Any]:
        (z_strings,) = strings
        z_hat = self.entropy_bottleneck.decompress(z_strings, shape[1:])
        return {"params": self.h_s(z_hat)}


class _CMICHyperpriorLatentCodec(LatentCodec):
    """Minimal adapter for CMIC's released ``hyper`` side-information ABI."""

    def __init__(self, latent_codec: Mapping[str, LatentCodec]) -> None:
        super().__init__()
        required = {"y", "hyper"}
        missing = required.difference(latent_codec)
        if missing:
            raise KeyError(f"Missing CMIC latent codec entries: {sorted(missing)}")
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
        **_: Any,
    ) -> Dict[str, Any]:
        *y_strings, z_strings = strings
        if not all(len(y_string) == len(z_strings) for y_string in y_strings):
            raise RuntimeError("CMIC y and hyper streams disagree on batch size.")
        hyper_out = self.hyper.decompress([z_strings], tuple(shape["hyper"]))
        y_out = self.y.decompress(y_strings, tuple(shape["y"]), hyper_out["params"])
        return {"y_hat": y_out["y_hat"]}


@register_model("cmic")
class CMIC(Elic2022Official):
    """Content-Aware Mamba image codec with direct released-weight support."""

    def __init__(
        self,
        N: int = 192,
        M: int = 320,
        groups: Optional[Sequence[int]] = None,
        **kwargs: Any,
    ) -> None:
        if groups is not None and sum(groups) != M:
            raise ValueError("groups must sum to M for CMIC's latent channels.")
        super().__init__(N=N, M=M, groups=groups, **kwargs)
        self.g_a = _AnalysisCMIC(N, M)
        self.g_s = _SynthesisCMIC(N, M)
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
            f"y{index}": sequential_channel_ramp(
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
            _ParamAggBlockDouble(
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
                make_layer=_ParamGated,
                make_act=nn.Identity,
                kernel_size=1,
                stride=1,
                padding=0,
            )
            for index in range(len(self.groups))
        ]
        checkerboards = {
            f"y{index}": _FixedCheckerboardLatentCodec(
                latent_codec={"y": GaussianConditionalLatentCodec(quantizer="ste")},
                context_prediction=spatial_context[index],
                entropy_parameters=parameter_aggregation[index],
            )
            for index in range(len(self.groups))
        }
        self.latent_codec = _CMICHyperpriorLatentCodec(
            latent_codec={
                "y": ChannelGroupsLatentCodec(
                    groups=self.groups,
                    channel_context=channel_context,
                    latent_codec=checkerboards,
                ),
                "hyper": _CMICHyperLatentCodec(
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
            sum(module.loss() for module in self.modules() if isinstance(module, OLP)),
        )
