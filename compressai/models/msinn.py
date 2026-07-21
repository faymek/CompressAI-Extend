# Copyright (c) 2026 InterDigital Communications, Inc.
# SPDX-License-Identifier: BSD-3-Clause-Clear

"""MSINN-VRLIC compatibility model for the released anchor8 checkpoint.

The model keeps the author checkpoint namespace and its five-scale, one-stream
rANS schedule while using CompressAI's maintained residual block, Gaussian
conditional, and ANS implementation.  It is intentionally model-local: the
invertible transform, checkerboard context, and post-process modules are not
generic public layers.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch import Tensor

from compressai.ans import BufferedRansEncoder, RansDecoder
from compressai.entropy_models import GaussianConditional
from compressai.layers import ResidualBlock
from compressai.models.base import CompressionModel, get_scale_table
from compressai.models.utils import update_registered_buffers
from compressai.ops import LowerBound
from compressai.registry import register_model


__all__ = ["MSINN"]


def _conv(
    in_channels: int,
    out_channels: int,
    *,
    kernel_size: int = 5,
    stride: int = 2,
) -> nn.Conv2d:
    return nn.Conv2d(
        in_channels,
        out_channels,
        kernel_size=kernel_size,
        stride=stride,
        padding=kernel_size // 2,
    )


def _quantize_ste(x: Tensor) -> Tensor:
    return (torch.round(x) - x).detach() + x


def _space_to_depth(x: Tensor, rate: int = 2) -> Tensor:
    batch, channels, height, width = x.shape
    if height % rate or width % rate:
        raise ValueError("MSINN space-to-depth input must be divisible by its rate.")
    return (
        x.reshape(batch, channels, height // rate, rate, width // rate, rate)
        .permute(0, 3, 5, 1, 2, 4)
        .contiguous()
        .reshape(batch, channels * rate**2, height // rate, width // rate)
    )


def _depth_to_space(x: Tensor, rate: int = 2) -> Tensor:
    batch, channels, height, width = x.shape
    if channels % (rate**2):
        raise ValueError("MSINN depth-to-space channels must be divisible by rate².")
    return (
        x.reshape(batch, rate, rate, channels // rate**2, height, width)
        .permute(0, 3, 4, 1, 5, 2)
        .contiguous()
        .reshape(batch, channels // rate**2, height * rate, width * rate)
    )


def _demultiplex(x: Tensor) -> tuple[Tensor, Tensor]:
    packed = _space_to_depth(x)
    channels = packed.shape[1]
    anchor = packed[:, channels // 4 : channels * 3 // 4]
    non_anchor = torch.cat(
        (packed[:, : channels // 4], packed[:, channels * 3 // 4 :]), dim=1
    )
    return anchor, non_anchor


def _multiplex(anchor: Tensor, non_anchor: Tensor) -> Tensor:
    channels = non_anchor.shape[1]
    packed = torch.cat(
        (
            non_anchor[:, : channels // 2],
            anchor,
            non_anchor[:, channels // 2 :],
        ),
        dim=1,
    )
    return _depth_to_space(packed)


class _SpaceToDepth(nn.Module):
    def forward(self, x: Tensor) -> Tensor:
        return _space_to_depth(x)


class _DepthToSpace(nn.Module):
    def forward(self, x: Tensor) -> Tensor:
        return _depth_to_space(x)


class _MultiStageMaskedConv2d(nn.Conv2d):
    """Source-compatible checkerboard mask without mutating parameter data."""

    def __init__(self, *args: Any, mask_type: str = "A", **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.register_buffer("mask", torch.zeros_like(self.weight))
        if mask_type == "A":
            self.mask[:, :, 0::2, 1::2] = 1
            self.mask[:, :, 1::2, 0::2] = 1
        elif mask_type == "B":
            self.mask[:, :, 0::2, 0::2] = 1
            self.mask[:, :, 1::2, 1::2] = 1
            self.mask[:, :, self.kernel_size[0] // 2, self.kernel_size[1] // 2] = 1
        else:
            raise ValueError(
                f"Unsupported MSINN masked-convolution type: {mask_type!r}."
            )

    def forward(self, x: Tensor) -> Tensor:
        return F.conv2d(
            x,
            self.weight * self.mask,
            self.bias,
            self.stride,
            self.padding,
            self.dilation,
            self.groups,
        )


class _ActNorm2d(nn.Module):
    def __init__(self, channels: int, scale: float = 1.0) -> None:
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.logs = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.scale = float(scale)
        self.register_buffer("inited", torch.tensor(0, dtype=torch.uint8))

    def _initialize(self, x: Tensor) -> None:
        if not self.training:
            raise ValueError("MSINN ActNorm cannot initialize during evaluation.")
        with torch.no_grad():
            bias = -torch.mean(x.clone(), dim=(0, 2, 3), keepdim=True)
            variance = torch.mean((x.clone() + bias) ** 2, dim=(0, 2, 3), keepdim=True)
            logs = torch.log(self.scale / (torch.sqrt(variance) + 1e-6))
            self.bias.copy_(bias)
            self.logs.copy_(logs)
            self.inited.fill_(1)

    def forward(self, x: Tensor, *, reverse: bool = False) -> Tensor:
        if not bool(self.inited.item()):
            self._initialize(x)
        if reverse:
            return x * torch.exp(-self.logs) - self.bias
        return (x + self.bias) * torch.exp(self.logs)


class _InvertibleConv1x1(nn.Module):
    """Released MSINN uses this non-LU parameterization."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        weight = torch.linalg.qr(torch.randn(channels, channels))[0]
        self.weight = nn.Parameter(weight)

    def forward(self, x: Tensor, *, reverse: bool = False) -> Tensor:
        matrix = torch.linalg.inv(self.weight) if reverse else self.weight
        return F.conv2d(x, matrix.view(matrix.shape[0], matrix.shape[1], 1, 1))


class _ZeroConv2d(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
        )
        with torch.no_grad():
            self.conv.weight.zero_()
            self.conv.bias.zero_()

    def forward(self, x: Tensor) -> Tensor:
        return self.conv(x)


class _InvertibleUnit(nn.Module):
    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        *,
        flow_permutation: str,
        flow_coupling: str,
        use_act_norm: bool,
    ) -> None:
        super().__init__()
        self.flow_coupling = flow_coupling
        self.use_act_norm = bool(use_act_norm)
        if self.use_act_norm:
            self.actnorm = _ActNorm2d(in_channels)
        if flow_permutation != "invconv":
            raise ValueError(
                "The released MSINN anchor8 checkpoint requires flow_permutation='invconv'."
            )
        self.permute = _InvertibleConv1x1(in_channels)

        if flow_coupling == "additive":
            output_channels = in_channels // 2
        elif flow_coupling == "affine":
            output_channels = in_channels
        else:
            raise ValueError(
                "The released MSINN anchor8 checkpoint requires additive or affine coupling."
            )
        self.block = nn.Sequential(
            ResidualBlock(in_ch=in_channels // 2, out_ch=hidden_channels),
            _ZeroConv2d(
                hidden_channels,
                output_channels,
                kernel_size=1,
                stride=1,
            ),
        )

    def _couple(self, x: Tensor, *, reverse: bool) -> Tensor:
        x1, x2 = x.chunk(2, dim=1)
        if self.flow_coupling == "additive":
            return torch.cat(
                (x1, x2 - self.block(x1) if reverse else x2 + self.block(x1)), dim=1
            )
        scale, shift = self.block(x1).chunk(2, dim=1)
        scale = torch.exp(torch.sigmoid(scale) * 2.0 - 1.0)
        if reverse:
            x2 = x2 / scale - shift
        else:
            x2 = (x2 + shift) * scale
        return torch.cat((x1, x2), dim=1)

    def forward(self, x: Tensor, *, reverse: bool = False) -> Tensor:
        if x.shape[1] % 2:
            raise ValueError("MSINN invertible coupling expects an even channel count.")
        if reverse:
            x = self._couple(x, reverse=True)
            x = self.permute(x, reverse=True)
            return self.actnorm(x, reverse=True) if self.use_act_norm else x
        x = self.actnorm(x) if self.use_act_norm else x
        x = self.permute(x)
        return self._couple(x, reverse=False)


def _subpel_conv1x1(
    in_channels: int, out_channels: int, rate: int = 1
) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels * rate**2, kernel_size=1),
        nn.PixelShuffle(rate),
    )


class _PostResBlock(nn.Module):
    def __init__(
        self,
        channels: int,
        slope: float = 0.01,
        *,
        start_from_relu: bool = True,
        end_with_relu: bool = False,
        bottleneck: bool = False,
    ) -> None:
        super().__init__()
        self.relu = nn.ReLU() if slope < 0.0001 else nn.LeakyReLU(negative_slope=slope)
        if bottleneck:
            self.conv1 = nn.Conv2d(channels, channels // 2, 3, padding=1)
            self.conv2 = nn.Conv2d(channels // 2, channels, 3, padding=1)
        else:
            self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
            self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.first_layer = self.relu if start_from_relu else nn.Identity()
        self.last_layer = self.relu if end_with_relu else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        residual = self.first_layer(x)
        residual = self.conv1(residual)
        residual = self.relu(residual)
        residual = self.conv2(residual)
        return x + self.last_layer(residual)


class _SELayer(nn.Module):
    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: Tensor) -> Tensor:
        scale = self.fc(torch.mean(x, dim=(-1, -2)))
        return x * scale[:, :, None, None]


class _PostConvBlock(nn.Module):
    def __init__(
        self, in_channels: int, out_channels: int, *, se_layer: bool = True
    ) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.LeakyReLU(0.01),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            _SELayer(out_channels) if se_layer else nn.Identity(),
        )
        self.up_dim = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x: Tensor) -> Tensor:
        return self.up_dim(x) + self.conv(x)


class _PostUNet(nn.Module):
    def __init__(self, in_channels: int = 16, out_channels: int = 16) -> None:
        super().__init__()
        self.max_pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv1 = _PostConvBlock(in_channels, 32)
        self.conv2 = _PostConvBlock(32, 64)
        self.conv3 = _PostConvBlock(64, 128)
        self.context_refine = nn.Sequential(
            _PostResBlock(128, 0.0),
            _PostResBlock(128, 0.0),
            _PostResBlock(128, 0.0),
            _PostResBlock(128, 0.0),
        )
        self.up3 = _subpel_conv1x1(128, 64, 2)
        self.up_conv3 = _PostConvBlock(128, 64)
        self.up2 = _subpel_conv1x1(64, 32, 2)
        self.up_conv2 = _PostConvBlock(64, out_channels)

    def forward(self, x: Tensor) -> Tensor:
        x1 = self.conv1(x)
        x2 = self.conv2(self.max_pool(x1))
        x3 = self.context_refine(self.conv3(self.max_pool(x2)))
        d3 = self.up_conv3(torch.cat((x2, self.up3(x3)), dim=1))
        return self.up_conv2(torch.cat((x1, self.up2(d3)), dim=1))


class _UNetPost(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, 3, 1, 1)
        self.conv2 = nn.Conv2d(16, 3, 3, 1, 1)
        self.unet = _PostUNet(16, 16)
        self.scale = 0.3

    def forward(self, x: Tensor) -> Tensor:
        residual = x
        x = self.conv1(x)
        x = self.unet(x)
        return self.conv2(x) * self.scale + residual


@register_model("msinn")
class MSINN(CompressionModel):
    """Released MSINN-VRLIC anchor8 inference graph."""

    def __init__(
        self,
        N: int = 128,
        M: int = 192,
        depths: Sequence[int] = (4, 4, 4, 4),
        flow_permutation: str = "invconv",
        flow_coupling: str = "affine",
        use_act_norm: bool = True,
        post_process: bool = True,
        lrp: bool = True,
        sc_type: str = "multi_ckbd",
        spatial_context_num: int = 5,
        anchor_num: int = 8,
    ) -> None:
        super().__init__()
        if tuple(depths) != (4, 4, 4, 4):
            raise ValueError(
                "The released MSINN anchor8 graph requires depths=(4, 4, 4, 4)."
            )
        if sc_type != "multi_ckbd":
            raise ValueError(
                "The released MSINN anchor8 graph requires sc_type='multi_ckbd'."
            )
        if not use_act_norm or not post_process or not lrp:
            raise ValueError(
                "The released MSINN anchor8 graph requires ActNorm, post-process, and LRP."
            )
        if anchor_num != 8:
            raise ValueError(
                "This MSINN compatibility class supports the anchor8 release only."
            )

        self.num_iters = 5
        self.M = int(M)
        self.post_process = bool(post_process)
        self.lrp = bool(lrp)
        self.sc_type = sc_type
        self.spatial_context_num = int(spatial_context_num)
        self.space2depth = _SpaceToDepth()
        self.depth2space = _DepthToSpace()

        input_dim = 3 * 4
        self.g_a0 = nn.ModuleList(
            _InvertibleUnit(
                input_dim,
                N,
                flow_permutation=flow_permutation,
                flow_coupling=flow_coupling,
                use_act_norm=use_act_norm,
            )
            for _ in range(depths[0])
        )
        input_dim *= 2
        self.g_a1 = nn.ModuleList(
            _InvertibleUnit(
                input_dim,
                N,
                flow_permutation=flow_permutation,
                flow_coupling=flow_coupling,
                use_act_norm=use_act_norm,
            )
            for _ in range(depths[1])
        )
        input_dim *= 2
        self.g_a2 = nn.ModuleList(
            _InvertibleUnit(
                input_dim,
                N,
                flow_permutation=flow_permutation,
                flow_coupling=flow_coupling,
                use_act_norm=use_act_norm,
            )
            for _ in range(depths[2])
        )
        input_dim *= 2
        self.g_a3 = nn.ModuleList(
            _InvertibleUnit(
                input_dim,
                M,
                flow_permutation=flow_permutation,
                flow_coupling=flow_coupling,
                use_act_norm=use_act_norm,
            )
            for _ in range(depths[3])
        )

        self.post_net = _UNetPost()
        self.channel_split = [48, 48, 24, 12, 6]
        self.initial_scale = nn.Parameter(torch.ones(1, self.channel_split[0], 1, 1))
        internal_channels = 128
        self.cc_transforms = nn.ModuleList(
            nn.Sequential(
                _conv(
                    self.channel_split[index],
                    internal_channels,
                    kernel_size=3,
                    stride=1,
                ),
                nn.GELU(),
                _conv(internal_channels, internal_channels, kernel_size=3, stride=1),
                nn.GELU(),
                _conv(internal_channels, internal_channels, kernel_size=3, stride=1),
                nn.GELU(),
                _conv(internal_channels, internal_channels, kernel_size=3, stride=1),
                nn.GELU(),
                _conv(
                    internal_channels,
                    self.channel_split[index] * 2,
                    kernel_size=3,
                    stride=1,
                ),
            )
            for index in range(1, self.num_iters)
        )
        self.sc_transforms = nn.ModuleList(
            nn.Sequential(
                _MultiStageMaskedConv2d(
                    self.channel_split[index],
                    internal_channels,
                    kernel_size=3,
                    padding=1,
                    stride=1,
                    mask_type="A",
                ),
                nn.GELU(),
                _MultiStageMaskedConv2d(
                    internal_channels,
                    internal_channels,
                    kernel_size=3,
                    padding=1,
                    stride=1,
                    mask_type="B",
                ),
                nn.GELU(),
                _MultiStageMaskedConv2d(
                    internal_channels,
                    internal_channels,
                    kernel_size=3,
                    padding=1,
                    stride=1,
                    mask_type="B",
                ),
                nn.GELU(),
                _MultiStageMaskedConv2d(
                    internal_channels,
                    self.channel_split[index] * 2,
                    kernel_size=3,
                    padding=1,
                    stride=1,
                    mask_type="B",
                ),
            )
            for index in range(self.num_iters)
        )
        self.entropy_parameters = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(
                    self.channel_split[index] * 12 // 3,
                    self.channel_split[index] * 10 // 3,
                    kernel_size=1,
                ),
                nn.GELU(),
                nn.Conv2d(
                    self.channel_split[index] * 10 // 3,
                    self.channel_split[index] * 8 // 3,
                    kernel_size=1,
                ),
                nn.GELU(),
                nn.Conv2d(
                    self.channel_split[index] * 8 // 3,
                    self.channel_split[index] * 6 // 3,
                    kernel_size=1,
                ),
            )
            for index in range(self.num_iters)
        )
        self.gaussian_conditional = GaussianConditional(None)
        self.anchor_num = int(anchor_num)
        gain_channels = sum(self.channel_split)
        self.gain = nn.Parameter(torch.ones(anchor_num, gain_channels, 1, 1))
        self.inv_gain = nn.Parameter(torch.ones(anchor_num, gain_channels, 1, 1))
        self.scale_gain = nn.Parameter(torch.ones(anchor_num, gain_channels, 1, 1))
        self.lower_bound = LowerBound(0.01)
        self.lrp_transforms = nn.ModuleList(
            nn.Sequential(
                _conv(
                    self.channel_split[index] * 2
                    if index > 0
                    else self.channel_split[index],
                    internal_channels,
                    kernel_size=3,
                    stride=1,
                ),
                nn.GELU(),
                _conv(internal_channels, internal_channels, kernel_size=3, stride=1),
                nn.GELU(),
                _conv(internal_channels, internal_channels, kernel_size=3, stride=1),
                nn.GELU(),
                _conv(internal_channels, internal_channels, kernel_size=3, stride=1),
                nn.GELU(),
                _conv(
                    internal_channels,
                    self.channel_split[index],
                    kernel_size=3,
                    stride=1,
                ),
            )
            for index in range(self.num_iters)
        )
        self._qp_index = 0

    def configure_runtime(self, runtime: Mapping[str, Any]) -> None:
        if set(runtime) != {"qp_index"}:
            raise ValueError(
                "MSINN runtime configuration must contain only 'qp_index'."
            )
        qp_index = runtime["qp_index"]
        if isinstance(qp_index, bool) or not isinstance(qp_index, int):
            raise TypeError("MSINN card qp_index must be an integer.")
        if not 0 <= qp_index < self.anchor_num:
            raise ValueError(f"MSINN qp_index must be in [0, {self.anchor_num - 1}].")
        self._qp_index = qp_index

    def _resolve_qp_index(
        self, qp_index: int | float | Sequence[int] | None
    ) -> int | float | Sequence[int]:
        return self._qp_index if qp_index is None else qp_index

    def _gain_vectors(
        self,
        slices: tuple[Tensor, ...],
        slice_index: int,
        qp_index: int | float | Sequence[int],
    ) -> Tensor:
        if isinstance(qp_index, Sequence) and not isinstance(qp_index, (str, bytes)):
            return slices[slice_index][list(qp_index)]
        if isinstance(qp_index, float):
            floor = int(qp_index)
            ceiling = floor + 1
            if not 0 <= floor < ceiling < self.anchor_num:
                raise ValueError(
                    "Interpolated MSINN qp_index must lie within adjacent anchors."
                )
            left = qp_index - floor
            return (
                slices[slice_index][floor : floor + 1] ** (1.0 - left)
                * slices[slice_index][ceiling : ceiling + 1] ** left
            )
        if isinstance(qp_index, bool) or not isinstance(qp_index, int):
            raise TypeError(
                "MSINN qp_index must be an integer, float, or batch sequence."
            )
        if not 0 <= qp_index < self.anchor_num:
            raise ValueError(f"MSINN qp_index must be in [0, {self.anchor_num - 1}].")
        return slices[slice_index][qp_index : qp_index + 1]

    def _analysis_transform(
        self, x: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        x = self.space2depth(x)
        for layer in self.g_a0:
            x = layer(x)
        x1, x2 = x.chunk(2, dim=1)

        x2 = self.space2depth(x2)
        for layer in self.g_a1:
            x2 = layer(x2)
        x2, x3 = x2.chunk(2, dim=1)

        x3 = self.space2depth(x3)
        for layer in self.g_a2:
            x3 = layer(x3)
        x3, x4 = x3.chunk(2, dim=1)

        x4 = self.space2depth(x4)
        for layer in self.g_a3:
            x4 = layer(x4)
        x4, x5 = x4.chunk(2, dim=1)
        return x1, x2, x3, x4, x5

    def _advance_support(
        self,
        slice_index: int,
        y_hat_slice: Tensor,
        support_slices: Tensor | None,
        *,
        include_final: bool,
    ) -> Tensor:
        if slice_index == 0:
            return y_hat_slice
        if support_slices is None:
            raise RuntimeError(
                "MSINN context support is missing for a non-initial slice."
            )
        support = torch.cat((y_hat_slice, support_slices), dim=1)
        if slice_index == 1:
            layers = self.g_a3
        elif slice_index == 2:
            layers = self.g_a2
        elif slice_index == 3:
            layers = self.g_a1
        elif slice_index == 4:
            if not include_final:
                return support_slices
            layers = self.g_a0
        else:
            raise RuntimeError(f"Unexpected MSINN slice index {slice_index}.")
        for layer in reversed(layers):
            support = layer(support, reverse=True)
        return self.depth2space(support)

    def _context_parameters(
        self,
        slice_index: int,
        y_slice: Tensor,
        support_slices: Tensor | None,
    ) -> tuple[Tensor, Tensor]:
        if slice_index == 0:
            scales = torch.zeros_like(y_slice)
            scales[:] = self.initial_scale
            context = torch.cat((scales, torch.zeros_like(scales)), dim=1)
        else:
            if support_slices is None:
                raise RuntimeError("MSINN channel context is missing.")
            context = self.cc_transforms[slice_index - 1](support_slices)
        scales, means = context.chunk(2, dim=1)
        return scales, means

    def _refined_parameters(
        self,
        slice_index: int,
        context: Tensor,
        spatial_context: Tensor,
    ) -> tuple[Tensor, Tensor]:
        return self.entropy_parameters[slice_index](
            torch.cat((context, spatial_context), dim=1)
        ).chunk(2, dim=1)

    def forward(
        self,
        x: Tensor,
        qp_index: int | float | Sequence[int] | None = None,
    ) -> dict[str, Any]:
        qp_index = self._resolve_qp_index(qp_index)
        gain_slices = self.gain.split(self.channel_split, dim=1)
        inv_gain_slices = self.inv_gain.split(self.channel_split, dim=1)
        scale_gain_slices = self.scale_gain.split(self.channel_split, dim=1)
        y = self._analysis_transform(x)
        y_slices = y[::-1]
        y_hat_slices: list[Tensor] = []
        likelihoods: dict[str, Tensor] = {}
        support_slices: Tensor | None = None

        for slice_index, y_slice in enumerate(y_slices):
            gain = self._gain_vectors(gain_slices, slice_index, qp_index)
            inv_gain = self._gain_vectors(inv_gain_slices, slice_index, qp_index)
            scale_gain = self._gain_vectors(scale_gain_slices, slice_index, qp_index)
            scales, means = self._context_parameters(
                slice_index, y_slice, support_slices
            )
            context = torch.cat((scales, means), dim=1)

            if self.num_iters - slice_index <= self.spatial_context_num:
                spatial = torch.zeros(
                    y_slice.shape[0],
                    y_slice.shape[1] * 2,
                    y_slice.shape[2],
                    y_slice.shape[3],
                    device=y_slice.device,
                    dtype=y_slice.dtype,
                )
                scales, means = self._refined_parameters(slice_index, context, spatial)
                residual = (y_slice - means) * self.lower_bound(gain)
                residual_hat = _quantize_ste(residual) * self.lower_bound(inv_gain)
                provisional = residual_hat + means
                if slice_index % 2 == 0:
                    half = provisional.clone()
                    half[:, :, 0::2, 0::2] = 0
                    half[:, :, 1::2, 1::2] = 0
                    spatial = self.sc_transforms[slice_index](half)
                    spatial[:, :, 0::2, 1::2] = 0
                    spatial[:, :, 1::2, 0::2] = 0
                else:
                    half = provisional.clone()
                    half[:, :, 0::2, 1::2] = 0
                    half[:, :, 1::2, 0::2] = 0
                    spatial = self.sc_transforms[slice_index](half)
                    spatial[:, :, 0::2, 0::2] = 0
                    spatial[:, :, 1::2, 1::2] = 0
                scales, means = self._refined_parameters(slice_index, context, spatial)

            residual = (y_slice - means) * self.lower_bound(gain)
            residual_hat = _quantize_ste(residual) * self.lower_bound(inv_gain)
            y_hat_slice = residual_hat + means
            if self.lrp:
                lrp_support = (
                    y_hat_slice
                    if slice_index == 0
                    else torch.cat((y_hat_slice, support_slices), dim=1)
                )
                lrp = 0.5 * torch.tanh(self.lrp_transforms[slice_index](lrp_support))
                y_hat_slice = y_hat_slice + lrp * self.lower_bound(inv_gain)
            y_hat_slices.append(y_hat_slice)
            _, likelihood = self.gaussian_conditional(
                residual,
                scales * self.lower_bound(scale_gain),
                means=None,
            )
            likelihoods[f"y{slice_index}"] = likelihood
            support_slices = self._advance_support(
                slice_index,
                y_hat_slice,
                support_slices,
                include_final=True,
            )

        if support_slices is None:
            raise RuntimeError("MSINN did not produce a reconstruction support tensor.")
        reconstruction = (
            self.post_net(support_slices) if self.post_process else support_slices
        )
        return {
            "x_hat": reconstruction,
            "y": y,
            "y_hat": y_hat_slices,
            "likelihoods": likelihoods,
        }

    def update(self, scale_table: Tensor | None = None, force: bool = False) -> bool:
        if scale_table is None:
            scale_table = get_scale_table()
        return bool(
            self.gaussian_conditional.update_scale_table(scale_table, force=force)
        )

    def load_state_dict(
        self,
        state_dict: Mapping[str, Tensor],
        strict: bool = True,
    ) -> torch.nn.modules.module._IncompatibleKeys:
        if any(key.startswith("gaussian_conditional.") for key in state_dict):
            buffer_names = ["_quantized_cdf", "_offset", "_cdf_length"]
            if "gaussian_conditional.scale_table" in state_dict:
                buffer_names.append("scale_table")
            update_registered_buffers(
                self.gaussian_conditional,
                "gaussian_conditional",
                buffer_names,
                state_dict,
            )
        return super().load_state_dict(state_dict, strict=strict)

    def _coding_tables(self) -> tuple[list[list[int]], list[int], list[int]]:
        return (
            self.gaussian_conditional.quantized_cdf.tolist(),
            self.gaussian_conditional.cdf_length.reshape(-1).int().tolist(),
            self.gaussian_conditional.offset.reshape(-1).int().tolist(),
        )

    def compress(
        self,
        x: Tensor,
        qp_index: int | float | Sequence[int] | None = None,
    ) -> dict[str, Any]:
        qp_index = self._resolve_qp_index(qp_index)
        if x.shape[0] != 1:
            raise ValueError("MSINN actual coding supports one image at a time.")
        gain_slices = self.gain.split(self.channel_split, dim=1)
        inv_gain_slices = self.inv_gain.split(self.channel_split, dim=1)
        scale_gain_slices = self.scale_gain.split(self.channel_split, dim=1)
        y_slices = self._analysis_transform(x)[::-1]
        cdf, cdf_lengths, offsets = self._coding_tables()
        encoder = BufferedRansEncoder()
        symbols: list[int] = []
        indexes: list[int] = []
        support_slices: Tensor | None = None

        for slice_index, y_slice in enumerate(y_slices):
            scales, means = self._context_parameters(
                slice_index, y_slice, support_slices
            )
            context = torch.cat((scales, means), dim=1)
            spatial = torch.zeros(
                y_slice.shape[0],
                y_slice.shape[1] * 2,
                y_slice.shape[2],
                y_slice.shape[3],
                device=y_slice.device,
                dtype=y_slice.dtype,
            )
            scales, means = self._refined_parameters(slice_index, context, spatial)

            if slice_index % 2 == 0:
                anchor, non_anchor = _demultiplex(y_slice)
                anchor_scales, _ = _demultiplex(scales)
                anchor_means, _ = _demultiplex(means)
            else:
                non_anchor, anchor = _demultiplex(y_slice)
                _, anchor_scales = _demultiplex(scales)
                _, anchor_means = _demultiplex(means)

            gain = self._gain_vectors(gain_slices, slice_index, qp_index).repeat(
                1, 2, 1, 1
            )
            inv_gain = self._gain_vectors(
                inv_gain_slices, slice_index, qp_index
            ).repeat(1, 2, 1, 1)
            scale_gain = self._gain_vectors(
                scale_gain_slices, slice_index, qp_index
            ).repeat(1, 2, 1, 1)
            anchor_residual = (anchor - anchor_means) * self.lower_bound(gain)
            anchor_indexes = self.gaussian_conditional.build_indexes(
                anchor_scales * self.lower_bound(scale_gain)
            )
            anchor_symbols = self.gaussian_conditional.quantize(
                anchor_residual, "symbols"
            )
            anchor_hat = anchor_symbols * self.lower_bound(inv_gain) + anchor_means
            symbols.extend(anchor_symbols.reshape(-1).tolist())
            indexes.extend(anchor_indexes.reshape(-1).tolist())

            if slice_index % 2 == 0:
                provisional = _multiplex(anchor_hat, torch.zeros_like(anchor_hat))
                spatial = self.sc_transforms[slice_index](provisional)
                spatial[:, :, 0::2, 1::2] = 0
                spatial[:, :, 1::2, 0::2] = 0
            else:
                provisional = _multiplex(torch.zeros_like(anchor_hat), anchor_hat)
                spatial = self.sc_transforms[slice_index](provisional)
                spatial[:, :, 0::2, 0::2] = 0
                spatial[:, :, 1::2, 1::2] = 0
            scales, means = self._refined_parameters(slice_index, context, spatial)
            if slice_index % 2 == 0:
                _, non_anchor_scales = _demultiplex(scales)
                _, non_anchor_means = _demultiplex(means)
            else:
                non_anchor_scales, _ = _demultiplex(scales)
                non_anchor_means, _ = _demultiplex(means)

            non_anchor_residual = (non_anchor - non_anchor_means) * self.lower_bound(
                gain
            )
            non_anchor_indexes = self.gaussian_conditional.build_indexes(
                non_anchor_scales * self.lower_bound(scale_gain)
            )
            non_anchor_symbols = self.gaussian_conditional.quantize(
                non_anchor_residual, "symbols"
            )
            non_anchor_hat = (
                non_anchor_symbols * self.lower_bound(inv_gain) + non_anchor_means
            )
            symbols.extend(non_anchor_symbols.reshape(-1).tolist())
            indexes.extend(non_anchor_indexes.reshape(-1).tolist())
            y_hat_slice = (
                _multiplex(anchor_hat, non_anchor_hat)
                if slice_index % 2 == 0
                else _multiplex(non_anchor_hat, anchor_hat)
            )
            if self.lrp:
                lrp_support = (
                    y_hat_slice
                    if slice_index == 0
                    else torch.cat((y_hat_slice, support_slices), dim=1)
                )
                lrp = 0.5 * torch.tanh(self.lrp_transforms[slice_index](lrp_support))
                y_hat_slice = y_hat_slice + lrp * self.lower_bound(
                    self._gain_vectors(inv_gain_slices, slice_index, qp_index)
                )
            support_slices = self._advance_support(
                slice_index,
                y_hat_slice,
                support_slices,
                include_final=False,
            )

        encoder.encode_with_indexes(symbols, indexes, cdf, cdf_lengths, offsets)
        return {
            "strings": [[encoder.flush()]],
            "shape": tuple(y_slices[0].shape[-2:]),
        }

    def decompress(
        self,
        strings: Sequence[Sequence[bytes]],
        shape: Sequence[int],
        qp_index: int | float | Sequence[int] | None = None,
    ) -> dict[str, Tensor]:
        qp_index = self._resolve_qp_index(qp_index)
        if len(strings) != 1 or len(strings[0]) != 1:
            raise ValueError("MSINN payload must contain one rANS stream.")
        if len(shape) != 2:
            raise ValueError("MSINN entropy shape must contain height and width.")
        stream = strings[0][0]
        if not isinstance(stream, bytes):
            raise TypeError("MSINN entropy stream must be bytes.")
        height, width = (int(value) for value in shape)
        if height <= 0 or width <= 0:
            raise ValueError("MSINN entropy shape must be positive.")

        inv_gain_slices = self.inv_gain.split(self.channel_split, dim=1)
        scale_gain_slices = self.scale_gain.split(self.channel_split, dim=1)
        cdf, cdf_lengths, offsets = self._coding_tables()
        decoder = RansDecoder()
        decoder.set_stream(stream)
        support_slices: Tensor | None = None

        for slice_index in range(self.num_iters):
            if slice_index == 0:
                slice_height, slice_width = height, width
                scales = self.initial_scale.expand((1, -1, height, width))
                context = torch.cat((scales, torch.zeros_like(scales)), dim=1)
            else:
                if support_slices is None:
                    raise RuntimeError("MSINN decoder context is missing.")
                slice_height = height * 2 ** (slice_index - 1)
                slice_width = width * 2 ** (slice_index - 1)
                context = self.cc_transforms[slice_index - 1](support_slices)
            spatial = torch.zeros_like(context)
            scales, means = self._refined_parameters(slice_index, context, spatial)
            if slice_index % 2 == 0:
                anchor_scales, _ = _demultiplex(scales)
                anchor_means, _ = _demultiplex(means)
            else:
                _, anchor_scales = _demultiplex(scales)
                _, anchor_means = _demultiplex(means)

            inv_gain = self._gain_vectors(
                inv_gain_slices, slice_index, qp_index
            ).repeat(1, 2, 1, 1)
            scale_gain = self._gain_vectors(
                scale_gain_slices, slice_index, qp_index
            ).repeat(1, 2, 1, 1)
            anchor_indexes = self.gaussian_conditional.build_indexes(
                anchor_scales * self.lower_bound(scale_gain)
            )
            anchor_symbols = decoder.decode_stream(
                anchor_indexes.reshape(-1).tolist(), cdf, cdf_lengths, offsets
            )
            anchor_tensor = torch.tensor(anchor_symbols).reshape(
                1, -1, slice_height // 2, slice_width // 2
            )
            anchor_hat = (
                anchor_tensor.type_as(anchor_means) * self.lower_bound(inv_gain)
                + anchor_means
            )

            if slice_index % 2 == 0:
                provisional = _multiplex(anchor_hat, torch.zeros_like(anchor_hat))
                spatial = self.sc_transforms[slice_index](provisional)
                spatial[:, :, 0::2, 1::2] = 0
                spatial[:, :, 1::2, 0::2] = 0
            else:
                provisional = _multiplex(torch.zeros_like(anchor_hat), anchor_hat)
                spatial = self.sc_transforms[slice_index](provisional)
                spatial[:, :, 0::2, 0::2] = 0
                spatial[:, :, 1::2, 1::2] = 0
            scales, means = self._refined_parameters(slice_index, context, spatial)
            if slice_index % 2 == 0:
                _, non_anchor_scales = _demultiplex(scales)
                _, non_anchor_means = _demultiplex(means)
            else:
                non_anchor_scales, _ = _demultiplex(scales)
                non_anchor_means, _ = _demultiplex(means)

            non_anchor_indexes = self.gaussian_conditional.build_indexes(
                non_anchor_scales * self.lower_bound(scale_gain)
            )
            non_anchor_symbols = decoder.decode_stream(
                non_anchor_indexes.reshape(-1).tolist(), cdf, cdf_lengths, offsets
            )
            non_anchor_tensor = torch.tensor(non_anchor_symbols).reshape(
                1, -1, slice_height // 2, slice_width // 2
            )
            non_anchor_hat = (
                non_anchor_tensor.type_as(non_anchor_means) * self.lower_bound(inv_gain)
                + non_anchor_means
            )
            y_hat_slice = (
                _multiplex(anchor_hat, non_anchor_hat)
                if slice_index % 2 == 0
                else _multiplex(non_anchor_hat, anchor_hat)
            )
            if self.lrp:
                lrp_support = (
                    y_hat_slice
                    if slice_index == 0
                    else torch.cat((y_hat_slice, support_slices), dim=1)
                )
                lrp = 0.5 * torch.tanh(self.lrp_transforms[slice_index](lrp_support))
                y_hat_slice = y_hat_slice + lrp * self.lower_bound(
                    self._gain_vectors(inv_gain_slices, slice_index, qp_index)
                )
            support_slices = self._advance_support(
                slice_index,
                y_hat_slice,
                support_slices,
                include_final=True,
            )

        if support_slices is None:
            raise RuntimeError("MSINN decoder did not produce a reconstruction.")
        x_hat = self.post_net(support_slices) if self.post_process else support_slices
        return {"x_hat": x_hat.clamp_(0, 1)}
