# Copyright (c) 2024, FAU LMS
# SPDX-License-Identifier: BSD-3-Clause

"""pWave++ image coding model with a native CompressAI rANS payload.

This is a deliberately narrow compatibility port of the image-only pWave++
graph released in FAU-LMS/Learned-pMCTF.  It keeps the released checkpoint
namespace (``wavelet_transform``, ``context_prediction``, ``dequantModule``,
``context_fusion``, ``QP`` and ``QP_ll``) so the public state dict loads
directly.  The author file container and its C++ coder are not runtime
dependencies: this model uses one standard ``strings`` payload and metadata in
``shape`` through CompressAI's buffered rANS API.

The copied architecture is limited to the pWave++ still-image inference path:
four-level learned lifting, one autoregressive LL band, sequential long-term
subband context, and parallel four-step coding for all remaining bands.  Video
pMCTF, training utilities, progress displays, and the author C++ extensions
are intentionally excluded.
"""

from __future__ import annotations

import math

from collections.abc import Mapping, Sequence
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch import Tensor

from compressai._CXX import pmf_to_quantized_cdf
from compressai.ans import BufferedRansEncoder, RansDecoder
from compressai.layers import MaskedConv2d, conv3x3
from compressai.registry import register_model

__all__ = ["PWavePlusPlus"]


_CDF_BUFFER_NAMES = (
    "_pwave_quantized_cdf",
    "_pwave_cdf_length",
    "_pwave_offset",
)


def _conv2d(
    kernel_size: int,
    in_channels: int,
    out_channels: int,
    *,
    stride: int = 1,
    padding: bool = True,
    kernel_size2: int = 0,
    groups: int = 1,
    initial_weight: Tensor | None = None,
) -> nn.Conv2d:
    """Construct the author graph's ordinary padded convolution."""

    kernel = (
        (kernel_size, kernel_size) if kernel_size2 == 0 else (kernel_size, kernel_size2)
    )
    pad = (kernel_size - 1) // 2 if padding else 0
    layer = nn.Conv2d(
        in_channels,
        out_channels,
        kernel_size=kernel,
        stride=(stride, stride),
        padding=(pad, pad),
        groups=groups,
    )
    if initial_weight is not None:
        if groups > 1:
            initial_weight = torch.repeat_interleave(initial_weight, groups, dim=0)
        layer.weight.data = initial_weight
    return layer


def _masked_conv2d(
    kernel_size: int,
    in_channels: int,
    out_channels: int,
    *,
    mask_type: str,
) -> MaskedConv2d:
    pad = (kernel_size - 1) // 2
    return MaskedConv2d(
        in_channels,
        out_channels,
        kernel_size=(kernel_size, kernel_size),
        stride=(1, 1),
        padding=(pad, pad),
        mask_type=mask_type,
    )


class _PredictUpdate(nn.Module):
    def __init__(self, in_channels: int) -> None:
        super().__init__()
        features = 16
        self.conv1 = conv3x3(in_channels, features)
        self.conv2 = conv3x3(features, features)
        self.conv3 = conv3x3(features, features)
        self.conv4 = conv3x3(features, 1)

    def forward(self, value: Tensor) -> Tensor:
        first = self.conv1(value)
        value = self.conv2(torch.tanh(first))
        value = self.conv3(torch.tanh(value))
        return self.conv4(first + value)


def _split_even_odd(value: Tensor) -> tuple[Tensor, Tensor]:
    return value[:, :, ::2, :], value[:, :, 1::2, :]


def _merge_even_odd(even: Tensor, odd: Tensor) -> Tensor:
    shape = list(even.shape)
    shape[2] *= 2
    value = torch.zeros(shape, dtype=even.dtype, device=even.device)
    value[:, :, ::2, :] = even
    value[:, :, 1::2, :] = odd
    return value


class _PWaveLifting1D(nn.Module):
    """Released learned bior4.4-style lifting branch."""

    _COEFFS = (
        -1.586134342059924,
        -0.052980118572961,
        0.882911075530934,
        0.443506852043971,
        0.869864451624781,
        1.149604398860241,
    )

    def __init__(self, *, bitdepth: int, lossy: bool, in_channels: int = 1) -> None:
        super().__init__()
        self.dynamic_range = float(2**bitdepth)
        self.lossy = lossy
        coeffs = self._COEFFS
        self.conv_P1 = _conv2d(
            3,
            in_channels,
            in_channels,
            padding=False,
            kernel_size2=1,
            groups=in_channels,
            initial_weight=torch.tensor([[0.0], [coeffs[0]], [coeffs[0]]]).view(
                1, 1, 3, 1
            ),
        )
        self.conv_U1 = _conv2d(
            3,
            in_channels,
            in_channels,
            padding=False,
            kernel_size2=1,
            groups=in_channels,
            initial_weight=torch.tensor([[coeffs[1]], [coeffs[1]], [0.0]]).view(
                1, 1, 3, 1
            ),
        )
        self.conv_P2 = _conv2d(
            3,
            in_channels,
            in_channels,
            padding=False,
            kernel_size2=1,
            groups=in_channels,
            initial_weight=torch.tensor([[0.0], [coeffs[2]], [coeffs[2]]]).view(
                1, 1, 3, 1
            ),
        )
        self.conv_U2 = _conv2d(
            3,
            in_channels,
            in_channels,
            padding=False,
            kernel_size2=1,
            groups=in_channels,
            initial_weight=torch.tensor([[coeffs[3]], [coeffs[3]], [0.0]]).view(
                1, 1, 3, 1
            ),
        )
        self.reflectionPadSkip = nn.ReflectionPad2d((0, 0, 1, 1))
        self.P_1 = _PredictUpdate(in_channels)
        self.P_2 = _PredictUpdate(in_channels)
        self.U_1 = _PredictUpdate(in_channels)
        self.U_2 = _PredictUpdate(in_channels)

        # These scalar tensors deliberately remain non-state attributes, as in
        # the released implementation.  That preserves the public raw state
        # dict exactly while retaining float32 source arithmetic.
        self.scale_l = torch.tensor(coeffs[5], requires_grad=True)
        self.scale_h = torch.tensor(coeffs[4], requires_grad=True)

    def _update(self, value: Tensor, conv: nn.Conv2d, net: nn.Module) -> Tensor:
        skip = conv(self.reflectionPadSkip(value))
        return skip + net(skip / self.dynamic_range) * self.dynamic_range * 0.1

    def forward_lift(self, value: Tensor) -> tuple[Tensor, Tensor]:
        low, high = _split_even_odd(value)
        high = high + self._update(low, self.conv_P1, self.P_1)
        low = low + self._update(high, self.conv_U1, self.U_1)
        high = high + self._update(low, self.conv_P2, self.P_2)
        low = low + self._update(high, self.conv_U2, self.U_2)
        if self.lossy:
            low = low * self.scale_l
            high = high * self.scale_h
        return low, high

    def backward_lift(self, low: Tensor, high: Tensor) -> Tensor:
        if self.lossy:
            low = low / self.scale_l
            high = high / self.scale_h
        low = low - self._update(high, self.conv_U2, self.U_2)
        high = high - self._update(low, self.conv_P2, self.P_2)
        low = low - self._update(high, self.conv_U1, self.U_1)
        high = high - self._update(low, self.conv_P1, self.P_1)
        return _merge_even_odd(low, high)


class _PWaveLifting2D(nn.Module):
    def __init__(self, *, bitdepth: int, lossy: bool, in_channels: int = 1) -> None:
        super().__init__()
        self.lift_h = _PWaveLifting1D(
            bitdepth=bitdepth, lossy=lossy, in_channels=in_channels
        )
        # The release aliases the separable vertical branch to the horizontal
        # branch.  PyTorch records both namespaces, which the raw checkpoint
        # also contains.
        self.lift_v = self.lift_h

    def forward_lift_2d(self, value: Tensor) -> dict[str, Tensor]:
        low, high = self.lift_h.forward_lift(value)
        low_t = low.permute((0, 1, 3, 2))
        ll, lh = self.lift_v.forward_lift(low_t)
        high_t = high.permute((0, 1, 3, 2))
        hl, hh = self.lift_v.forward_lift(high_t)
        return {
            "ll": ll.permute((0, 1, 3, 2)),
            "lh": lh.permute((0, 1, 3, 2)),
            "hl": hl.permute((0, 1, 3, 2)),
            "hh": hh.permute((0, 1, 3, 2)),
            "l": low_t,
            "h": high_t,
        }

    def backward_lift_2d(self, subbands: Mapping[str, Tensor]) -> Tensor:
        low = self.lift_v.backward_lift(
            subbands["ll"].permute((0, 1, 3, 2)),
            subbands["lh"].permute((0, 1, 3, 2)),
        ).permute((0, 1, 3, 2))
        high = self.lift_v.backward_lift(
            subbands["hl"].permute((0, 1, 3, 2)),
            subbands["hh"].permute((0, 1, 3, 2)),
        ).permute((0, 1, 3, 2))
        return self.lift_h.backward_lift(low, high)


class _LSTM2D(nn.Module):
    def __init__(self, input_channels: int, hidden_size: int) -> None:
        super().__init__()
        self.conv_in = _conv2d(3, input_channels, hidden_size)
        self.conv_hidden = _conv2d(3, hidden_size, hidden_size)

    def forward(
        self, value: Tensor, hidden: Tensor, cell_state: Tensor
    ) -> tuple[Tensor, Tensor]:
        combined = self.conv_in(value) + self.conv_hidden(hidden)
        forget = torch.sigmoid(combined)
        cell = forget * cell_state + torch.sigmoid(combined) * torch.tanh(combined)
        return torch.sigmoid(combined) * torch.tanh(cell), cell


class _UpsampleModule(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="nearest")
        self.conv = _conv2d(3, channels, channels)

    def forward(self, value: Tensor) -> Tensor:
        return self.conv(self.up(value))


class _SubbandContext(nn.Module):
    def __init__(self, *, in_channels: int = 1, decomp_levels: int = 4) -> None:
        super().__init__()
        self.decomp_levels = decomp_levels
        self.out_channels = 3 * in_channels
        self.hidden_size = 32
        self.LSTM1 = _LSTM2D(in_channels, self.hidden_size)
        self.LSTM2 = _LSTM2D(self.hidden_size, self.hidden_size)
        self.LSTM3 = _LSTM2D(self.hidden_size, self.out_channels)
        self.deconv_h1 = nn.ModuleList(
            _UpsampleModule(self.hidden_size) for _ in range(3)
        )
        self.deconv_c1 = nn.ModuleList(
            _UpsampleModule(self.hidden_size) for _ in range(3)
        )
        self.deconv_h2 = nn.ModuleList(
            _UpsampleModule(self.hidden_size) for _ in range(3)
        )
        self.deconv_c2 = nn.ModuleList(
            _UpsampleModule(self.hidden_size) for _ in range(3)
        )
        self.deconv_h3 = nn.ModuleList(
            _UpsampleModule(self.out_channels) for _ in range(3)
        )
        self.deconv_c3 = nn.ModuleList(
            _UpsampleModule(self.out_channels) for _ in range(3)
        )
        self.lstm1: list[Tensor] | None = None
        self.lstm2: list[Tensor] | None = None
        self.lstm3: list[Tensor] | None = None

    def _one_band(
        self,
        value: Tensor,
        lstm1: list[Tensor],
        lstm2: list[Tensor],
        lstm3: list[Tensor],
    ) -> tuple[list[Tensor], list[Tensor], list[Tensor]]:
        h1, c1 = self.LSTM1(value, *lstm1)
        h2, c2 = self.LSTM2(h1, *lstm2)
        h3, c3 = self.LSTM3(h2, *lstm3)
        return [h1, c1], [h2, c2], [h3, c3]

    def init_sequential(
        self, subband_size: Sequence[int], device: torch.device
    ) -> None:
        shape = list(subband_size)
        shape[1] = self.out_channels
        self.lstm3 = [
            torch.zeros(shape, dtype=torch.float32, device=device),
            torch.zeros(shape, dtype=torch.float32, device=device),
        ]
        shape[1] = self.hidden_size
        self.lstm1 = [
            torch.zeros(shape, dtype=torch.float32, device=device),
            torch.zeros(shape, dtype=torch.float32, device=device),
        ]
        self.lstm2 = [
            torch.zeros(shape, dtype=torch.float32, device=device),
            torch.zeros(shape, dtype=torch.float32, device=device),
        ]

    def forward_one_subband(
        self, value: Tensor, subband_name: str, level: int
    ) -> dict[str, Tensor | None]:
        if self.lstm1 is None or self.lstm2 is None or self.lstm3 is None:
            raise RuntimeError("pWave++ subband context was not initialized.")
        self.lstm1, self.lstm2, self.lstm3 = self._one_band(
            value, self.lstm1, self.lstm2, self.lstm3
        )
        if subband_name == "hh" and level > 0:
            index = level - 1
            self.lstm1[0] = self.deconv_h1[index](self.lstm1[0])
            self.lstm1[1] = self.deconv_c1[index](self.lstm1[1])
            self.lstm2[0] = self.deconv_h2[index](self.lstm2[0])
            self.lstm2[1] = self.deconv_c2[index](self.lstm2[1])
            self.lstm3[0] = self.deconv_h3[index](self.lstm3[0])
            self.lstm3[1] = self.deconv_c3[index](self.lstm3[1])
        return {"context": self.lstm3[0], "init_next": None}


class _PostResBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = _conv2d(3, channels, channels)
        self.lrelu = nn.LeakyReLU(0.2, inplace=True)
        self.conv2 = _conv2d(3, channels, channels)

    def forward(self, value: Tensor) -> Tensor:
        return self.conv2(self.lrelu(self.conv1(value))) + value


class _PostProcess(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.resBlocks = nn.ModuleList(_PostResBlock(64) for _ in range(6))
        self.conv1 = _conv2d(3, 1, 64)
        self.conv2 = _conv2d(3, 64, 64)
        self.conv3 = _conv2d(3, 64, 1)

    def forward(self, value: Tensor) -> Tensor:
        first = self.conv1(value)
        result = first
        for block in self.resBlocks:
            result = block(result)
        return value + self.conv3(self.conv2(result) + first)


class _ContextResidual(nn.Module):
    def __init__(self, features: int) -> None:
        super().__init__()
        self.conv1 = _conv2d(3, features, features)
        self.lrelu = nn.LeakyReLU(0.2, inplace=True)
        self.conv2 = _conv2d(3, features, features)

    def forward(self, value: Tensor) -> Tensor:
        return self.conv2(self.lrelu(self.conv1(value))) + value


class _DepthConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 1), nn.LeakyReLU(negative_slope=0.01)
        )
        self.depth_conv = nn.Conv2d(
            in_channels, in_channels, 3, padding=1, groups=in_channels
        )
        self.conv2 = nn.Conv2d(in_channels, out_channels, 1)
        self.adaptor = (
            None
            if in_channels == out_channels
            else nn.Conv2d(in_channels, out_channels, 1)
        )

    def forward(self, value: Tensor) -> Tensor:
        identity = value if self.adaptor is None else self.adaptor(value)
        return self.conv2(self.depth_conv(self.conv1(value))) + identity


class _ConvFFN(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        internal = max(min(channels * 4, 1024), channels * 2)
        self.conv = nn.Sequential(
            nn.Conv2d(channels, internal, 1),
            nn.LeakyReLU(negative_slope=0.1),
            nn.Conv2d(internal, channels, 1),
            nn.LeakyReLU(negative_slope=0.1),
        )

    def forward(self, value: Tensor) -> Tensor:
        return value + self.conv(value)


class _DepthConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            _DepthConv(in_channels, out_channels), _ConvFFN(out_channels)
        )

    def forward(self, value: Tensor) -> Tensor:
        return self.block(value)


class _FourStepContext(nn.Module):
    """pWave++ parallel four-step entropy-parameter schedule."""

    def __init__(self, *, context_channels: int, lossy: bool) -> None:
        super().__init__()
        features = 112
        self.lossy = lossy
        self.masks: dict[
            tuple[int, int, torch.dtype, torch.device],
            tuple[Tensor, Tensor, Tensor, Tensor],
        ] = {}
        self.y_hierarchical_prior_enc = nn.Sequential(
            _ContextResidual(features), _ContextResidual(features)
        )
        self.conv1_context = _conv2d(3, context_channels, features)
        if context_channels > 1:
            self.lower_level_subband = nn.Sequential(
                nn.Upsample(scale_factor=2, mode="nearest"), _conv2d(3, 1, 1)
            )
        self.y_hierarchical_prior_out = _DepthConvBlock(features, 2)
        self.y_spatial_prior_1 = nn.Sequential(
            _conv2d(3, 1, features), _ContextResidual(features)
        )
        self.y_spatial_prior_1_out = nn.Sequential(
            _ContextResidual(features),
            _ContextResidual(features),
            _conv2d(1, features, 2),
        )
        self.y_spatial_prior_2 = nn.Sequential(
            _conv2d(3, 1, features), _ContextResidual(features)
        )
        self.y_spatial_prior_2_out = nn.Sequential(
            _ContextResidual(features),
            _ContextResidual(features),
            _conv2d(1, features, 2),
        )
        self.y_spatial_prior_3 = nn.Sequential(
            _conv2d(3, 1, features), _ContextResidual(features)
        )
        self.y_spatial_prior_3_out = nn.Sequential(
            _ContextResidual(features),
            _ContextResidual(features),
            _conv2d(1, features, 2),
        )

    def _masks(
        self, height: int, width: int, dtype: torch.dtype, device: torch.device
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        key = (height, width, dtype, device)
        cached = self.masks.get(key)
        if cached is not None:
            return cached
        micros = (
            ((1, 0), (0, 0)),
            ((0, 1), (0, 0)),
            ((0, 0), (1, 0)),
            ((0, 0), (0, 1)),
        )
        generated: list[Tensor] = []
        for micro in micros:
            mask = torch.tensor(micro, dtype=dtype, device=device).repeat(
                (height + 1) // 2, (width + 1) // 2
            )[:height, :width]
            generated.append(mask.unsqueeze(0).unsqueeze(0))
        result = tuple(generated)
        self.masks[key] = result
        return result

    def _prepare_context(self, context: Tensor, previous: Tensor | None) -> Tensor:
        if previous is not None:
            context = torch.cat((context, self.lower_level_subband(previous)), dim=1)
        return self.y_hierarchical_prior_enc(self.conv1_context(context))

    @staticmethod
    def _process(
        value: Tensor, scales: Tensor, means: Tensor, mask: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        masked_scales = scales * mask
        masked_means = means * mask
        residual = (value - masked_means) * mask
        symbols = torch.round(residual)
        return residual, symbols, symbols + masked_means, masked_scales

    def forward(
        self,
        value: Tensor,
        context: Tensor,
        previous: Tensor | None = None,
        *,
        write: bool = False,
    ) -> tuple[Tensor, ...]:
        context = self._prepare_context(context, previous)
        scales_0, means_0 = self.y_hierarchical_prior_out(context).chunk(2, dim=1)
        masks = self._masks(value.shape[-2], value.shape[-1], value.dtype, value.device)
        residual_0, symbols_0, decoded_0, scales_0 = self._process(
            value, scales_0, means_0, masks[0]
        )
        decoded = decoded_0
        params = self.y_spatial_prior_1_out(self.y_spatial_prior_1(decoded) + context)
        scales_1, means_1 = params.chunk(2, dim=1)
        residual_1, symbols_1, decoded_1, scales_1 = self._process(
            value, scales_1, means_1, masks[1]
        )
        decoded = decoded + decoded_1
        params = self.y_spatial_prior_2_out(self.y_spatial_prior_2(decoded) + context)
        scales_2, means_2 = params.chunk(2, dim=1)
        residual_2, symbols_2, decoded_2, scales_2 = self._process(
            value, scales_2, means_2, masks[2]
        )
        decoded = decoded + decoded_2
        params = self.y_spatial_prior_3_out(self.y_spatial_prior_3(decoded) + context)
        scales_3, means_3 = params.chunk(2, dim=1)
        residual_3, symbols_3, decoded_3, scales_3 = self._process(
            value, scales_3, means_3, masks[3]
        )
        decoded = decoded + decoded_3
        if write:
            return (
                symbols_0,
                symbols_1,
                symbols_2,
                symbols_3,
                scales_0,
                scales_1,
                scales_2,
                scales_3,
                decoded,
            )
        return (
            residual_0 + residual_1 + residual_2 + residual_3,
            symbols_0 + symbols_1 + symbols_2 + symbols_3,
            decoded,
            scales_0 + scales_1 + scales_2 + scales_3,
        )

    def decompress(
        self,
        coder: _GaussianCoder,
        decoder: RansDecoder,
        context: Tensor,
        previous: Tensor | None = None,
    ) -> Tensor:
        context = self._prepare_context(context, previous)
        scales_0, means_0 = self.y_hierarchical_prior_out(context).chunk(2, dim=1)
        masks = self._masks(
            scales_0.shape[-2], scales_0.shape[-1], scales_0.dtype, scales_0.device
        )
        decoded = (coder.decode(decoder, scales_0 * masks[0]) + means_0) * masks[0]
        scales_1, means_1 = self.y_spatial_prior_1_out(
            self.y_spatial_prior_1(decoded) + context
        ).chunk(2, dim=1)
        decoded = (
            decoded + (coder.decode(decoder, scales_1 * masks[1]) + means_1) * masks[1]
        )
        scales_2, means_2 = self.y_spatial_prior_2_out(
            self.y_spatial_prior_2(decoded) + context
        ).chunk(2, dim=1)
        decoded = (
            decoded + (coder.decode(decoder, scales_2 * masks[2]) + means_2) * masks[2]
        )
        scales_3, means_3 = self.y_spatial_prior_3_out(
            self.y_spatial_prior_3(decoded) + context
        ).chunk(2, dim=1)
        return (
            decoded + (coder.decode(decoder, scales_3 * masks[3]) + means_3) * masks[3]
        )


class _MaskResidual(nn.Module):
    def __init__(self, features: int) -> None:
        super().__init__()
        self.conv1 = _masked_conv2d(3, features, features, mask_type="B")
        self.lrelu = nn.LeakyReLU(0.2, inplace=True)
        self.conv2 = _masked_conv2d(3, features, features, mask_type="B")
        self.conv1_input: Tensor | None = None
        self.conv2_input: Tensor | None = None
        self.maskedWeight1: Tensor | None = None
        self.maskedWeight2: Tensor | None = None

    def forward(self, value: Tensor) -> Tensor:
        return self.conv2(self.lrelu(self.conv1(value))) + value

    def init_sequential(self, value: Tensor) -> None:
        self.conv1_input = torch.zeros_like(value)
        self.conv2_input = torch.zeros_like(value)
        self.maskedWeight1 = self.conv1.weight * self.conv1.mask
        self.maskedWeight2 = self.conv2.weight * self.conv2.mask

    def forward_sequential(self, value: Tensor, row: int, col: int) -> Tensor:
        if any(
            item is None
            for item in (
                self.conv1_input,
                self.conv2_input,
                self.maskedWeight1,
                self.maskedWeight2,
            )
        ):
            raise RuntimeError("pWave++ masked residual was not initialized.")
        assert self.conv1_input is not None and self.conv2_input is not None
        assert self.maskedWeight1 is not None and self.maskedWeight2 is not None
        self.conv1_input[:, :, row + 1 : row + 2, col + 1 : col + 2] = value
        local = self.conv1_input[:, :, row : row + 3, col : col + 3]
        result = F.conv2d(local, self.maskedWeight1, bias=self.conv1.bias)
        result = self.lrelu(result)
        self.conv2_input[:, :, row + 1 : row + 2, col + 1 : col + 2] = result
        local = self.conv2_input[:, :, row : row + 3, col : col + 3]
        return F.conv2d(local, self.maskedWeight2, bias=self.conv2.bias) + value


class _LLContext(nn.Module):
    """Released PixelCNN LL entropy-parameter predictor."""

    def __init__(self) -> None:
        super().__init__()
        features = 128
        self.sequential_init = False
        self.num_features = features
        self.maskedConv1 = _masked_conv2d(3, 1, features, mask_type="A")
        self.residualBlocks = nn.ModuleList(_MaskResidual(features) for _ in range(2))
        self.maskedConv2 = _masked_conv2d(3, features, features, mask_type="B")
        self.lrelu = nn.LeakyReLU(0.2, inplace=True)
        self.convs = nn.ModuleList(
            [
                _conv2d(1, features, features),
                _conv2d(1, features, features),
                _conv2d(1, features, 2),
            ]
        )
        self.mask1: Tensor | None = None
        self.maskedConv2_input: Tensor | None = None
        self.maskedWeight1: Tensor | None = None
        self.maskedWeight2: Tensor | None = None

    def forward(self, value: Tensor) -> Tensor:
        result = self.maskedConv1(value)
        first = result
        for block in self.residualBlocks:
            result = block(result)
        result = self.lrelu(self.maskedConv2(result + first))
        for index, conv in enumerate(self.convs):
            result = conv(result)
            if index < len(self.convs) - 1:
                result = self.lrelu(result)
        return result

    def init_sequential(self, value: Tensor) -> None:
        self.maskedWeight1 = self.maskedConv1.weight * self.maskedConv1.mask
        size = list(value.shape)
        size[1] = self.num_features
        self.mask1 = self.maskedConv1.mask[0].unsqueeze(0).repeat(size[0], 1, 1, 1)
        self.maskedConv2_input = torch.zeros(
            size, dtype=value.dtype, device=value.device
        )
        self.maskedWeight2 = self.maskedConv2.weight * self.maskedConv2.mask
        for block in self.residualBlocks:
            block.init_sequential(self.maskedConv2_input)
        self.sequential_init = True

    def forward_sequential(self, symbols: Tensor, row: int, col: int) -> Tensor:
        if not self.sequential_init:
            self.init_sequential(symbols)
        if any(
            item is None
            for item in (
                self.mask1,
                self.maskedConv2_input,
                self.maskedWeight1,
                self.maskedWeight2,
            )
        ):
            raise RuntimeError("pWave++ LL context was not initialized.")
        assert self.mask1 is not None and self.maskedConv2_input is not None
        assert self.maskedWeight1 is not None and self.maskedWeight2 is not None
        crop = symbols[:, :, row : row + 3, col : col + 3].detach().clone()
        crop[self.mask1 == 0] = 0
        result = F.conv2d(crop, self.maskedWeight1, bias=self.maskedConv1.bias)
        first = result
        for block in self.residualBlocks:
            result = block.forward_sequential(result, row, col)
        result = result + first
        self.maskedConv2_input[:, :, row + 1 : row + 2, col + 1 : col + 2] = result
        result = F.conv2d(
            self.maskedConv2_input[:, :, row : row + 3, col : col + 3],
            self.maskedWeight2,
            bias=self.maskedConv2.bias,
        )
        result = self.lrelu(result)
        for index, conv in enumerate(self.convs):
            result = conv(result)
            if index < len(self.convs) - 1:
                result = self.lrelu(result)
        return result


class _GaussianCoder:
    """Fixed Laplace CDF table using the native CompressAI rANS interface."""

    scale_min = 0.01
    scale_max = 64.0
    scale_levels = 256

    def __init__(self, model: PWavePlusPlus) -> None:
        self.model = model

    @property
    def _log_min(self) -> float:
        return math.log(self.scale_min)

    @property
    def _log_step(self) -> float:
        return (math.log(self.scale_max) - self._log_min) / (self.scale_levels - 1)

    def build_indexes(self, scales: Tensor) -> list[int]:
        indexes = (
            (torch.log(scales.clamp_min(1e-5)) - self._log_min) / self._log_step
        ).clamp_(0, self.scale_levels - 1)
        return indexes.to(torch.int32).reshape(-1).detach().cpu().tolist()

    def _cdf_info(self) -> tuple[list[list[int]], list[int], list[int]]:
        if not all(name in self.model._buffers for name in _CDF_BUFFER_NAMES):
            raise RuntimeError(
                "pWave++ CDF tables are missing; run update(force=True) first."
            )
        cached = self.model._cdf_lists_cache
        if cached is not None:
            return cached
        cdf, lengths, offsets = (
            self.model._buffers[name].detach().cpu() for name in _CDF_BUFFER_NAMES
        )
        result = (
            cdf.to(torch.int32).tolist(),
            lengths.reshape(-1).to(torch.int32).tolist(),
            offsets.reshape(-1).to(torch.int32).tolist(),
        )
        self.model._cdf_lists_cache = result
        return result

    @staticmethod
    def _symbols(value: Tensor) -> list[int]:
        return value.reshape(-1).round().to(torch.int32).detach().cpu().tolist()

    def encode(
        self, encoder: BufferedRansEncoder, symbols: Tensor, scales: Tensor
    ) -> None:
        cdf, lengths, offsets = self._cdf_info()
        encoder.encode_with_indexes(
            self._symbols(symbols), self.build_indexes(scales), cdf, lengths, offsets
        )

    def decode(self, decoder: RansDecoder, scales: Tensor) -> Tensor:
        cdf, lengths, offsets = self._cdf_info()
        values = decoder.decode_stream(
            self.build_indexes(scales), cdf, lengths, offsets
        )
        return torch.tensor(values, dtype=scales.dtype, device=scales.device).reshape(
            scales.shape
        )


@register_model("pwave-plus-plus")
class PWavePlusPlus(nn.Module):
    """Public pWave++ MSE variable-rate model (q0–q20)."""

    def __init__(
        self, *, bitdepth: int = 8, decomp_levels: int = 4, lossy: bool = True
    ) -> None:
        super().__init__()
        if bitdepth != 8 or decomp_levels != 4 or not lossy:
            raise ValueError(
                "The released pWave++ image checkpoint is fixed to lossy 8-bit four-level coding."
            )
        self.bitdepth = bitdepth
        self.dynamic_range = float(2**bitdepth)
        self.lossy = lossy
        self.decomp_levels = decomp_levels
        self.mse = nn.MSELoss(reduction="mean")
        self.wavelet_transform = _PWaveLifting2D(bitdepth=bitdepth, lossy=lossy)
        self.context_prediction = _SubbandContext(decomp_levels=decomp_levels)
        self.dequantModule = _PostProcess()
        self.context_fusion = nn.ModuleDict(
            {
                str(level): nn.ModuleDict(
                    {
                        subband: _FourStepContext(
                            context_channels=2 if level < decomp_levels - 1 else 1,
                            lossy=lossy,
                        )
                        for subband in ("lh", "hl", "hh")
                    }
                )
                for level in range(decomp_levels)
            }
        )
        self.context_fusion[str(decomp_levels - 1)]["ll"] = _LLContext()
        self.QP = nn.Parameter(torch.full((2, 1, 1, 1), 1 / 16, dtype=torch.float32))
        self.QP_ll = nn.Parameter(torch.full((2, 1, 1, 1), 1 / 16, dtype=torch.float32))
        self._q_index = 0
        self._cdf_lists_cache: tuple[list[list[int]], list[int], list[int]] | None = (
            None
        )
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if (
            isinstance(module, (nn.Linear, nn.Conv2d))
            and module.weight.shape[-1] == module.weight.shape[-2]
        ):
            nn.init.trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)

    @staticmethod
    def get_qp_num() -> int:
        return 21

    def configure_runtime(self, runtime: Mapping[str, Any]) -> None:
        if set(runtime) != {"q_index"}:
            raise ValueError("pWave++ runtime must contain only q_index.")
        q_index = runtime["q_index"]
        if (
            not isinstance(q_index, int)
            or isinstance(q_index, bool)
            or not 0 <= q_index < self.get_qp_num()
        ):
            raise ValueError("pWave++ q_index must be an integer from 0 through 20.")
        self._q_index = q_index

    def _q_scales(self, q_index: int) -> tuple[Tensor, Tensor]:
        step = (torch.log(self.QP[1:2]) - torch.log(self.QP[0:1])) / (
            self.get_qp_num() - 1
        )
        scale = torch.exp(torch.log(self.QP[0:1]) + step * q_index)
        step_ll = (torch.log(self.QP_ll[1:2]) - torch.log(self.QP_ll[0:1])) / (
            self.get_qp_num() - 1
        )
        scale_ll = torch.exp(torch.log(self.QP_ll[0:1]) + step_ll * q_index)
        return scale, scale_ll

    def _materialize_cdf_buffers(
        self, reference: Mapping[str, Tensor] | None = None
    ) -> None:
        if "_pwave_quantized_cdf" in self._buffers:
            return
        for name in _CDF_BUFFER_NAMES:
            value = None if reference is None else reference.get(name)
            self.register_buffer(
                name,
                torch.empty(0, dtype=torch.int32)
                if value is None
                else torch.empty_like(value),
            )

    def load_state_dict(self, state_dict: Mapping[str, Tensor], strict: bool = True):  # type: ignore[override]
        if any(name in state_dict for name in _CDF_BUFFER_NAMES):
            self._materialize_cdf_buffers(state_dict)
        return super().load_state_dict(state_dict, strict=strict)

    def update(self, force: bool = False) -> bool:
        if not force and all(name in self._buffers for name in _CDF_BUFFER_NAMES):
            return False
        table = torch.exp(
            torch.linspace(
                math.log(_GaussianCoder.scale_min),
                math.log(_GaussianCoder.scale_max),
                _GaussianCoder.scale_levels,
                device=self.QP.device,
                dtype=self.QP.dtype,
            )
        )
        center = torch.full_like(table, 50, dtype=torch.int32)
        distribution = torch.distributions.laplace.Laplace(
            torch.zeros_like(table), table
        )
        for value in range(50, 1, -1):
            samples = torch.full_like(table, value)
            center = torch.where(
                distribution.cdf(samples) > 0.9999,
                torch.full_like(center, value),
                center,
            )
        length = 2 * center + 1
        max_length = int(length.max().item())
        samples = (
            torch.arange(max_length, device=table.device, dtype=table.dtype)
            - center[:, None]
        )
        distribution = torch.distributions.laplace.Laplace(
            torch.zeros_like(samples), table[:, None]
        )
        upper = distribution.cdf(samples + 0.5)
        lower = distribution.cdf(samples - 0.5)
        pmf = upper - lower
        cdf = torch.zeros((len(length), max_length + 2), dtype=torch.int32)
        for index, row in enumerate(pmf):
            probabilities = torch.cat(
                (row[: int(length[index].item())], 2 * lower[index, :1])
            )
            quantized = pmf_to_quantized_cdf(probabilities.detach().cpu().tolist(), 16)
            cdf[index, : len(quantized)] = torch.tensor(quantized, dtype=torch.int32)
        self._materialize_cdf_buffers()
        self._buffers["_pwave_quantized_cdf"] = cdf.to(self.QP.device)
        self._buffers["_pwave_cdf_length"] = (length + 2).to(self.QP.device)
        self._buffers["_pwave_offset"] = (-center).to(self.QP.device)
        self._cdf_lists_cache = None
        return True

    def _require_compatible_input(self, value: Tensor) -> None:
        if value.ndim != 4 or value.shape[0] != 1 or value.shape[1] not in (1, 3):
            raise ValueError(
                "pWave++ standard coding requires a single 1- or 3-channel image tensor."
            )
        height, width = value.shape[-2:]
        if height % 64 or width % 64:
            raise ValueError(
                "pWave++ standard coding requires dimensions divisible by 64."
            )

    @staticmethod
    def _flatten_channels(value: Tensor) -> Tensor:
        return torch.cat(
            [value[:, index : index + 1] for index in range(value.shape[1])], dim=0
        )

    @staticmethod
    def _restore_channels(value: Tensor, channels: int) -> Tensor:
        return torch.cat([value[index : index + 1] for index in range(channels)], dim=1)

    def _analysis(self, value: Tensor) -> dict[int, dict[str, Tensor]]:
        subbands: dict[int, dict[str, Tensor]] = {}
        low = value
        for level in range(self.decomp_levels):
            subbands[level] = self.wavelet_transform.forward_lift_2d(low)
            low = subbands[level]["ll"]
        return subbands

    def _synthesis(self, subbands: dict[int, dict[str, Tensor]]) -> Tensor:
        result: Tensor | None = None
        for level in range(self.decomp_levels - 1, -1, -1):
            result = self.wavelet_transform.backward_lift_2d(subbands[level])
            if level:
                subbands[level - 1]["ll"] = result
        assert result is not None
        return result

    @staticmethod
    def _laplace_bits(symbols: Tensor, scales: Tensor) -> Tensor:
        distribution = torch.distributions.laplace.Laplace(
            torch.zeros_like(scales), scales.clamp(1e-5, 1e10)
        )
        probabilities = distribution.cdf(symbols + 0.5) - distribution.cdf(
            symbols - 0.5
        )
        return (-torch.log(probabilities + 1e-5) / math.log(2.0)).clamp_min(0).sum()

    def _encode_ll(
        self,
        values: Tensor,
        *,
        coder: _GaussianCoder,
        encoder: BufferedRansEncoder | None,
    ) -> tuple[Tensor, Tensor]:
        context_model = self.context_fusion[str(self.decomp_levels - 1)]["ll"]
        assert isinstance(context_model, _LLContext)
        context_model.sequential_init = False
        reconstructed = torch.zeros_like(values)
        context_values = F.pad(reconstructed, (1, 1, 1, 1))
        bits = torch.zeros((), device=values.device, dtype=values.dtype)
        try:
            for row in range(values.shape[-2]):
                for col in range(values.shape[-1]):
                    scales, means = context_model.forward_sequential(
                        context_values, row, col
                    ).chunk(2, dim=1)
                    source = values[:, :, row : row + 1, col : col + 1].round()
                    symbols = (source - means).round()
                    decoded = (symbols + means).round()
                    reconstructed[:, :, row : row + 1, col : col + 1] = decoded
                    context_values[:, :, row + 1 : row + 2, col + 1 : col + 2] = decoded
                    bits = bits + self._laplace_bits(symbols, scales)
                    if encoder is not None:
                        coder.encode(encoder, symbols, scales)
        finally:
            context_model.sequential_init = False
        return reconstructed, bits

    def _coded_subbands(
        self,
        value: Tensor,
        q_scale: Tensor,
        q_scale_ll: Tensor,
        *,
        encoder: BufferedRansEncoder | None,
    ) -> tuple[dict[int, dict[str, Tensor]], Tensor]:
        source = self._analysis(value)
        reconstructed: dict[int, dict[str, Tensor]] = {
            level: {} for level in range(self.decomp_levels)
        }
        ll = torch.round(
            (source[self.decomp_levels - 1]["ll"] * q_scale_ll).clamp(-8192, 8192)
        )
        gaussian = _GaussianCoder(self)
        ll_hat, bits = self._encode_ll(ll, coder=gaussian, encoder=encoder)
        reconstructed[self.decomp_levels - 1]["ll"] = ll_hat
        self.context_prediction.init_sequential(list(ll_hat.shape), ll_hat.device)
        context = self.context_prediction.forward_one_subband(
            ll_hat, "ll", self.decomp_levels - 1
        )["context"]
        assert isinstance(context, Tensor)
        for level in range(self.decomp_levels - 1, -1, -1):
            for index, subband in enumerate(("lh", "hl", "hh")):
                current_context = context.chunk(3, dim=1)[index]
                previous = (
                    reconstructed[level + 1][subband]
                    if level < self.decomp_levels - 1
                    else None
                )
                current = (source[level][subband] * q_scale).clamp(-8192, 8192)
                model = self.context_fusion[str(level)][subband]
                assert isinstance(model, _FourStepContext)
                output = model.forward(current, current_context, previous, write=True)
                symbols = output[:4]
                scales = output[4:8]
                decoded = output[8]
                assert isinstance(decoded, Tensor)
                reconstructed[level][subband] = decoded
                for symbols_part, scales_part in zip(symbols, scales, strict=True):
                    assert isinstance(symbols_part, Tensor) and isinstance(
                        scales_part, Tensor
                    )
                    bits = bits + self._laplace_bits(symbols_part, scales_part)
                    if encoder is not None:
                        gaussian.encode(encoder, symbols_part, scales_part)
                context = self.context_prediction.forward_one_subband(
                    decoded, subband, level
                )["context"]
                assert isinstance(context, Tensor)
        return reconstructed, bits

    def _released_forward_one_channel(
        self, value: Tensor, q_scale: Tensor, q_scale_ll: Tensor
    ) -> tuple[Tensor, Tensor]:
        """Evaluate the released continuous forward graph for diagnostics.

        This follows the author training/evaluation forward path, including its
        dense masked LL pass.  It is intentionally private: standard estimate
        mode below uses decoder-equivalent LL materialization so its reported
        quality matches ordinary ``compress``/``decompress``.
        """

        source = self._analysis(value)
        reconstructed: dict[int, dict[str, Tensor]] = {
            level: {} for level in range(self.decomp_levels)
        }
        ll_hat = torch.round(
            (source[self.decomp_levels - 1]["ll"] * q_scale_ll).clamp(-8192, 8192)
        )
        ll_model = self.context_fusion[str(self.decomp_levels - 1)]["ll"]
        assert isinstance(ll_model, _LLContext)
        scales, means = ll_model(ll_hat).chunk(2, dim=1)
        bits = self._laplace_bits(ll_hat - means, scales)
        reconstructed[self.decomp_levels - 1]["ll"] = ll_hat
        self.context_prediction.init_sequential(list(ll_hat.shape), ll_hat.device)
        context = self.context_prediction.forward_one_subband(
            ll_hat, "ll", self.decomp_levels - 1
        )["context"]
        assert isinstance(context, Tensor)
        for level in range(self.decomp_levels - 1, -1, -1):
            for index, subband in enumerate(("lh", "hl", "hh")):
                current_context = context.chunk(3, dim=1)[index]
                previous = (
                    reconstructed[level + 1][subband]
                    if level < self.decomp_levels - 1
                    else None
                )
                model = self.context_fusion[str(level)][subband]
                assert isinstance(model, _FourStepContext)
                residual, symbols, decoded, scales = model(
                    (source[level][subband] * q_scale).clamp(-8192, 8192),
                    current_context,
                    previous,
                )
                del residual
                reconstructed[level][subband] = decoded
                bits = bits + self._laplace_bits(symbols, scales)
                context = self.context_prediction.forward_one_subband(
                    decoded, subband, level
                )["context"]
                assert isinstance(context, Tensor)
        return self._reconstruct(reconstructed, q_scale, q_scale_ll), bits

    def _reconstruct(
        self,
        subbands: dict[int, dict[str, Tensor]],
        q_scale: Tensor,
        q_scale_ll: Tensor,
    ) -> Tensor:
        dequantized: dict[int, dict[str, Tensor]] = {
            level: {} for level in range(self.decomp_levels)
        }
        for level in range(self.decomp_levels):
            for subband, value in subbands[level].items():
                dequantized[level][subband] = value / (
                    q_scale_ll if subband == "ll" else q_scale
                )
        return (
            self.dequantModule(self._synthesis(dequantized) / self.dynamic_range)
            * self.dynamic_range
        )

    def forward(self, value: Tensor) -> dict[str, Tensor]:
        self._require_compatible_input(value)
        q_scale, q_scale_ll = self._q_scales(self._q_index)
        flat = self._flatten_channels(value * self.dynamic_range)
        subbands, bits = self._coded_subbands(flat, q_scale, q_scale_ll, encoder=None)
        reconstructed = self._restore_channels(
            self._reconstruct(subbands, q_scale, q_scale_ll) / self.dynamic_range,
            value.shape[1],
        )
        return {"x_hat": reconstructed, "estimated_bits": bits}

    def compress(self, value: Tensor) -> dict[str, object]:
        self._require_compatible_input(value)
        if not all(name in self._buffers for name in _CDF_BUFFER_NAMES):
            raise RuntimeError(
                "pWave++ requires update(force=True) before actual coding."
            )
        q_scale, q_scale_ll = self._q_scales(self._q_index)
        flat = self._flatten_channels(value * self.dynamic_range)
        encoder = BufferedRansEncoder()
        self._coded_subbands(flat, q_scale, q_scale_ll, encoder=encoder)
        height, width = value.shape[-2:]
        return {
            "strings": [encoder.flush()],
            "shape": {
                "height": int(height),
                "width": int(width),
                "channels": int(value.shape[1]),
                "q_index": self._q_index,
            },
        }

    def _decode_ll(
        self,
        decoder: RansDecoder,
        shape: Sequence[int],
        coder: _GaussianCoder,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tensor:
        context_model = self.context_fusion[str(self.decomp_levels - 1)]["ll"]
        assert isinstance(context_model, _LLContext)
        context_model.sequential_init = False
        reconstructed = torch.zeros(tuple(shape), dtype=dtype, device=device)
        context_values = F.pad(reconstructed, (1, 1, 1, 1))
        try:
            for row in range(reconstructed.shape[-2]):
                for col in range(reconstructed.shape[-1]):
                    scales, means = context_model.forward_sequential(
                        context_values, row, col
                    ).chunk(2, dim=1)
                    decoded = (coder.decode(decoder, scales) + means).round()
                    reconstructed[:, :, row : row + 1, col : col + 1] = decoded
                    context_values[:, :, row + 1 : row + 2, col + 1 : col + 2] = decoded
        finally:
            context_model.sequential_init = False
        return reconstructed

    def decompress(
        self, strings: list[object], shape: Mapping[str, object]
    ) -> dict[str, Tensor]:
        if (
            not isinstance(strings, list)
            or len(strings) != 1
            or not isinstance(strings[0], bytes)
        ):
            raise TypeError("pWave++ expects one native rANS payload in strings.")
        if not isinstance(shape, Mapping):
            raise TypeError("pWave++ shape metadata must be a mapping.")
        try:
            height = int(shape["height"])
            width = int(shape["width"])
            channels = int(shape["channels"])
            q_index = int(shape["q_index"])
        except (KeyError, TypeError, ValueError) as error:
            raise TypeError("pWave++ shape metadata is incomplete.") from error
        if (
            height <= 0
            or width <= 0
            or height % 64
            or width % 64
            or channels not in (1, 3)
        ):
            raise ValueError("pWave++ shape metadata is unsupported.")
        if not 0 <= q_index < self.get_qp_num():
            raise ValueError("pWave++ stream q_index is unsupported.")
        if not all(name in self._buffers for name in _CDF_BUFFER_NAMES):
            raise RuntimeError("pWave++ requires CDF tables before decoding.")
        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype
        decoder = RansDecoder()
        decoder.set_stream(strings[0])
        coder = _GaussianCoder(self)
        ll_shape = (channels, 1, height // 16, width // 16)
        reconstructed: dict[int, dict[str, Tensor]] = {
            level: {} for level in range(self.decomp_levels)
        }
        ll_hat = self._decode_ll(decoder, ll_shape, coder, device, dtype)
        reconstructed[self.decomp_levels - 1]["ll"] = ll_hat
        self.context_prediction.init_sequential(list(ll_hat.shape), device)
        context = self.context_prediction.forward_one_subband(
            ll_hat, "ll", self.decomp_levels - 1
        )["context"]
        assert isinstance(context, Tensor)
        for level in range(self.decomp_levels - 1, -1, -1):
            size = (
                channels,
                1,
                height // (2 ** (level + 1)),
                width // (2 ** (level + 1)),
            )
            for index, subband in enumerate(("lh", "hl", "hh")):
                current_context = context.chunk(3, dim=1)[index]
                previous = (
                    reconstructed[level + 1][subband]
                    if level < self.decomp_levels - 1
                    else None
                )
                model = self.context_fusion[str(level)][subband]
                assert isinstance(model, _FourStepContext)
                # Context determines spatial size; this explicit check catches
                # malformed metadata before any inverse transform.
                if tuple(current_context.shape[-2:]) != tuple(size[-2:]):
                    raise RuntimeError(
                        "pWave++ context shape does not match stream metadata."
                    )
                decoded = model.decompress(coder, decoder, current_context, previous)
                reconstructed[level][subband] = decoded
                context = self.context_prediction.forward_one_subband(
                    decoded, subband, level
                )["context"]
                assert isinstance(context, Tensor)
        q_scale, q_scale_ll = self._q_scales(q_index)
        value = self._restore_channels(
            self._reconstruct(reconstructed, q_scale, q_scale_ll) / self.dynamic_range,
            channels,
        )
        return {"x_hat": value}
