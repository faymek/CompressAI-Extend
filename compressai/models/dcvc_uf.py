# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""DCVC-UF-Intra compatibility model with a standard CompressAI payload.

The official DCVC-UF release keeps the image transform in Python but delegates
inference and entropy coding to a fused CUTLASS/CUDA proxy.  This narrow port
retains the released transform namespace so ``cvpr2026_image.pth.tar`` can
strict-load directly, while using CompressAI's buffered rANS implementation
for one standard ``strings`` payload.  It deliberately excludes the author's
video path, file container, CPU worker pool, and CUDA inference extension.

The payload contains the learned ``z`` symbols followed by the four spatial
checkerboard ``y`` schedules.  Image dimensions, latent dimensions, and the
selected checkpoint-held QP are decoder syntax/runtime controls rather than
entropy-payload bytes, following the repository's research-interface policy.
"""

from __future__ import annotations

import math

from collections import OrderedDict
from collections.abc import Mapping, Sequence
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch import Tensor

from compressai.ans import BufferedRansEncoder, RansDecoder
from compressai.entropy_models.entropy_models import pmf_to_quantized_cdf
from compressai.registry import register_model

from .base import CompressionModel

__all__ = ["DCVCUFIntra"]


_CDF_BUFFER_NAMES = (
    "_z_quantized_cdf",
    "_z_cdf_length",
    "_z_offset",
    "_gaussian_quantized_cdf",
    "_gaussian_cdf_length",
    "_gaussian_offset",
)
_QP_NUM = 64
_ENC_DEC_CHANNELS = 384
_Y_CHANNELS = 256
_Z_CHANNELS = 128
_MAX_CODING_VALUE = 8
_SCALE_MIN = 0.11
_SCALE_MAX = 16.0
_SCALE_LEVELS = 128
_INV_SQRT_2 = 2**-0.5


def _rgb_to_ycbcr(value: Tensor) -> Tensor:
    """Apply the released BT.709 RGB-to-YCbCr transform."""

    red, green, blue = value.chunk(3, dim=1)
    luminance = 0.2126 * red + 0.7152 * green + 0.0722 * blue
    cb = 0.5 * (blue - luminance) / (1.0 - 0.0722) + 0.5
    cr = 0.5 * (red - luminance) / (1.0 - 0.2126) + 0.5
    return torch.cat((luminance, cb, cr), dim=1).clamp_(0.0, 1.0)


def _ycbcr_to_rgb(value: Tensor) -> Tensor:
    """Invert :func:`_rgb_to_ycbcr` using the released BT.709 constants."""

    dtype = value.dtype
    value = value.float()
    luminance, cb, cr = value.chunk(3, dim=1)
    red = luminance + (2.0 - 2.0 * 0.2126) * (cr - 0.5)
    blue = luminance + (2.0 - 2.0 * 0.0722) * (cb - 0.5)
    green = (luminance - 0.2126 * red - 0.0722 * blue) / 0.7152
    return torch.cat((red, green, blue), dim=1).clamp_(0.0, 1.0).to(dtype)


class _QuantizeSTE(torch.autograd.Function):
    """Released round-with-straight-through-estimator primitive."""

    @staticmethod
    def forward(ctx: Any, value: Tensor) -> Tensor:
        return torch.round(value)

    @staticmethod
    def backward(ctx: Any, gradient: Tensor) -> Tensor:
        return gradient


class _WSiLU(nn.Module):
    def forward(self, value: Tensor) -> Tensor:
        return torch.sigmoid(4.0 * value) * value


class _WSiLUChunkAdd(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.wsilu = _WSiLU()

    def forward(self, value: Tensor) -> Tensor:
        value = self.wsilu(value)
        return value[:, 0::4] + value[:, 1::4] + value[:, 2::4] + value[:, 3::4]


class _DepthConvBlock(nn.Module):
    """Released depthwise residual block, including its state-dict layout."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        dcb2: bool = False,
        shortcut: bool = False,
        force_adaptor: bool = False,
    ) -> None:
        super().__init__()
        self.adaptor: nn.Conv2d | None = None
        if in_channels != out_channels or force_adaptor:
            self.adaptor = nn.Conv2d(in_channels, out_channels, 1)
        channel_ratio = 2 if dcb2 else 1
        if dcb2 and shortcut:
            raise ValueError("DCVC-UF dcb2 blocks do not support a shortcut.")
        self.shortcut = bool(shortcut)
        self.dc = nn.Sequential(
            nn.Conv2d(out_channels, out_channels // channel_ratio, 1),
            _WSiLU(),
            nn.Conv2d(
                out_channels // channel_ratio,
                out_channels // channel_ratio,
                3,
                padding=1,
                groups=out_channels // channel_ratio,
            ),
            nn.Conv2d(out_channels // channel_ratio, out_channels, 1),
        )
        self.ffn = nn.Sequential(
            nn.Conv2d(out_channels, out_channels * 4 // channel_ratio, 1),
            _WSiLUChunkAdd(),
            nn.Conv2d(out_channels // channel_ratio, out_channels, 1),
        )

    def forward(self, value: Tensor) -> Tensor:
        if self.adaptor is not None:
            value = self.adaptor(value)
        output = self.dc(value) + value
        output = self.ffn(output) + output
        return output + value if self.shortcut else output


class _SubpelConv2x(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        *,
        padding: int = 0,
        force_bias: bool = False,
    ) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels * 4,
                kernel_size=kernel_size,
                padding=padding,
                bias=kernel_size > 1 or force_bias,
            ),
            nn.PixelShuffle(2),
        )

    def forward(self, value: Tensor) -> Tensor:
        return self.conv(value)


class _ResidualBlockUpsample(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        dcb2: bool = False,
        shortcut: bool = True,
        force_bias: bool = False,
    ) -> None:
        super().__init__()
        self.up = _SubpelConv2x(in_channels, out_channels, 1, force_bias=force_bias)
        self.conv = _DepthConvBlock(
            out_channels, out_channels, dcb2=dcb2, shortcut=shortcut
        )

    def forward(self, value: Tensor) -> Tensor:
        return self.conv(self.up(value))


class _ResidualBlockWithStride2(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        dcb2: bool = False,
        shortcut: bool = True,
    ) -> None:
        super().__init__()
        self.down = nn.Conv2d(in_channels * 4, out_channels, 1)
        self.conv = _DepthConvBlock(
            out_channels, out_channels, dcb2=dcb2, shortcut=shortcut
        )

    def forward(self, value: Tensor) -> Tensor:
        return self.conv(self.down(F.pixel_unshuffle(value, 2)))


class _IntraDecoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.dec_1 = nn.Sequential(
            _ResidualBlockUpsample(_Y_CHANNELS, _ENC_DEC_CHANNELS),
            *(_DepthConvBlock(_ENC_DEC_CHANNELS, _ENC_DEC_CHANNELS) for _ in range(12)),
        )
        self.dec_2 = _DepthConvBlock(_ENC_DEC_CHANNELS, 3 * 8 * 8)

    def forward(self, value: Tensor, quant_step: Tensor) -> Tensor:
        output = self.dec_1(value) * quant_step
        return F.pixel_shuffle(self.dec_2(output), 8)


class _IntraEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.enc_1 = _DepthConvBlock(3 * 8 * 8, _ENC_DEC_CHANNELS)
        self.enc_2 = nn.Sequential(
            *(_DepthConvBlock(_ENC_DEC_CHANNELS, _ENC_DEC_CHANNELS) for _ in range(6)),
            nn.Conv2d(_ENC_DEC_CHANNELS, _Y_CHANNELS, 3, stride=2, padding=1),
        )

    def forward(self, value: Tensor, quant_step: Tensor) -> Tensor:
        output = self.enc_1(F.pixel_unshuffle(value, 8)) * quant_step
        return self.enc_2(output)


class _IntraHyperDecoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            _ResidualBlockUpsample(_Z_CHANNELS, _Z_CHANNELS),
            _ResidualBlockUpsample(_Z_CHANNELS, _Z_CHANNELS),
            _DepthConvBlock(_Z_CHANNELS, _Y_CHANNELS),
        )

    def forward(self, value: Tensor) -> Tensor:
        return self.conv(value)


class _IntraHyperEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            _DepthConvBlock(_Y_CHANNELS, _Z_CHANNELS),
            _ResidualBlockWithStride2(_Z_CHANNELS, _Z_CHANNELS),
            _ResidualBlockWithStride2(_Z_CHANNELS, _Z_CHANNELS),
        )

    def forward(self, value: Tensor) -> Tensor:
        return self.conv(value)


class _IntraSpatialPrior(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            *(_DepthConvBlock(_Y_CHANNELS * 2, _Y_CHANNELS * 2) for _ in range(3)),
            nn.Conv2d(_Y_CHANNELS * 2, _Y_CHANNELS * 2, 1),
        )

    def forward(self, value: Tensor) -> Tensor:
        return self.conv(value)


class _IntraYPriorFusion(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            _DepthConvBlock(_Y_CHANNELS, _Y_CHANNELS * 2),
            *(_DepthConvBlock(_Y_CHANNELS * 2, _Y_CHANNELS * 2) for _ in range(2)),
            nn.Conv2d(_Y_CHANNELS * 2, _Y_CHANNELS * 2, 1),
        )

    def forward(self, value: Tensor) -> Tensor:
        return self.conv(value)


class _BitEstimator(nn.Module):
    """The release's QP-conditioned learned cumulative distribution."""

    def __init__(self, qp_num: int, channels: int) -> None:
        super().__init__()
        self.h = nn.Parameter(torch.empty(qp_num, channels, 4))
        self.b = nn.Parameter(torch.empty(qp_num, channels, 4))
        self.a = nn.Parameter(torch.empty(qp_num, channels, 3))
        nn.init.normal_(self.h, 0.0, 0.01)
        nn.init.normal_(self.b, 0.0, 0.01)
        nn.init.normal_(self.a, 0.0, 0.01)

    @staticmethod
    def cumulative(value: Tensor, h: Tensor, b: Tensor, a: Tensor) -> Tensor:
        for index in range(4):
            value = value * F.softplus(h[..., index]) + b[..., index]
            if index != 3:
                value = value + torch.tanh(value) * torch.tanh(a[..., index])
        return torch.sigmoid(value)

    def likelihood(self, value: Tensor, qp_index: int) -> Tensor:
        h = self.h[qp_index].to(dtype=value.dtype).view(1, -1, 1, 1, 4)
        b = self.b[qp_index].to(dtype=value.dtype).view(1, -1, 1, 1, 4)
        a = self.a[qp_index].to(dtype=value.dtype).view(1, -1, 1, 1, 3)
        lower = self.cumulative(value - 0.5, h, b, a)
        upper = self.cumulative(value + 0.5, h, b, a)
        return (upper - lower).clamp_min(1e-9)


@register_model("dcvc-uf-intra")
class DCVCUFIntra(CompressionModel):
    """Released DCVC-UF image transform with native standard rANS coding."""

    def __init__(self, qp_num: int = _QP_NUM) -> None:
        super().__init__()
        if int(qp_num) != _QP_NUM:
            raise ValueError(f"DCVC-UF-Intra requires qp_num={_QP_NUM}.")
        self.qp_num = _QP_NUM
        self._qp_index = 0
        self._cdf_cache: dict[str, tuple[list[list[int]], list[int], list[int]]] = {}

        self.bit_estimator_z = _BitEstimator(_QP_NUM, _Z_CHANNELS)
        self.enc = _IntraEncoder()
        self.hyper_enc = _IntraHyperEncoder()
        self.hyper_dec = _IntraHyperDecoder()
        self.y_prior_fusion = _IntraYPriorFusion()
        self.y_spatial_prior_reduction = nn.Conv2d(_Y_CHANNELS * 2, _Y_CHANNELS, 1)
        self.y_spatial_prior_adaptor_1 = _DepthConvBlock(
            _Y_CHANNELS * 2, _Y_CHANNELS * 2, force_adaptor=True
        )
        self.y_spatial_prior_adaptor_2 = _DepthConvBlock(
            _Y_CHANNELS * 2, _Y_CHANNELS * 2, force_adaptor=True
        )
        self.y_spatial_prior_adaptor_3 = _DepthConvBlock(
            _Y_CHANNELS * 2, _Y_CHANNELS * 2, force_adaptor=True
        )
        self.y_spatial_prior = _IntraSpatialPrior()
        self.dec = _IntraDecoder()

        self.q_scale_enc = nn.Parameter(torch.ones(_QP_NUM, _ENC_DEC_CHANNELS))
        self.q_scale_dec = nn.Parameter(torch.ones(_QP_NUM, _ENC_DEC_CHANNELS))
        self.q_scale_y_enc = nn.Parameter(torch.ones(_QP_NUM, _Y_CHANNELS))
        self.q_scale_y_dec = nn.Parameter(torch.ones(_QP_NUM, _Y_CHANNELS))
        self.register_buffer(
            "_scale_table",
            torch.exp(
                torch.linspace(
                    math.log(_SCALE_MIN), math.log(_SCALE_MAX), _SCALE_LEVELS
                )
            ),
            persistent=False,
        )

    def configure_runtime(self, runtime: Mapping[str, Any]) -> None:
        if set(runtime) != {"q_index"}:
            raise ValueError(
                "DCVC-UF-Intra runtime configuration must contain only 'q_index'."
            )
        q_index = runtime["q_index"]
        if isinstance(q_index, bool) or not isinstance(q_index, int):
            raise TypeError("DCVC-UF-Intra q_index must be an integer.")
        if not 0 <= q_index < _QP_NUM:
            raise ValueError(f"DCVC-UF-Intra q_index must be in [0, {_QP_NUM - 1}].")
        self._qp_index = int(q_index)

    @property
    def q_index(self) -> int:
        return self._qp_index

    def _current_q(self) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        index = self.q_index
        return tuple(
            tensor[index : index + 1, :, None, None]
            for tensor in (
                self.q_scale_enc,
                self.q_scale_dec,
                self.q_scale_y_enc,
                self.q_scale_y_dec,
            )
        )  # type: ignore[return-value]

    @staticmethod
    def _pmf_to_cdf(
        pmf: Tensor,
        tail_mass: Tensor,
        pmf_length: Tensor,
        max_length: int,
    ) -> Tensor:
        pmf = pmf.detach().float().cpu()
        tail_mass = tail_mass.detach().float().cpu()
        lengths = pmf_length.detach().reshape(-1).int().cpu().tolist()
        result = torch.zeros((len(lengths), max_length + 2), dtype=torch.int32)
        for row, length in enumerate(lengths):
            probability = torch.cat((pmf[row, :length], tail_mass[row]))
            cdf = pmf_to_quantized_cdf(probability)
            result[row, : cdf.numel()] = cdf
        return result

    @staticmethod
    def _bit_estimator_cumulative(
        value: Tensor, h: Tensor, b: Tensor, a: Tensor
    ) -> Tensor:
        for index in range(4):
            value = (
                value * F.softplus(h[:, index : index + 1]) + b[:, index : index + 1]
            )
            if index != 3:
                value = value + torch.tanh(value) * torch.tanh(a[:, index : index + 1])
        return torch.sigmoid(value)

    def _build_z_cdf(self) -> tuple[Tensor, Tensor, Tensor]:
        h = self.bit_estimator_z.h.detach().float().cpu().reshape(-1, 4)
        b = self.bit_estimator_z.b.detach().float().cpu().reshape(-1, 4)
        a = self.bit_estimator_z.a.detach().float().cpu().reshape(-1, 3)
        rows = h.shape[0]
        symbol_range = torch.full((rows,), _MAX_CODING_VALUE, dtype=torch.int64)
        for value in range(_MAX_CODING_VALUE, 1, -1):
            lower = self._bit_estimator_cumulative(
                torch.full((rows, 1), -float(value)), h, b, a
            )
            upper = self._bit_estimator_cumulative(
                torch.full((rows, 1), float(value)), h, b, a
            )
            symbol_range = torch.where(
                (lower[:, 0] < 0.001) & (upper[:, 0] > 0.999),
                torch.full_like(symbol_range, value),
                symbol_range,
            )

        max_length = _MAX_CODING_VALUE * 2 + 1
        samples = (
            torch.arange(max_length, dtype=torch.float32)[None] - symbol_range[:, None]
        )
        lower = self._bit_estimator_cumulative(samples - 0.5, h, b, a)
        upper = self._bit_estimator_cumulative(samples + 0.5, h, b, a)
        pmf = upper - lower
        upper_edge = self._bit_estimator_cumulative(
            symbol_range[:, None].float(), h, b, a
        )
        tail_mass = lower[:, :1] + (1.0 - upper_edge)
        pmf_length = symbol_range * 2 + 1
        return (
            self._pmf_to_cdf(pmf, tail_mass, pmf_length, max_length),
            (pmf_length + 2).int(),
            (-symbol_range).int(),
        )

    def _build_gaussian_cdf(self) -> tuple[Tensor, Tensor, Tensor]:
        scale_table = self._scale_table.detach().float().cpu()
        zeros = torch.zeros_like(scale_table)
        symbol_range = torch.full_like(
            scale_table, _MAX_CODING_VALUE, dtype=torch.int64
        )
        normal = torch.distributions.normal.Normal(zeros, scale_table)
        for value in range(_MAX_CODING_VALUE, 1, -1):
            probability = normal.cdf(zeros + value)
            symbol_range = torch.where(
                probability > 0.999,
                torch.full_like(symbol_range, value),
                symbol_range,
            )
        max_length = _MAX_CODING_VALUE * 2 + 1
        samples = (
            torch.arange(max_length, dtype=torch.float32)[None] - symbol_range[:, None]
        )
        normal = torch.distributions.normal.Normal(
            torch.zeros_like(samples), scale_table[:, None].expand_as(samples)
        )
        pmf = normal.cdf(samples + 0.5) - normal.cdf(samples - 0.5)
        one_dimensional_normal = torch.distributions.normal.Normal(
            torch.zeros_like(scale_table), scale_table
        )
        tail_mass = 2.0 * one_dimensional_normal.cdf(
            -symbol_range.float() - 0.5
        ).unsqueeze(1)
        pmf_length = symbol_range * 2 + 1
        return (
            self._pmf_to_cdf(pmf, tail_mass, pmf_length, max_length),
            (pmf_length + 2).int(),
            (-symbol_range).int(),
        )

    def _set_cdf_buffer(self, name: str, value: Tensor) -> None:
        if name in self._buffers:
            self._buffers[name] = value
        else:
            self.register_buffer(name, value)

    def _materialize_cdf_buffers(self, state_dict: Mapping[str, Tensor]) -> None:
        for name in _CDF_BUFFER_NAMES:
            value = state_dict.get(name)
            if value is None:
                continue
            if name not in self._buffers:
                self.register_buffer(name, torch.empty_like(value))
            elif self._buffers[name].shape != value.shape:
                self._buffers[name] = torch.empty_like(value)

    def update(self, force: bool = False, **_: Any) -> bool:
        """Regenerate the release's QP-conditioned finite CDF tables."""

        if not force and all(name in self._buffers for name in _CDF_BUFFER_NAMES):
            return False
        z_cdf, z_length, z_offset = self._build_z_cdf()
        gaussian_cdf, gaussian_length, gaussian_offset = self._build_gaussian_cdf()
        self._set_cdf_buffer("_z_quantized_cdf", z_cdf)
        self._set_cdf_buffer("_z_cdf_length", z_length)
        self._set_cdf_buffer("_z_offset", z_offset)
        self._set_cdf_buffer("_gaussian_quantized_cdf", gaussian_cdf)
        self._set_cdf_buffer("_gaussian_cdf_length", gaussian_length)
        self._set_cdf_buffer("_gaussian_offset", gaussian_offset)
        self._cdf_cache.clear()
        return True

    def load_state_dict(
        self, state_dict: Mapping[str, Tensor], strict: bool = True
    ) -> torch.nn.modules.module._IncompatibleKeys:
        keys = list(state_dict)
        prefixed = [key for key in keys if key.startswith("module.")]
        if prefixed and len(prefixed) != len(keys):
            raise RuntimeError(
                "DCVC-UF checkpoint mixes DataParallel-prefixed and plain keys."
            )
        normalized = OrderedDict(
            (key.removeprefix("module.") if prefixed else key, value)
            for key, value in state_dict.items()
        )
        self._materialize_cdf_buffers(normalized)
        self._cdf_cache.clear()
        return super().load_state_dict(normalized, strict=strict)

    def _cdf_info(self, prefix: str) -> tuple[list[list[int]], list[int], list[int]]:
        cached = self._cdf_cache.get(prefix)
        if cached is not None:
            return cached
        names = (
            f"_{prefix}_quantized_cdf",
            f"_{prefix}_cdf_length",
            f"_{prefix}_offset",
        )
        if not all(name in self._buffers for name in names):
            raise RuntimeError(
                "DCVC-UF CDF tables are missing; run model.update(force=True) first."
            )
        cdf, lengths, offsets = (self._buffers[name].detach().cpu() for name in names)
        result = (
            cdf.tolist(),
            lengths.reshape(-1).int().tolist(),
            offsets.reshape(-1).int().tolist(),
        )
        self._cdf_cache[prefix] = result
        return result

    @staticmethod
    def _validate_input(value: Tensor) -> None:
        if value.ndim != 4 or value.shape[0] != 1 or value.shape[1] != 3:
            raise ValueError("DCVC-UF standard coding expects one N=1 RGB image.")
        height, width = value.shape[-2:]
        if height <= 0 or width <= 0 or height % 16 or width % 16:
            raise ValueError(
                "DCVC-UF standard coding requires positive image dimensions divisible by 16."
            )

    @staticmethod
    def _pad_y_for_hyper(value: Tensor) -> Tensor:
        height, width = value.shape[-2:]
        pad_bottom = (-height) % 4
        pad_right = (-width) % 4
        # The released CUDA proxy calls ``replicate_pad_cuda`` before its
        # stride-2 hyper encoder; matching it matters when a 16-aligned image
        # has a y-grid that is not itself divisible by four.
        return F.pad(value, (0, pad_right, 0, pad_bottom), mode="replicate")

    @staticmethod
    def _masks(height: int, width: int, *, device: torch.device) -> tuple[Tensor, ...]:
        rows = torch.arange(height, device=device)[:, None]
        columns = torch.arange(width, device=device)[None, :]
        positions = (
            (rows.remainder(2) == 0) & (columns.remainder(2) == 0),
            (rows.remainder(2) == 0) & (columns.remainder(2) == 1),
            (rows.remainder(2) == 1) & (columns.remainder(2) == 0),
            (rows.remainder(2) == 1) & (columns.remainder(2) == 1),
        )
        base = torch.ones(
            (1, _Y_CHANNELS // 4, height, width), dtype=torch.bool, device=device
        )

        def grouped(order: tuple[int, int, int, int]) -> Tensor:
            return torch.cat(tuple(base & positions[index] for index in order), dim=1)

        return (
            grouped((0, 1, 2, 3)),
            grouped((3, 2, 1, 0)),
            grouped((2, 3, 0, 1)),
            grouped((1, 0, 3, 2)),
        )

    def _analysis(
        self, value: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        self._validate_input(value)
        q_enc, q_dec, y_q_enc, y_q_dec = self._current_q()
        source = _rgb_to_ycbcr(value) - 0.5
        y = self.enc(source, q_enc)
        z = self.hyper_enc(self._pad_y_for_hyper(y))
        z_hat = torch.round(z)
        parameters = self.y_prior_fusion(self.hyper_dec(z_hat))
        parameters = parameters[..., : y.shape[-2], : y.shape[-1]]
        return source, y, z_hat, parameters, q_dec, y_q_enc, y_q_dec

    def _spatial_parameters(
        self,
        stage: int,
        initial: Tensor,
        common: Tensor,
        y_hat_so_far: Tensor,
    ) -> tuple[Tensor, Tensor]:
        if stage == 0:
            return initial.chunk(2, dim=1)
        adaptor = (
            self.y_spatial_prior_adaptor_1,
            self.y_spatial_prior_adaptor_2,
            self.y_spatial_prior_adaptor_3,
        )[stage - 1]
        return self.y_spatial_prior(
            adaptor(torch.cat((y_hat_so_far, common), dim=1))
        ).chunk(2, dim=1)

    def _quantize_y(
        self, y: Tensor, parameters: Tensor, y_q_enc: Tensor, y_q_dec: Tensor
    ) -> tuple[Tensor, list[tuple[Tensor, Tensor]]]:
        height, width = y.shape[-2:]
        masks = self._masks(height, width, device=y.device)
        initial = parameters
        common = self.y_spatial_prior_reduction(parameters)
        y_scaled = y * y_q_enc
        y_hat_so_far = torch.zeros_like(y_scaled)
        coded: list[tuple[Tensor, Tensor]] = []
        for stage, mask in enumerate(masks):
            scales, means = self._spatial_parameters(
                stage, initial, common, y_hat_so_far
            )
            symbols = torch.round(y_scaled - means)
            y_hat_so_far = y_hat_so_far + (symbols + means) * mask
            coded.append((symbols.masked_select(mask), scales.masked_select(mask)))
        return y_hat_so_far * y_q_dec, coded

    def _gaussian_indexes(self, scales: Tensor) -> list[int]:
        table = self._scale_table.to(device=scales.device, dtype=scales.dtype)
        indexes = torch.bucketize(scales.clamp_min(_SCALE_MIN), table).clamp_(
            0, _SCALE_LEVELS - 1
        )
        return indexes.int().reshape(-1).detach().cpu().tolist()

    @staticmethod
    def _symbols(value: Tensor) -> list[int]:
        return value.reshape(-1).round().to(torch.int32).detach().cpu().tolist()

    @staticmethod
    def _decode_symbols(
        decoder: RansDecoder,
        indexes: list[int],
        cdf: list[list[int]],
        lengths: list[int],
        offsets: list[int],
        *,
        dtype: torch.dtype,
        device: torch.device,
    ) -> Tensor:
        values = decoder.decode_stream(indexes, cdf, lengths, offsets)
        return torch.tensor(values, dtype=dtype, device=device)

    def _z_indexes(self, z_hat: Tensor) -> list[int]:
        indexes = torch.arange(
            _Z_CHANNELS, device=z_hat.device, dtype=torch.int32
        ).view(1, _Z_CHANNELS, 1, 1)
        indexes = indexes.expand_as(z_hat) + self.q_index * _Z_CHANNELS
        return indexes.reshape(-1).detach().cpu().tolist()

    @staticmethod
    def _normal_bits(symbols: Tensor, scales: Tensor) -> Tensor:
        symbols = symbols.float()
        scales = scales.float().clamp_min(_SCALE_MIN)
        upper = 0.5 * torch.erfc(-((symbols + 0.5) / scales) * _INV_SQRT_2)
        lower = 0.5 * torch.erfc(-((symbols - 0.5) / scales) * _INV_SQRT_2)
        return -torch.log2((upper - lower).clamp_min(1e-9)).sum()

    def _z_bits(self, z_hat: Tensor) -> Tensor:
        return -torch.log2(self.bit_estimator_z.likelihood(z_hat, self.q_index)).sum()

    def _reconstruct(self, y_hat: Tensor, q_dec: Tensor) -> Tensor:
        return _ycbcr_to_rgb(self.dec(y_hat, q_dec) + 0.5)

    def forward(self, value: Tensor) -> dict[str, Tensor]:
        _, y, z_hat, parameters, q_dec, y_q_enc, y_q_dec = self._analysis(value)
        y_hat, coded = self._quantize_y(y, parameters, y_q_enc, y_q_dec)
        estimated_bits = self._z_bits(z_hat)
        for symbols, scales in coded:
            estimated_bits = estimated_bits + self._normal_bits(symbols, scales)
        return {
            "x_hat": self._reconstruct(y_hat, q_dec),
            "estimated_bits": estimated_bits,
        }

    @torch.no_grad()
    def compress(self, value: Tensor) -> dict[str, object]:
        self._validate_input(value)
        _, y, z_hat, parameters, _, y_q_enc, y_q_dec = self._analysis(value)
        _, coded = self._quantize_y(y, parameters, y_q_enc, y_q_dec)
        z_cdf, z_lengths, z_offsets = self._cdf_info("z")
        gaussian_cdf, gaussian_lengths, gaussian_offsets = self._cdf_info("gaussian")
        encoder = BufferedRansEncoder()
        encoder.encode_with_indexes(
            self._symbols(z_hat), self._z_indexes(z_hat), z_cdf, z_lengths, z_offsets
        )
        for symbols, scales in coded:
            encoder.encode_with_indexes(
                self._symbols(symbols),
                self._gaussian_indexes(scales),
                gaussian_cdf,
                gaussian_lengths,
                gaussian_offsets,
            )
        height, width = value.shape[-2:]
        return {
            "strings": [encoder.flush()],
            "shape": {
                "image": [int(height), int(width)],
                "y": [int(y.shape[-2]), int(y.shape[-1])],
                "z": [int(z_hat.shape[-2]), int(z_hat.shape[-1])],
            },
        }

    @staticmethod
    def _payload_shape(
        shape: object,
    ) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int]]:
        if not isinstance(shape, Mapping):
            raise TypeError("DCVC-UF payload shape must be a mapping.")

        def read_pair(name: str) -> tuple[int, int]:
            values = shape.get(name)
            if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
                raise TypeError(
                    f"DCVC-UF payload shape[{name!r}] must be a two-item sequence."
                )
            if len(values) != 2:
                raise ValueError(
                    f"DCVC-UF payload shape[{name!r}] must have length two."
                )
            result = tuple(int(value) for value in values)
            if min(result) <= 0:
                raise ValueError(f"DCVC-UF payload shape[{name!r}] must be positive.")
            return result

        return read_pair("image"), read_pair("y"), read_pair("z")

    @torch.no_grad()
    def decompress(self, strings: object, shape: object) -> dict[str, Tensor]:
        if not isinstance(strings, Sequence) or isinstance(strings, (str, bytes)):
            raise TypeError("DCVC-UF payload strings must be a one-item sequence.")
        if len(strings) != 1 or not isinstance(strings[0], bytes):
            raise TypeError("DCVC-UF payload requires exactly one bytes stream.")
        image_shape, y_shape, z_shape = self._payload_shape(shape)
        if (
            image_shape[0] % 16
            or image_shape[1] % 16
            or y_shape != (image_shape[0] // 16, image_shape[1] // 16)
            or z_shape
            != (
                math.ceil(y_shape[0] / 4),
                math.ceil(y_shape[1] / 4),
            )
        ):
            raise ValueError(
                "DCVC-UF payload shapes violate the fixed transform geometry."
            )

        device = self.q_scale_enc.device
        dtype = self.q_scale_enc.dtype
        z_cdf, z_lengths, z_offsets = self._cdf_info("z")
        gaussian_cdf, gaussian_lengths, gaussian_offsets = self._cdf_info("gaussian")
        decoder = RansDecoder()
        decoder.set_stream(strings[0])
        z_hat = self._decode_symbols(
            decoder,
            self._z_indexes(
                torch.empty((1, _Z_CHANNELS, *z_shape), dtype=dtype, device=device)
            ),
            z_cdf,
            z_lengths,
            z_offsets,
            dtype=dtype,
            device=device,
        ).reshape(1, _Z_CHANNELS, *z_shape)
        parameters = self.y_prior_fusion(self.hyper_dec(z_hat))[
            ..., : y_shape[0], : y_shape[1]
        ]
        common = self.y_spatial_prior_reduction(parameters)
        y_hat_so_far = torch.zeros(
            (1, _Y_CHANNELS, *y_shape), dtype=dtype, device=device
        )
        for stage, mask in enumerate(self._masks(*y_shape, device=device)):
            scales, means = self._spatial_parameters(
                stage, parameters, common, y_hat_so_far
            )
            values = self._decode_symbols(
                decoder,
                self._gaussian_indexes(scales.masked_select(mask)),
                gaussian_cdf,
                gaussian_lengths,
                gaussian_offsets,
                dtype=dtype,
                device=device,
            )
            symbols = torch.zeros_like(y_hat_so_far)
            symbols.masked_scatter_(mask, values)
            y_hat_so_far = y_hat_so_far + (symbols + means) * mask
        _, q_dec, _, y_q_dec = self._current_q()
        # ``q_dec`` is selected alongside the other non-state QP controls.
        return {"x_hat": self._reconstruct(y_hat_so_far * y_q_dec, q_dec)}
