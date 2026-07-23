# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""EVC LL compatibility model with native CompressAI entropy coding.

The ICLR 2023 EVC release stores four quality anchors in one ``EVC_LL``
checkpoint.  Its neural transforms and dual-prior schedule are retained so the
released state dict can strict-load.  The release's C++ range coder is not a
runtime dependency: this implementation regenerates the same finite CDFs and
uses CompressAI's buffered rANS API for the standard ``strings`` interface.

The resulting payload is intentionally a standard-artifact stream rather than
the author's optional ``.bin`` container.  Image shape and the selected anchor
are card syntax/runtime controls, not entropy-payload bytes.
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

__all__ = ["EVC"]


_CDF_BUFFER_NAMES = (
    "_z_quantized_cdf",
    "_z_cdf_length",
    "_z_offset",
    "_gaussian_quantized_cdf",
    "_gaussian_cdf_length",
    "_gaussian_offset",
)


def _conv3x3(in_channels: int, out_channels: int, stride: int = 1) -> nn.Conv2d:
    return nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)


def _conv1x1(in_channels: int, out_channels: int, stride: int = 1) -> nn.Conv2d:
    return nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride)


def _subpel_conv1x1(
    in_channels: int, out_channels: int, factor: int = 1
) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels * factor**2, kernel_size=1),
        nn.PixelShuffle(factor),
    )


class _ResidualBlockWithStride(nn.Module):
    """Released EVC analysis block; unlike CompressAI's GDN variant."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 2) -> None:
        super().__init__()
        self.conv1 = _conv3x3(in_channels, out_channels, stride=stride)
        self.leaky_relu = nn.LeakyReLU()
        self.conv2 = _conv3x3(out_channels, out_channels)
        self.leaky_relu2 = nn.LeakyReLU(negative_slope=0.1)
        self.downsample = (
            _conv1x1(in_channels, out_channels, stride=stride) if stride != 1 else None
        )

    def forward(self, value: Tensor) -> Tensor:
        identity = value
        output = self.leaky_relu(self.conv1(value))
        output = self.leaky_relu2(self.conv2(output))
        if self.downsample is not None:
            identity = self.downsample(value)
        return output + identity


class _ResidualBlockUpsample(nn.Module):
    """Released EVC synthesis block with 1x1 sub-pixel convolutions."""

    def __init__(self, in_channels: int, out_channels: int, upsample: int = 2) -> None:
        super().__init__()
        self.subpel_conv = _subpel_conv1x1(in_channels, out_channels, upsample)
        self.leaky_relu = nn.LeakyReLU()
        self.conv = _conv3x3(out_channels, out_channels)
        self.leaky_relu2 = nn.LeakyReLU(negative_slope=0.1)
        self.upsample = _subpel_conv1x1(in_channels, out_channels, upsample)

    def forward(self, value: Tensor) -> Tensor:
        output = self.leaky_relu(self.subpel_conv(value))
        output = self.leaky_relu2(self.conv(output))
        return output + self.upsample(value)


class _AnalysisDepthConv(nn.Module):
    """Depthwise residual unit preserving the released parameter layout."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        depth_kernel: int = 3,
        stride: int = 1,
    ) -> None:
        super().__init__()
        hidden_channels = in_channels
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, 1, stride=stride), nn.LeakyReLU()
        )
        self.depth_conv = nn.Sequential(
            nn.Conv2d(
                hidden_channels,
                hidden_channels,
                depth_kernel,
                padding=depth_kernel // 2,
                groups=hidden_channels,
            ),
            nn.LeakyReLU(),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(hidden_channels, out_channels, 1), nn.LeakyReLU()
        )
        if stride != 1:
            if stride != 2:
                raise ValueError(
                    "EVC analysis depthwise blocks only support stride 1 or 2."
                )
            self.adaptor: nn.Module | None = nn.Conv2d(
                in_channels, out_channels, 2, stride=2
            )
        elif in_channels != out_channels:
            self.adaptor = nn.Conv2d(in_channels, out_channels, 1)
        else:
            self.adaptor = None

    def forward(self, value: Tensor) -> Tensor:
        identity = value if self.adaptor is None else self.adaptor(value)
        return self.conv2(self.depth_conv(self.conv1(value))) + identity


class _AnalysisConvFFN(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(channels, channels * 4, 1),
            nn.ReLU(),
            nn.Conv2d(channels * 4, channels, 1),
            nn.ReLU(),
        )

    def forward(self, value: Tensor) -> Tensor:
        return value + self.conv(value)


class _AnalysisDepthConvBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        depth_kernel: int = 3,
        stride: int = 1,
    ) -> None:
        super().__init__()
        self.block = nn.Sequential(
            _AnalysisDepthConv(
                in_channels,
                out_channels,
                depth_kernel=depth_kernel,
                stride=stride,
            ),
            _AnalysisConvFFN(out_channels),
        )

    def forward(self, value: Tensor) -> Tensor:
        return self.block(value)


class _HyperDepthConv(nn.Module):
    """EVC hyperprior depthwise residual unit (without post-conv activations)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        depth_kernel: int = 3,
        stride: int = 1,
        slope: float = 0.01,
    ) -> None:
        super().__init__()
        hidden_channels = in_channels
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, 1, stride=stride),
            nn.LeakyReLU(negative_slope=slope),
        )
        self.depth_conv = nn.Conv2d(
            hidden_channels,
            hidden_channels,
            depth_kernel,
            padding=depth_kernel // 2,
            groups=hidden_channels,
        )
        self.conv2 = nn.Conv2d(hidden_channels, out_channels, 1)
        if stride != 1:
            if stride != 2:
                raise ValueError(
                    "EVC hyperprior depthwise blocks only support stride 1 or 2."
                )
            self.adaptor: nn.Module | None = nn.Conv2d(
                in_channels, out_channels, 2, stride=2
            )
        elif in_channels != out_channels:
            self.adaptor = nn.Conv2d(in_channels, out_channels, 1)
        else:
            self.adaptor = None

    def forward(self, value: Tensor) -> Tensor:
        identity = value if self.adaptor is None else self.adaptor(value)
        return self.conv2(self.depth_conv(self.conv1(value))) + identity


class _HyperConvFFN(nn.Module):
    def __init__(self, channels: int, slope: float = 0.1) -> None:
        super().__init__()
        internal_channels = max(min(channels * 4, 1024), channels * 2)
        self.conv = nn.Sequential(
            nn.Conv2d(channels, internal_channels, 1),
            nn.LeakyReLU(negative_slope=slope),
            nn.Conv2d(internal_channels, channels, 1),
            nn.LeakyReLU(negative_slope=slope),
        )

    def forward(self, value: Tensor) -> Tensor:
        return value + self.conv(value)


class _HyperDepthConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            _HyperDepthConv(in_channels, out_channels), _HyperConvFFN(out_channels)
        )

    def forward(self, value: Tensor) -> Tensor:
        return self.block(value)


class _HyperDepthConvBlockUpsample(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            _HyperDepthConv(in_channels, out_channels),
            _HyperConvFFN(out_channels),
            nn.Conv2d(out_channels, out_channels * 4, 1),
            nn.PixelShuffle(2),
        )

    def forward(self, value: Tensor) -> Tensor:
        return self.block(value)


class _Bitparm(nn.Module):
    def __init__(self, channels: int, *, final: bool = False) -> None:
        super().__init__()
        self.final = final
        self.h = nn.Parameter(
            torch.nn.init.normal_(torch.empty(channels).view(1, -1, 1, 1), 0, 0.01)
        )
        self.b = nn.Parameter(
            torch.nn.init.normal_(torch.empty(channels).view(1, -1, 1, 1), 0, 0.01)
        )
        self.a = (
            None
            if final
            else nn.Parameter(
                torch.nn.init.normal_(torch.empty(channels).view(1, -1, 1, 1), 0, 0.01)
            )
        )

    def forward(self, value: Tensor) -> Tensor:
        value = value * F.softplus(self.h) + self.b
        if self.final:
            return value
        assert self.a is not None
        return value + torch.tanh(value) * torch.tanh(self.a)


class _BitEstimator(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.f1 = _Bitparm(channels)
        self.f2 = _Bitparm(channels)
        self.f3 = _Bitparm(channels)
        self.f4 = _Bitparm(channels, final=True)
        self.channel = int(channels)

    def get_cdf(self, value: Tensor) -> Tensor:
        value = self.f1(value)
        value = self.f2(value)
        value = self.f3(value)
        return torch.sigmoid(self.f4(value))

    def forward(self, value: Tensor) -> Tensor:
        return self.get_cdf(value)


def _make_transform(channels: Sequence[int]) -> tuple[nn.Sequential, nn.Sequential]:
    channel_2x, channel_4x, channel_8x, channel_16x = channels
    encoder = nn.Sequential(
        _ResidualBlockWithStride(3, channel_2x, stride=2),
        _AnalysisDepthConvBlock(channel_2x, channel_2x),
        _ResidualBlockWithStride(channel_2x, channel_4x, stride=2),
        _AnalysisDepthConvBlock(channel_4x, channel_4x),
        _ResidualBlockWithStride(channel_4x, channel_8x, stride=2),
        _AnalysisDepthConvBlock(channel_8x, channel_8x),
        _conv3x3(channel_8x, channel_16x, stride=2),
    )
    decoder = nn.Sequential(
        _AnalysisDepthConvBlock(channel_16x, channel_16x),
        _ResidualBlockUpsample(channel_16x, channel_8x, upsample=2),
        _AnalysisDepthConvBlock(channel_8x, channel_8x),
        _ResidualBlockUpsample(channel_8x, channel_4x, upsample=2),
        _AnalysisDepthConvBlock(channel_4x, channel_4x),
        _ResidualBlockUpsample(channel_4x, channel_2x, upsample=2),
        _AnalysisDepthConvBlock(channel_2x, channel_2x),
        _subpel_conv1x1(channel_2x, 3, 2),
    )
    return encoder, decoder


def _make_hyperprior(
    channels: int,
) -> tuple[nn.Sequential, nn.Sequential, nn.Sequential]:
    hyper_encoder = nn.Sequential(
        _HyperDepthConvBlock(channels, channels),
        nn.Conv2d(channels, channels, 3, stride=2, padding=1),
        nn.LeakyReLU(),
        nn.Conv2d(channels, channels, 3, stride=2, padding=1),
    )
    hyper_decoder = nn.Sequential(
        _HyperDepthConvBlockUpsample(channels, channels),
        _HyperDepthConvBlockUpsample(channels, channels),
        _HyperDepthConvBlock(channels, channels),
    )
    prior_fusion = nn.Sequential(
        _HyperDepthConvBlock(channels, channels * 2),
        _HyperDepthConvBlock(channels * 2, channels * 3),
    )
    return hyper_encoder, hyper_decoder, prior_fusion


def _make_spatial_prior(channels: int) -> nn.Sequential:
    return nn.Sequential(
        _HyperDepthConvBlock(channels * 4, channels * 3),
        _HyperDepthConvBlock(channels * 3, channels * 2),
        _HyperDepthConvBlock(channels * 2, channels * 2),
    )


@register_model("evc-ll")
class EVC(CompressionModel):
    """Four-anchor EVC LL MSE model with a standard one-stream payload."""

    def __init__(self, N: int = 192, anchor_num: int = 4) -> None:
        super().__init__()
        self.bit_estimator_z = _BitEstimator(N)
        self.enc, self.dec = _make_transform((N, N, N, N))
        self.hyper_enc, self.hyper_dec, self.y_prior_fusion = _make_hyperprior(N)
        self.y_spatial_prior = _make_spatial_prior(N)
        self.q_basic = nn.Parameter(torch.ones((1, N, 1, 1)))
        self.q_scale = nn.Parameter(torch.ones((anchor_num, 1, 1, 1)))
        self.N = int(N)
        self.anchor_num = int(anchor_num)
        self._runtime = {"index": 0}

    def configure_runtime(self, runtime: dict[str, Any]) -> None:
        """Select one checkpoint-held EVC anchor without changing model state."""

        unknown = set(runtime).difference({"index"})
        if unknown:
            raise ValueError(f"Unsupported EVC runtime keys: {sorted(unknown)}")
        index = runtime.get("index", 0)
        if isinstance(index, bool) or not isinstance(index, int):
            raise TypeError("EVC runtime.index must be an integer.")
        if index not in range(self.anchor_num):
            raise ValueError(
                f"EVC runtime.index must be in [0, {self.anchor_num - 1}], got {index}."
            )
        self._runtime = {"index": index}

    @property
    def rate_index(self) -> int:
        return int(self._runtime["index"])

    def _current_q(self) -> Tensor:
        return self.q_basic.clamp_min(0.5) * self.q_scale[self.rate_index]

    @staticmethod
    def _mask(
        height: int, width: int, *, dtype: torch.dtype, device: torch.device
    ) -> tuple[Tensor, Tensor]:
        if height % 2 or width % 2:
            raise ValueError(
                "EVC dual-prior coding requires even latent spatial dimensions; "
                f"got {(height, width)}."
            )
        micro_mask = torch.tensor(((1, 0), (0, 1)), dtype=dtype, device=device)
        first = micro_mask.repeat(height // 2, width // 2).unsqueeze(0).unsqueeze(0)
        return first, torch.ones_like(first) - first

    @staticmethod
    def _process_mask(
        value: Tensor, scales: Tensor, means: Tensor, mask: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        scales_hat = scales * mask
        means_hat = means * mask
        residual = (value - means_hat) * mask
        quantized = torch.round(residual)
        return residual, quantized, quantized + means_hat, scales_hat

    def _dual_prior(
        self,
        y: Tensor,
        means: Tensor,
        scales: Tensor,
        quant_step: Tensor,
        *,
        for_coding: bool,
    ) -> tuple[Tensor, ...]:
        _, _, height, width = y.shape
        first_mask, second_mask = self._mask(
            height, width, dtype=y.dtype, device=y.device
        )
        quant_step = quant_step.clamp_min(0.5)
        normalized = y / quant_step
        y_0, y_1 = normalized.chunk(2, 1)
        scales_0, scales_1 = scales.chunk(2, 1)
        means_0, means_1 = means.chunk(2, 1)

        y_res_0_0, y_q_0_0, y_hat_0_0, scales_hat_0_0 = self._process_mask(
            y_0, scales_0, means_0, first_mask
        )
        y_res_1_1, y_q_1_1, y_hat_1_1, scales_hat_1_1 = self._process_mask(
            y_1, scales_1, means_1, second_mask
        )

        spatial_input = torch.cat(
            (y_hat_0_0, y_hat_1_1, means, scales, quant_step), dim=1
        )
        scales_0, means_0, scales_1, means_1 = self.y_spatial_prior(
            spatial_input
        ).chunk(4, 1)

        y_res_0_1, y_q_0_1, y_hat_0_1, scales_hat_0_1 = self._process_mask(
            y_0, scales_0, means_0, second_mask
        )
        y_res_1_0, y_q_1_0, y_hat_1_0, scales_hat_1_0 = self._process_mask(
            y_1, scales_1, means_1, first_mask
        )

        y_hat_0 = y_hat_0_0 + y_hat_0_1
        y_hat_1 = y_hat_1_1 + y_hat_1_0
        y_hat = torch.cat((y_hat_0, y_hat_1), dim=1) * quant_step
        if for_coding:
            return (
                y_q_0_0 + y_q_1_1,
                y_q_0_1 + y_q_1_0,
                scales_hat_0_0 + scales_hat_1_1,
                scales_hat_0_1 + scales_hat_1_0,
                y_hat,
            )

        residual = torch.cat((y_res_0_0 + y_res_0_1, y_res_1_1 + y_res_1_0), dim=1)
        quantized = torch.cat((y_q_0_0 + y_q_0_1, y_q_1_1 + y_q_1_0), dim=1)
        scales_hat = torch.cat(
            (scales_hat_0_0 + scales_hat_0_1, scales_hat_1_1 + scales_hat_1_0), dim=1
        )
        return residual, quantized, y_hat, scales_hat

    @staticmethod
    def _probabilities_to_bits(probabilities: Tensor) -> Tensor:
        bits = -torch.log(probabilities + 1e-5) / math.log(2.0)
        return bits.clamp_min(0)

    def _estimate_bits(
        self, y_quantized: Tensor, scales: Tensor, z_hat: Tensor
    ) -> tuple[Tensor, Tensor]:
        normal = torch.distributions.normal.Normal(
            torch.zeros_like(scales), scales.clamp(0.11, 1e10)
        )
        y_probabilities = normal.cdf(y_quantized + 0.5) - normal.cdf(y_quantized - 0.5)
        z_probabilities = self.bit_estimator_z(z_hat + 0.5) - self.bit_estimator_z(
            z_hat - 0.5
        )
        return self._probabilities_to_bits(
            y_probabilities
        ), self._probabilities_to_bits(z_probabilities)

    def forward(self, x: Tensor) -> dict[str, Tensor]:
        current_q = self._current_q()
        y = self.enc(x) / current_q
        z = self.hyper_enc(y)
        z_hat = torch.round(z)
        parameters = self.y_prior_fusion(self.hyper_dec(z_hat))
        quant_step, scales, means = parameters.chunk(3, 1)
        _, y_quantized, y_hat, scales_hat = self._dual_prior(
            y, means, scales, quant_step, for_coding=False
        )
        bits_y, bits_z = self._estimate_bits(y_quantized, scales_hat, z_hat)
        pixel_count = x.shape[-2] * x.shape[-1]
        bpp_y = bits_y.sum(dim=(1, 2, 3)) / pixel_count
        bpp_z = bits_z.sum(dim=(1, 2, 3)) / pixel_count
        return {
            "x_hat": self.dec(y_hat * current_q),
            "estimated_bits": (bpp_y + bpp_z).sum() * pixel_count,
        }

    @staticmethod
    def _pmf_to_cdf(
        pmf: Tensor, tail_mass: Tensor, pmf_length: Tensor, max_length: int
    ) -> Tensor:
        cdf = torch.zeros((len(pmf_length), max_length + 2), dtype=torch.int32)
        for index, probabilities in enumerate(pmf):
            valid_length = int(pmf_length[index].item())
            quantized = pmf_to_quantized_cdf(
                torch.cat((probabilities[:valid_length], tail_mass[index]), dim=0)
                .detach()
                .cpu(),
                16,
            )
            cdf[index, : quantized.numel()] = quantized
        return cdf

    def _build_z_cdf(self) -> tuple[Tensor, Tensor, Tensor]:
        device = self.q_basic.device
        dtype = self.q_basic.dtype
        medians = torch.zeros(self.N, device=device, dtype=dtype)
        minima = medians + 50
        maxima = medians + 50
        for value in range(50, 1, -1):
            samples = (torch.zeros_like(medians) - value)[None, :, None, None]
            minima = torch.where(
                self.bit_estimator_z(samples).squeeze() < 0.0001,
                torch.zeros_like(medians) + value,
                minima,
            )
            samples = (torch.zeros_like(medians) + value)[None, :, None, None]
            maxima = torch.where(
                self.bit_estimator_z(samples).squeeze() > 0.9999,
                torch.zeros_like(medians) + value,
                maxima,
            )
        minima = minima.int()
        maxima = maxima.int()
        offset = -minima
        pmf_start = medians - minima
        pmf_length = maxima + minima + 1
        max_length = int(pmf_length.max().item())
        samples = torch.arange(max_length, device=device, dtype=dtype)
        samples = samples[None, :] + pmf_start[:, None, None]
        lower = self.bit_estimator_z(samples - 0.5).squeeze(0)
        upper = self.bit_estimator_z(samples + 0.5).squeeze(0)
        pmf = (upper - lower)[:, 0, :]
        tail_mass = lower[:, 0, :1] + (1.0 - upper[:, 0, -1:])
        return (
            self._pmf_to_cdf(pmf, tail_mass, pmf_length, max_length),
            pmf_length.cpu().int() + 2,
            offset.cpu().int(),
        )

    def _build_gaussian_cdf(self) -> tuple[Tensor, Tensor, Tensor]:
        device = self.q_basic.device
        dtype = self.q_basic.dtype
        scale_table = torch.exp(
            torch.linspace(
                math.log(0.11), math.log(64.0), 256, device=device, dtype=dtype
            )
        )
        pmf_center = torch.zeros_like(scale_table) + 50
        normal = torch.distributions.normal.Normal(
            torch.zeros_like(scale_table), scale_table
        )
        for value in range(50, 1, -1):
            probabilities = normal.cdf(torch.zeros_like(pmf_center) + value)
            pmf_center = torch.where(
                probabilities > 0.9999,
                torch.zeros_like(pmf_center) + value,
                pmf_center,
            )
        pmf_center = pmf_center.int()
        pmf_length = 2 * pmf_center + 1
        max_length = int(pmf_length.max().item())
        samples = torch.arange(max_length, device=device) - pmf_center[:, None]
        samples = samples.float()
        scales = torch.zeros_like(samples) + scale_table[:, None]
        normal = torch.distributions.normal.Normal(torch.zeros_like(scales), scales)
        upper = normal.cdf(samples + 0.5)
        lower = normal.cdf(samples - 0.5)
        pmf = upper - lower
        tail_mass = 2 * lower[:, :1]
        return (
            self._pmf_to_cdf(pmf, tail_mass, pmf_length, max_length),
            pmf_length.cpu().int() + 2,
            -pmf_center.cpu().int(),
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
        """Regenerate EVC's fixed z and Gaussian CDF tables for native rANS."""

        if not force and all(name in self._buffers for name in _CDF_BUFFER_NAMES):
            return False
        with torch.no_grad():
            z_cdf, z_length, z_offset = self._build_z_cdf()
            gaussian_cdf, gaussian_length, gaussian_offset = self._build_gaussian_cdf()
        self._set_cdf_buffer("_z_quantized_cdf", z_cdf)
        self._set_cdf_buffer("_z_cdf_length", z_length)
        self._set_cdf_buffer("_z_offset", z_offset)
        self._set_cdf_buffer("_gaussian_quantized_cdf", gaussian_cdf)
        self._set_cdf_buffer("_gaussian_cdf_length", gaussian_length)
        self._set_cdf_buffer("_gaussian_offset", gaussian_offset)
        return True

    def load_state_dict(self, state_dict: Mapping[str, Tensor], strict: bool = True):
        """Accept the official DataParallel prefix while keeping strict semantics."""

        keys = list(state_dict)
        prefixed = [key for key in keys if key.startswith("module.")]
        if prefixed and len(prefixed) != len(keys):
            raise RuntimeError(
                "EVC checkpoint mixes DataParallel-prefixed and plain keys."
            )
        normalized = OrderedDict(
            (
                key.removeprefix("module.") if prefixed else key,
                value,
            )
            for key, value in state_dict.items()
        )
        self._materialize_cdf_buffers(normalized)
        return super().load_state_dict(normalized, strict=strict)

    def _cdf_info(self, prefix: str) -> tuple[list[list[int]], list[int], list[int]]:
        names = (
            f"_{prefix}_quantized_cdf",
            f"_{prefix}_cdf_length",
            f"_{prefix}_offset",
        )
        if not all(name in self._buffers for name in names):
            raise RuntimeError(
                "EVC CDF tables are missing; run model.update(force=True) first."
            )
        cdf, lengths, offsets = (self._buffers[name].detach().cpu() for name in names)
        return (
            cdf.tolist(),
            lengths.reshape(-1).int().tolist(),
            offsets.reshape(-1).int().tolist(),
        )

    @staticmethod
    def _symbols(value: Tensor) -> list[int]:
        return value.reshape(-1).round().to(torch.int32).detach().cpu().tolist()

    @staticmethod
    def _gaussian_indexes(scales: Tensor) -> list[int]:
        scale_min = math.log(0.11)
        scale_step = (math.log(64.0) - scale_min) / 255
        indexes = ((torch.log(scales.clamp_min(1e-5)) - scale_min) / scale_step).clamp_(
            0, 255
        )
        return indexes.int().reshape(-1).detach().cpu().tolist()

    @staticmethod
    def _decode_symbols(
        decoder: RansDecoder,
        indexes: list[int],
        cdf: list[list[int]],
        lengths: list[int],
        offsets: list[int],
        *,
        shape: Sequence[int],
        dtype: torch.dtype,
        device: torch.device,
    ) -> Tensor:
        values = decoder.decode_stream(indexes, cdf, lengths, offsets)
        return torch.tensor(values, dtype=dtype, device=device).reshape(tuple(shape))

    def compress(self, x: Tensor) -> dict[str, object]:
        if x.shape[0] != 1:
            raise ValueError("EVC standard coding currently supports batch size 1.")
        height, width = x.shape[-2:]
        if height % 64 or width % 64:
            raise ValueError(
                "EVC standard coding requires input dimensions divisible by 64."
            )
        current_q = self._current_q()
        y = self.enc(x) / current_q
        z_hat = torch.round(self.hyper_enc(y))
        parameters = self.y_prior_fusion(self.hyper_dec(z_hat))
        quant_step, scales, means = parameters.chunk(3, 1)
        symbols_0, symbols_1, scales_0, scales_1, y_hat = self._dual_prior(
            y, means, scales, quant_step, for_coding=True
        )
        z_cdf, z_lengths, z_offsets = self._cdf_info("z")
        gaussian_cdf, gaussian_lengths, gaussian_offsets = self._cdf_info("gaussian")
        encoder = BufferedRansEncoder()
        z_indexes = torch.arange(self.N, device=z_hat.device, dtype=torch.int32).view(
            1, -1, 1, 1
        )
        z_indexes = (
            z_indexes.repeat(1, 1, z_hat.shape[-2], z_hat.shape[-1])
            .reshape(-1)
            .cpu()
            .tolist()
        )
        encoder.encode_with_indexes(
            self._symbols(z_hat), z_indexes, z_cdf, z_lengths, z_offsets
        )
        encoder.encode_with_indexes(
            self._symbols(symbols_0),
            self._gaussian_indexes(scales_0),
            gaussian_cdf,
            gaussian_lengths,
            gaussian_offsets,
        )
        encoder.encode_with_indexes(
            self._symbols(symbols_1),
            self._gaussian_indexes(scales_1),
            gaussian_cdf,
            gaussian_lengths,
            gaussian_offsets,
        )
        return {"strings": [encoder.flush()], "shape": [int(height), int(width)]}

    def _decode_dual_prior(
        self,
        decoder: RansDecoder,
        means: Tensor,
        scales: Tensor,
        quant_step: Tensor,
        gaussian_cdf: list[list[int]],
        gaussian_lengths: list[int],
        gaussian_offsets: list[int],
    ) -> Tensor:
        _, _, height, width = means.shape
        first_mask, second_mask = self._mask(
            height, width, dtype=means.dtype, device=means.device
        )
        quant_step = quant_step.clamp_min(0.5)
        scales_0, scales_1 = scales.chunk(2, 1)
        means_0, means_1 = means.chunk(2, 1)
        scales_first = scales_0 * first_mask + scales_1 * second_mask
        first_symbols = self._decode_symbols(
            decoder,
            self._gaussian_indexes(scales_first),
            gaussian_cdf,
            gaussian_lengths,
            gaussian_offsets,
            shape=scales_first.shape,
            dtype=means.dtype,
            device=means.device,
        )
        y_hat_0_0 = (first_symbols + means_0) * first_mask
        y_hat_1_1 = (first_symbols + means_1) * second_mask
        spatial_input = torch.cat(
            (y_hat_0_0, y_hat_1_1, means, scales, quant_step), dim=1
        )
        scales_0, means_0, scales_1, means_1 = self.y_spatial_prior(
            spatial_input
        ).chunk(4, 1)
        scales_second = scales_0 * second_mask + scales_1 * first_mask
        second_symbols = self._decode_symbols(
            decoder,
            self._gaussian_indexes(scales_second),
            gaussian_cdf,
            gaussian_lengths,
            gaussian_offsets,
            shape=scales_second.shape,
            dtype=means.dtype,
            device=means.device,
        )
        y_hat_0_1 = (second_symbols + means_0) * second_mask
        y_hat_1_0 = (second_symbols + means_1) * first_mask
        return (
            torch.cat((y_hat_0_0 + y_hat_0_1, y_hat_1_1 + y_hat_1_0), dim=1)
            * quant_step
        )

    def decompress(
        self, strings: Sequence[bytes], shape: Sequence[int]
    ) -> dict[str, Tensor]:
        if len(strings) != 1:
            raise ValueError(
                "EVC standard payload requires exactly one entropy string."
            )
        if len(shape) != 2:
            raise ValueError("EVC standard payload shape must be [height, width].")
        height, width = (int(value) for value in shape)
        if height <= 0 or width <= 0 or height % 64 or width % 64:
            raise ValueError(
                "EVC payload shape must contain positive dimensions divisible by 64."
            )
        device = self.q_basic.device
        dtype = self.q_basic.dtype
        z_height, z_width = height // 64, width // 64
        z_cdf, z_lengths, z_offsets = self._cdf_info("z")
        gaussian_cdf, gaussian_lengths, gaussian_offsets = self._cdf_info("gaussian")
        decoder = RansDecoder()
        decoder.set_stream(strings[0])
        z_indexes = torch.arange(self.N, dtype=torch.int32).view(1, -1, 1, 1)
        z_indexes = z_indexes.repeat(1, 1, z_height, z_width).reshape(-1).tolist()
        z_hat = self._decode_symbols(
            decoder,
            z_indexes,
            z_cdf,
            z_lengths,
            z_offsets,
            shape=(1, self.N, z_height, z_width),
            dtype=dtype,
            device=device,
        )
        parameters = self.y_prior_fusion(self.hyper_dec(z_hat))
        quant_step, scales, means = parameters.chunk(3, 1)
        y_hat = self._decode_dual_prior(
            decoder,
            means,
            scales,
            quant_step,
            gaussian_cdf,
            gaussian_lengths,
            gaussian_offsets,
        )
        return {"x_hat": self.dec(y_hat * self._current_q()).clamp_(0, 1)}
