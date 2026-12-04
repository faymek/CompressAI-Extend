"""WeConvene compatibility model for the released ECCV 2024 MSE curve.

The public checkpoints use an author-specific wavelet transform and two
sequential Gaussian-coded latent streams: the low-frequency DWT coefficients
are coded first, then condition the high-frequency coefficients.  This module
keeps that topology and its state-dict names so the raw checkpoints can be
strict-loaded directly.  It deliberately reuses CompressAI's entropy models,
rANS implementation, residual blocks, attention gate, and generic PyWavelets
Haar primitives rather than making the author repository a runtime dependency.

PyWavelets is optional and belongs in the card-specific ``lic-weconvene`` UV
group.  The DWT/IDWT execution itself remains ordinary PyTorch grouped
convolution on the model's CUDA device.
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

import torch
import torch.nn as nn

from torch import Tensor

from compressai.ans import BufferedRansEncoder, RansDecoder
from compressai.entropy_models import EntropyBottleneck, GaussianConditional
from compressai.layers import (
    GDN,
    AttentionBlock,
    ResidualBlock,
    ResidualBlockUpsample,
    ResidualBlockWithStride,
    conv1x1,
    conv3x3,
    subpel_conv3x3,
)
from compressai.layers.wave import PyWaveletsDWT2D, PyWaveletsIDWT2D
from compressai.models.base import CompressionModel
from compressai.models.utils import conv
from compressai.registry import register_model

__all__ = ["WeConvene"]


class _WaveletResidualBlockWithStride(nn.Module):
    """Author-compatible wavelet analysis residual block.

    ``conv2`` is intentionally retained although this released inference
    path does not consume it: public checkpoints contain the parameter and
    strict loading is part of the direct-raw compatibility contract.
    """

    def __init__(self, in_ch: int, out_ch: int, stride: int = 2) -> None:
        super().__init__()
        self.conv1 = conv3x3(in_ch, out_ch, stride=stride)
        self.leaky_relu = nn.LeakyReLU(inplace=True)
        self.conv2 = conv3x3(out_ch, out_ch)
        self.gdn_low = GDN(out_ch)
        self.gdn_high = GDN(3 * out_ch)
        self.dwt = PyWaveletsDWT2D("haar")
        self.idwt = PyWaveletsIDWT2D("haar")
        self.low_freq_conv = conv3x3(out_ch, out_ch)
        self.high_freq_conv = conv3x3(3 * out_ch, 3 * out_ch)
        self.skip = (
            conv1x1(in_ch, out_ch, stride=stride)
            if stride != 1 or in_ch != out_ch
            else None
        )

    def forward(self, input_tensor: Tensor) -> Tensor:
        identity = input_tensor
        output = self.leaky_relu(self.conv1(input_tensor))
        low_freq, high_freq = self.dwt(output).split(
            (output.size(1), 3 * output.size(1)), dim=1
        )
        output = self.idwt(
            torch.cat(
                (
                    self.gdn_low(self.low_freq_conv(low_freq)),
                    self.gdn_high(self.high_freq_conv(high_freq)),
                ),
                dim=1,
            )
        )
        if self.skip is not None:
            identity = self.skip(input_tensor)
        return output + identity


class _WaveletResidualBlockUpsample(nn.Module):
    """Author-compatible wavelet synthesis residual block."""

    def __init__(self, in_ch: int, out_ch: int, upsample: int = 2) -> None:
        super().__init__()
        self.subpel_conv = subpel_conv3x3(in_ch, out_ch, upsample)
        self.leaky_relu = nn.LeakyReLU(inplace=True)
        self.igdn_low = GDN(out_ch, inverse=True)
        self.igdn_high = GDN(3 * out_ch, inverse=True)
        # The released state has independent sub-pixel modules for the main
        # and skip paths, so do not collapse them into a shared module.
        self.upsample = subpel_conv3x3(in_ch, out_ch, upsample)
        self.dwt = PyWaveletsDWT2D("haar")
        self.idwt = PyWaveletsIDWT2D("haar")
        self.low_freq_conv = conv3x3(out_ch, out_ch)
        self.high_freq_conv = conv3x3(3 * out_ch, 3 * out_ch)

    def forward(self, input_tensor: Tensor) -> Tensor:
        output = self.leaky_relu(self.subpel_conv(input_tensor))
        low_freq, high_freq = self.dwt(output).split(
            (output.size(1), 3 * output.size(1)), dim=1
        )
        output = self.idwt(
            torch.cat(
                (
                    self.igdn_low(self.low_freq_conv(low_freq)),
                    self.igdn_high(self.high_freq_conv(high_freq)),
                ),
                dim=1,
            )
        )
        return output + self.upsample(input_tensor)


class _ResidualSwinBlock(nn.Module):
    """The released ``SwinBlock`` is two CompressAI residual blocks.

    Its name is retained only to preserve the checkpoint namespace; no Swin
    attention is instantiated on this WeConvene path.
    """

    def __init__(self, input_dim: int, output_dim: int) -> None:
        super().__init__()
        self.block_1 = ResidualBlock(input_dim, output_dim)
        self.block_2 = ResidualBlock(input_dim, input_dim)

    def forward(self, input_tensor: Tensor) -> Tensor:
        return self.block_2(self.block_1(input_tensor))


class _WeConveneSWAtten(AttentionBlock):
    """Source-compatible attention gate with residual ``non_local_block``."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        *,
        inter_dim: int = 128,
    ) -> None:
        super().__init__(N=inter_dim)
        self.non_local_block = _ResidualSwinBlock(inter_dim, inter_dim)
        self.in_conv = conv1x1(input_dim, inter_dim)
        self.out_conv = conv1x1(inter_dim, output_dim)

    def forward(self, input_tensor: Tensor) -> Tensor:
        output = self.in_conv(input_tensor)
        identity = output
        non_local = self.non_local_block(output)
        output = self.conv_a(output) * torch.sigmoid(self.conv_b(non_local))
        return self.out_conv(output + identity)


def _ste_round(input_tensor: Tensor) -> Tensor:
    return torch.round(input_tensor) - input_tensor.detach() + input_tensor


@register_model("weconvene")
class WeConvene(CompressionModel):
    """ECCV 2024 WeConvene MSE codec with LF-to-HF three-stream coding.

    The released six-point curve has ``N=128``, ``M=320``, five channel
    slices, five-slice support, a 192-channel hyperprior, and Haar filters.
    The constructor keeps those facts explicit and rejects layout changes the
    public checkpoint namespace cannot represent.
    """

    _RELEASE_CONFIG = (2, 2, 2, 2, 2, 2)
    _RELEASE_HEAD_DIM = (8, 16, 32, 32, 16, 8)
    _HYPER_CHANNELS = 192

    def __init__(
        self,
        config: Sequence[int] = _RELEASE_CONFIG,
        head_dim: Sequence[int] = _RELEASE_HEAD_DIM,
        drop_path_rate: float = 0.0,
        N: int = 128,
        M: int = 320,
        num_slices: int = 5,
        max_support_slices: int = 5,
        wavelet: str = "haar",
        **_: Any,
    ) -> None:
        super().__init__()
        config = tuple(int(value) for value in config)
        head_dim = tuple(int(value) for value in head_dim)
        if config != self._RELEASE_CONFIG:
            raise ValueError(f"WeConvene supports config={self._RELEASE_CONFIG} only.")
        if head_dim != self._RELEASE_HEAD_DIM:
            raise ValueError(
                f"WeConvene supports head_dim={self._RELEASE_HEAD_DIM} only."
            )
        if N != 128 or M != 320:
            raise ValueError("Released WeConvene checkpoints require N=128 and M=320.")
        if num_slices != 5 or max_support_slices != 5:
            raise ValueError(
                "Released WeConvene checkpoints require five slices and five-slice support."
            )
        if wavelet != "haar":
            raise ValueError("Released WeConvene checkpoints require the Haar wavelet.")

        # ``drop_path_rate`` is accepted for source-card identity. The released
        # execution path has no active DropPath module.
        self.config = config
        self.head_dim = head_dim
        self.drop_path_rate = float(drop_path_rate)
        self.N = int(N)
        self.M = int(M)
        self.num_slices = int(num_slices)
        self.max_support_slices = int(max_support_slices)
        self.wavelet = wavelet

        self.dwt = PyWaveletsDWT2D(wavelet)
        self.idwt = PyWaveletsIDWT2D(wavelet)

        self.g_a = nn.Sequential(
            ResidualBlockWithStride(3, N, stride=1),
            ResidualBlock(N, N),
            ResidualBlock(N, N),
            ResidualBlock(N, N),
            _WaveletResidualBlockWithStride(N, N, stride=2),
            ResidualBlock(N, N),
            ResidualBlock(N, N),
            ResidualBlock(N, N),
            _WaveletResidualBlockWithStride(N, N, stride=2),
            ResidualBlock(N, N),
            ResidualBlock(N, N),
            ResidualBlock(N, N),
            conv3x3(N, M, stride=2),
        )
        self.g_s = nn.Sequential(
            ResidualBlockUpsample(M, N, 1),
            ResidualBlock(N, N),
            ResidualBlock(N, N),
            ResidualBlock(N, N),
            _WaveletResidualBlockUpsample(N, N, 2),
            ResidualBlock(N, N),
            ResidualBlock(N, N),
            ResidualBlock(N, N),
            _WaveletResidualBlockUpsample(N, N, 2),
            ResidualBlock(N, N),
            ResidualBlock(N, N),
            ResidualBlock(N, N),
            subpel_conv3x3(N, 3, 2),
        )
        self.h_a = nn.Sequential(
            _WaveletResidualBlockWithStride(4 * M, N, stride=2),
            ResidualBlock(N, N),
            ResidualBlock(N, N),
            ResidualBlock(N, N),
            conv3x3(N, self._HYPER_CHANNELS, stride=2),
        )
        self.h_mean_s = nn.Sequential(
            _WaveletResidualBlockUpsample(self._HYPER_CHANNELS, N, 2),
            ResidualBlock(N, N),
            ResidualBlock(N, N),
            ResidualBlock(N, N),
            subpel_conv3x3(N, M, 2),
        )
        self.h_scale_s = nn.Sequential(
            _WaveletResidualBlockUpsample(self._HYPER_CHANNELS, N, 2),
            ResidualBlock(N, N),
            ResidualBlock(N, N),
            ResidualBlock(N, N),
            subpel_conv3x3(N, M, 2),
        )

        real_slice_ch = M // num_slices
        imag_slice_ch = 3 * M // num_slices

        def support_count(index: int) -> int:
            return min(index, max_support_slices)

        self.atten_mean_real = nn.ModuleList(
            nn.Sequential(
                _WeConveneSWAtten(
                    M + real_slice_ch * support_count(index),
                    M + real_slice_ch * support_count(index),
                )
            )
            for index in range(num_slices)
        )
        self.atten_scale_real = nn.ModuleList(
            nn.Sequential(
                _WeConveneSWAtten(
                    M + real_slice_ch * support_count(index),
                    M + real_slice_ch * support_count(index),
                )
            )
            for index in range(num_slices)
        )
        self.atten_mean_imag = nn.ModuleList(
            nn.Sequential(
                _WeConveneSWAtten(
                    2 * M + imag_slice_ch * support_count(index),
                    M + imag_slice_ch * support_count(index),
                )
            )
            for index in range(num_slices)
        )
        self.atten_scale_imag = nn.ModuleList(
            nn.Sequential(
                _WeConveneSWAtten(
                    2 * M + imag_slice_ch * support_count(index),
                    M + imag_slice_ch * support_count(index),
                )
            )
            for index in range(num_slices)
        )

        self.cc_mean_transforms_real = self._make_entropy_transforms(M, real_slice_ch)
        self.cc_scale_transforms_real = self._make_entropy_transforms(M, real_slice_ch)
        self.cc_mean_transforms_imag = self._make_entropy_transforms(M, imag_slice_ch)
        self.cc_scale_transforms_imag = self._make_entropy_transforms(M, imag_slice_ch)
        self.lrp_transforms_real = self._make_entropy_transforms(
            M, real_slice_ch, include_current=True
        )
        self.lrp_transforms_imag = self._make_entropy_transforms(
            2 * M, imag_slice_ch, include_current=True
        )

        self.entropy_bottleneck = EntropyBottleneck(self._HYPER_CHANNELS)
        self.gaussian_conditional_real = GaussianConditional(None)
        self.gaussian_conditional_imag = GaussianConditional(None)

    def _make_entropy_transforms(
        self,
        base_channels: int,
        output_channels: int,
        *,
        include_current: bool = False,
    ) -> nn.ModuleList:
        transforms = []
        for index in range(self.num_slices):
            supports = min(index + int(include_current), self.max_support_slices + 1)
            transforms.append(
                nn.Sequential(
                    conv(
                        base_channels + output_channels * supports,
                        224,
                        stride=1,
                        kernel_size=3,
                    ),
                    nn.GELU(),
                    conv(224, 128, stride=1, kernel_size=3),
                    nn.GELU(),
                    conv(128, output_channels, stride=1, kernel_size=3),
                )
            )
        return nn.ModuleList(transforms)

    def _support(self, slices: List[Tensor]) -> List[Tensor]:
        return slices[: self.max_support_slices]

    def _real_parameters(
        self,
        slice_index: int,
        latent_means: Tensor,
        latent_scales: Tensor,
        history: List[Tensor],
        *,
        crop_to: Tuple[int, int] | None = None,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        support = self._support(history)
        mean_support = torch.cat([latent_means, *support], dim=1)
        mean_support = self.atten_mean_real[slice_index](mean_support)
        means = self.cc_mean_transforms_real[slice_index](mean_support)
        scale_support = torch.cat([latent_scales, *support], dim=1)
        scale_support = self.atten_scale_real[slice_index](scale_support)
        scales = self.cc_scale_transforms_real[slice_index](scale_support)
        if crop_to is not None:
            scales = scales[..., : crop_to[0], : crop_to[1]]
        return mean_support, means, scales

    def _imag_parameters(
        self,
        slice_index: int,
        latent_means: Tensor,
        latent_scales: Tensor,
        y_real_hat: Tensor,
        history: List[Tensor],
        *,
        crop_to: Tuple[int, int] | None = None,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        support = self._support(history)
        mean_support = torch.cat([latent_means, y_real_hat, *support], dim=1)
        mean_support = self.atten_mean_imag[slice_index](mean_support)
        means = self.cc_mean_transforms_imag[slice_index](mean_support)
        scale_support = torch.cat([latent_scales, y_real_hat, *support], dim=1)
        scale_support = self.atten_scale_imag[slice_index](scale_support)
        scales = self.cc_scale_transforms_imag[slice_index](scale_support)
        if crop_to is not None:
            scales = scales[..., : crop_to[0], : crop_to[1]]
        return mean_support, means, scales

    @staticmethod
    def _apply_lrp(transform: nn.Module, support: Tensor, y_hat: Tensor) -> Tensor:
        return y_hat + 0.5 * torch.tanh(transform(torch.cat([support, y_hat], dim=1)))

    def _analysis(self, input_tensor: Tensor) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        y = self.g_a(input_tensor)
        low_freq, high_freq = self.dwt(y).split((self.M, 3 * self.M), dim=1)
        z = self.h_a(torch.cat([low_freq, high_freq], dim=1))
        return y, low_freq, high_freq, z

    def forward(self, input_tensor: Tensor) -> Dict[str, Any]:
        y, low_freq, high_freq, z = self._analysis(input_tensor)
        _, z_likelihoods = self.entropy_bottleneck(z)
        z_offset = self.entropy_bottleneck._get_medians()
        z_hat = _ste_round(z - z_offset) + z_offset
        latent_scales = self.h_scale_s(z_hat)
        latent_means = self.h_mean_s(z_hat)

        y_real_hat_slices: List[Tensor] = []
        y_real_likelihoods: List[Tensor] = []
        real_means: List[Tensor] = []
        real_scales: List[Tensor] = []
        for slice_index, y_slice in enumerate(low_freq.chunk(self.num_slices, dim=1)):
            mean_support, means, scales = self._real_parameters(
                slice_index,
                latent_means,
                latent_scales,
                y_real_hat_slices,
                crop_to=tuple(y.shape[-2:]),
            )
            _, likelihood = self.gaussian_conditional_real(y_slice, scales, means)
            y_hat = _ste_round(y_slice - means) + means
            y_hat = self._apply_lrp(
                self.lrp_transforms_real[slice_index], mean_support, y_hat
            )
            y_real_hat_slices.append(y_hat)
            y_real_likelihoods.append(likelihood)
            real_means.append(means)
            real_scales.append(scales)

        y_real_hat = torch.cat(y_real_hat_slices, dim=1)
        y_imag_hat_slices: List[Tensor] = []
        y_imag_likelihoods: List[Tensor] = []
        imag_means: List[Tensor] = []
        imag_scales: List[Tensor] = []
        for slice_index, y_slice in enumerate(high_freq.chunk(self.num_slices, dim=1)):
            mean_support, means, scales = self._imag_parameters(
                slice_index,
                latent_means,
                latent_scales,
                y_real_hat,
                y_imag_hat_slices,
                crop_to=tuple(y.shape[-2:]),
            )
            _, likelihood = self.gaussian_conditional_imag(y_slice, scales, means)
            y_hat = _ste_round(y_slice - means) + means
            y_hat = self._apply_lrp(
                self.lrp_transforms_imag[slice_index],
                torch.cat([y_real_hat, mean_support], dim=1),
                y_hat,
            )
            y_imag_hat_slices.append(y_hat)
            y_imag_likelihoods.append(likelihood)
            imag_means.append(means)
            imag_scales.append(scales)

        y_hat = self.idwt(
            torch.cat([y_real_hat, torch.cat(y_imag_hat_slices, dim=1)], dim=1)
        )
        return {
            "x_hat": self.g_s(y_hat),
            "likelihoods": {
                "y_real": torch.cat(y_real_likelihoods, dim=1),
                "y_imag": torch.cat(y_imag_likelihoods, dim=1),
                "z": z_likelihoods,
            },
            "para": {
                "means_real": torch.cat(real_means, dim=1),
                "scales_real": torch.cat(real_scales, dim=1),
                "means_imag": torch.cat(imag_means, dim=1),
                "scales_imag": torch.cat(imag_scales, dim=1),
                "y": y,
            },
        }

    @staticmethod
    def _cdf_parameters(
        gaussian_conditional: GaussianConditional,
    ) -> Tuple[List[List[int]], List[int], List[int]]:
        return (
            gaussian_conditional.quantized_cdf.tolist(),
            gaussian_conditional.cdf_length.reshape(-1).int().tolist(),
            gaussian_conditional.offset.reshape(-1).int().tolist(),
        )

    def _encode_real(
        self, low_freq: Tensor, latent_means: Tensor, latent_scales: Tensor
    ) -> Tuple[List[bytes], Tensor]:
        cdf, cdf_lengths, offsets = self._cdf_parameters(self.gaussian_conditional_real)
        encoder = BufferedRansEncoder()
        symbols: List[int] = []
        indexes: List[int] = []
        y_hat_slices: List[Tensor] = []
        for slice_index, y_slice in enumerate(low_freq.chunk(self.num_slices, dim=1)):
            mean_support, means, scales = self._real_parameters(
                slice_index, latent_means, latent_scales, y_hat_slices
            )
            index = self.gaussian_conditional_real.build_indexes(scales)
            y_q = self.gaussian_conditional_real.quantize(y_slice, "symbols", means)
            y_hat = y_q + means
            symbols.extend(y_q.reshape(-1).tolist())
            indexes.extend(index.reshape(-1).tolist())
            y_hat_slices.append(
                self._apply_lrp(
                    self.lrp_transforms_real[slice_index], mean_support, y_hat
                )
            )
        encoder.encode_with_indexes(symbols, indexes, cdf, cdf_lengths, offsets)
        return [encoder.flush()], torch.cat(y_hat_slices, dim=1)

    def _encode_imag(
        self,
        high_freq: Tensor,
        latent_means: Tensor,
        latent_scales: Tensor,
        y_real_hat: Tensor,
    ) -> List[bytes]:
        cdf, cdf_lengths, offsets = self._cdf_parameters(self.gaussian_conditional_imag)
        encoder = BufferedRansEncoder()
        symbols: List[int] = []
        indexes: List[int] = []
        y_hat_slices: List[Tensor] = []
        for slice_index, y_slice in enumerate(high_freq.chunk(self.num_slices, dim=1)):
            mean_support, means, scales = self._imag_parameters(
                slice_index, latent_means, latent_scales, y_real_hat, y_hat_slices
            )
            index = self.gaussian_conditional_imag.build_indexes(scales)
            y_q = self.gaussian_conditional_imag.quantize(y_slice, "symbols", means)
            y_hat = y_q + means
            symbols.extend(y_q.reshape(-1).tolist())
            indexes.extend(index.reshape(-1).tolist())
            y_hat_slices.append(
                self._apply_lrp(
                    self.lrp_transforms_imag[slice_index],
                    torch.cat([y_real_hat, mean_support], dim=1),
                    y_hat,
                )
            )
        encoder.encode_with_indexes(symbols, indexes, cdf, cdf_lengths, offsets)
        return [encoder.flush()]

    def compress(self, input_tensor: Tensor) -> Dict[str, Any]:
        _, low_freq, high_freq, z = self._analysis(input_tensor)
        z_strings = self.entropy_bottleneck.compress(z)
        z_hat = self.entropy_bottleneck.decompress(z_strings, z.size()[-2:])
        latent_scales = self.h_scale_s(z_hat)
        latent_means = self.h_mean_s(z_hat)
        y_real_strings, y_real_hat = self._encode_real(
            low_freq, latent_means, latent_scales
        )
        y_imag_strings = self._encode_imag(
            high_freq, latent_means, latent_scales, y_real_hat
        )
        return {
            "strings": [y_real_strings, y_imag_strings, z_strings],
            "shape": z.size()[-2:],
        }

    @staticmethod
    def _decoded_symbols(
        decoder: RansDecoder,
        index: Tensor,
        cdf: List[List[int]],
        cdf_lengths: List[int],
        offsets: List[int],
        means: Tensor,
    ) -> Tensor:
        symbols = decoder.decode_stream(
            index.reshape(-1).tolist(), cdf, cdf_lengths, offsets
        )
        return torch.tensor(symbols, dtype=means.dtype, device=means.device).reshape_as(
            means
        )

    def _decode_real(
        self, latent_means: Tensor, latent_scales: Tensor, stream: bytes
    ) -> Tensor:
        cdf, cdf_lengths, offsets = self._cdf_parameters(self.gaussian_conditional_real)
        decoder = RansDecoder()
        decoder.set_stream(stream)
        y_hat_slices: List[Tensor] = []
        for slice_index in range(self.num_slices):
            mean_support, means, scales = self._real_parameters(
                slice_index, latent_means, latent_scales, y_hat_slices
            )
            index = self.gaussian_conditional_real.build_indexes(scales)
            symbols = self._decoded_symbols(
                decoder, index, cdf, cdf_lengths, offsets, means
            )
            y_hat = self.gaussian_conditional_real.dequantize(symbols, means)
            y_hat_slices.append(
                self._apply_lrp(
                    self.lrp_transforms_real[slice_index], mean_support, y_hat
                )
            )
        return torch.cat(y_hat_slices, dim=1)

    def _decode_imag(
        self,
        latent_means: Tensor,
        latent_scales: Tensor,
        y_real_hat: Tensor,
        stream: bytes,
    ) -> Tensor:
        cdf, cdf_lengths, offsets = self._cdf_parameters(self.gaussian_conditional_imag)
        decoder = RansDecoder()
        decoder.set_stream(stream)
        y_hat_slices: List[Tensor] = []
        for slice_index in range(self.num_slices):
            mean_support, means, scales = self._imag_parameters(
                slice_index,
                latent_means,
                latent_scales,
                y_real_hat,
                y_hat_slices,
            )
            index = self.gaussian_conditional_imag.build_indexes(scales)
            symbols = self._decoded_symbols(
                decoder, index, cdf, cdf_lengths, offsets, means
            )
            y_hat = self.gaussian_conditional_imag.dequantize(symbols, means)
            y_hat_slices.append(
                self._apply_lrp(
                    self.lrp_transforms_imag[slice_index],
                    torch.cat([y_real_hat, mean_support], dim=1),
                    y_hat,
                )
            )
        return torch.cat(y_hat_slices, dim=1)

    def decompress(
        self, strings: List[List[bytes]], shape: Tuple[int, int]
    ) -> Dict[str, Tensor]:
        y_real_strings, y_imag_strings, z_strings = strings
        z_hat = self.entropy_bottleneck.decompress(z_strings, shape)
        latent_scales = self.h_scale_s(z_hat)
        latent_means = self.h_mean_s(z_hat)
        y_real_hat = self._decode_real(latent_means, latent_scales, y_real_strings[0])
        y_imag_hat = self._decode_imag(
            latent_means, latent_scales, y_real_hat, y_imag_strings[0]
        )
        y_hat = self.idwt(torch.cat([y_real_hat, y_imag_hat], dim=1))
        return {"x_hat": self.g_s(y_hat).clamp_(0, 1)}

    @classmethod
    def from_state_dict(cls, state_dict: Dict[str, Tensor]) -> "WeConvene":
        model = cls(
            N=state_dict["g_a.0.conv1.weight"].size(0),
            M=state_dict["g_a.12.weight"].size(0),
        )
        model.load_state_dict(state_dict, strict=True)
        return model
