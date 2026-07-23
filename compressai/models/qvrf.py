# Copyright (c) 2022-2023, Bytedance Inc.
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted (subject to the limitations in the disclaimer
# below) provided that the following conditions are met:
#
# * Redistributions of source code must retain the above copyright notice,
#   this list of conditions and the following disclaimer.
# * Redistributions in binary form must reproduce the above copyright notice,
#   this list of conditions and the following disclaimer in the documentation
#   and/or other materials provided with the distribution.
# * Neither the name of InterDigital Communications, Inc nor the names of its
#   contributors may be used to endorse or promote products derived from this
#   software without specific prior written permission.
#
# NO EXPRESS OR IMPLIED LICENSES TO ANY PARTY'S PATENT RIGHTS ARE GRANTED BY
# THIS LICENSE. THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND
# CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT
# NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A
# PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR
# CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
# EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
# PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS;
# OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY,
# WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR
# OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF
# ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

"""QVRF's discrete-rate Cheng2020 attention compatibility model.

The public QRAF checkpoint shares the current Cheng2020 attention architecture
byte-for-byte except for its learned eight-entry ``Gain`` parameter.  The gain
controls the source's recursive quantization and entropy-model scale, so this
is intentionally not an alias for the unrelated quantization-offset VBR models
in :mod:`compressai.models.vbr`.

Only the published discrete indices are exposed here. QRAF's continuous
``factor`` inference is a separate protocol and needs its own card rather than
silently changing the meaning of a discrete curve point.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from compressai.ans import BufferedRansEncoder, RansDecoder
from compressai.registry import register_model

from .waseda import Cheng2020Attention

__all__ = ["QVRF"]


_EPS = 1e-9
_DISCRETE_LAMBDAS = (0.0018, 0.0035, 0.0067, 0.0130, 0.025, 0.0483, 0.0932, 0.18)
_INITIAL_GAINS = (1.0000, 1.3944, 1.9293, 2.6874, 3.7268, 5.1801, 7.1957, 10.0000)


def _ste_round(value: torch.Tensor) -> torch.Tensor:
    """Round in the forward pass while preserving QRAF's unit STE gradient."""

    return value + (torch.round(value) - value).detach()


@register_model("qvrf-cheng2020")
class QVRF(Cheng2020Attention):
    """QRAF's discrete eight-rate Cheng2020 attention model.

    The regular neural transforms, context analysis and reconstruction stay on
    the selected CUDA device. As in native CompressAI autoregressive models,
    only the C++ rANS boundary consumes CPU-resident lists of symbols and CDF
    indexes.
    """

    def __init__(self, N: int = 192, **kwargs: Any) -> None:
        super().__init__(N=N, **kwargs)
        self.lmbda = list(_DISCRETE_LAMBDAS)
        self.Gain = nn.Parameter(torch.tensor(_INITIAL_GAINS), requires_grad=True)
        self.levels = len(self.lmbda)
        self._runtime = {"index": 0}

    def configure_runtime(self, runtime: dict[str, Any]) -> None:
        """Select a published discrete rate without changing the state contract."""

        unknown = set(runtime).difference({"index"})
        if unknown:
            raise ValueError(f"Unsupported QVRF runtime keys: {sorted(unknown)}")
        index = runtime.get("index", 0)
        if isinstance(index, bool) or not isinstance(index, int):
            raise TypeError("QVRF runtime.index must be an integer.")
        if index not in range(self.levels):
            raise ValueError(
                f"QVRF runtime.index must be in [0, {self.levels - 1}], got {index}."
            )
        self._runtime = {"index": index}

    @property
    def rate_index(self) -> int:
        return int(self._runtime["index"])

    def _forward_scale(self) -> torch.Tensor:
        """Match QRAF's stage-3 forward-scale convention exactly enough for CUDA."""

        index = self.rate_index
        if index == 0:
            return self.Gain[0].detach()
        return torch.maximum(self.Gain[index], self.Gain.new_tensor(1e-4)) + _EPS

    def _coding_scale(self) -> torch.Tensor:
        """Match QRAF's published discrete actual-coding scale convention."""

        return torch.abs(self.Gain[self.rate_index])

    def forward(
        self, x: torch.Tensor
    ) -> dict[str, dict[str, torch.Tensor] | torch.Tensor]:
        """Run QRAF's stage-3 recursive likelihood estimate for the selected index."""

        scale = self._forward_scale()
        rescale = scale.detach().reciprocal()
        y = self.g_a(x)
        z = self.h_a(y)
        _, z_likelihoods = self.entropy_bottleneck(z)

        z_offset = self.entropy_bottleneck._get_medians()
        z_tmp = z - z_offset
        z_hat = _ste_round(z_tmp) + z_offset
        params = self.h_s(z_hat)

        kernel_size = 5
        padding = (kernel_size - 1) // 2
        y_hat = F.pad(y, (padding, padding, padding, padding))
        y_hat, y_likelihoods = self._ste_quantization(
            y_hat,
            params,
            y.size(2),
            y.size(3),
            kernel_size,
            padding,
            scale,
            rescale,
        )
        return {
            "x_hat": self.g_s(y_hat),
            "likelihoods": {"y": y_likelihoods, "z": z_likelihoods},
        }

    def _ste_quantization(
        self,
        y_hat: torch.Tensor,
        params: torch.Tensor,
        height: int,
        width: int,
        kernel_size: int,
        padding: int,
        scale: torch.Tensor,
        rescale: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        y_likelihoods = torch.zeros(
            (y_hat.size(0), y_hat.size(1), height, width),
            device=y_hat.device,
            dtype=y_hat.dtype,
        )
        masked_weight = self.context_prediction.weight * self.context_prediction.mask
        for h in range(height):
            for w in range(width):
                y_crop = y_hat[:, :, h : h + kernel_size, w : w + kernel_size].clone()
                ctx_params = F.conv2d(
                    y_crop,
                    masked_weight,
                    bias=self.context_prediction.bias,
                )
                hyper_params = params[:, :, h : h + 1, w : w + 1]
                gaussian_params = (
                    self.entropy_parameters(
                        torch.cat((hyper_params, ctx_params), dim=1)
                    )
                    .squeeze(3)
                    .squeeze(2)
                )
                scales_hat, means_hat = gaussian_params.chunk(2, 1)
                y_center = y_crop[:, :, padding, padding]
                _, y_likelihoods[:, :, h : h + 1, w : w + 1] = (
                    self.gaussian_conditional(
                        ((y_center - means_hat) * scale).unsqueeze(2).unsqueeze(3),
                        (scales_hat * scale).unsqueeze(2).unsqueeze(3),
                    )
                )
                centered_scaled = (y_center - means_hat.detach()) * scale
                y_quantized = _ste_round(centered_scaled)
                y_hat[:, :, h + padding, w + padding] = (
                    y_quantized * rescale + means_hat.detach()
                )
        return F.pad(y_hat, (-padding, -padding, -padding, -padding)), y_likelihoods

    def compress(self, x: torch.Tensor) -> dict[str, object]:
        """Encode QRAF's scaled symbols using its native two-stream schedule."""

        scale = self._coding_scale()
        rescale = scale.reciprocal()
        y = self.g_a(x)
        z = self.h_a(y)
        z_strings = self.entropy_bottleneck.compress(z)
        z_hat = self.entropy_bottleneck.decompress(z_strings, z.size()[-2:])
        params = self.h_s(z_hat)

        kernel_size = 5
        padding = (kernel_size - 1) // 2
        height = z_hat.size(2) * 4
        width = z_hat.size(3) * 4
        y_hat = F.pad(y, (padding, padding, padding, padding))
        y_strings = [
            self._compress_ar_scaled(
                y_hat[index : index + 1],
                params[index : index + 1],
                height,
                width,
                kernel_size,
                padding,
                scale,
                rescale,
            )
            for index in range(y.size(0))
        ]
        return {"strings": [y_strings, z_strings], "shape": z.size()[-2:]}

    def _compress_ar_scaled(
        self,
        y_hat: torch.Tensor,
        params: torch.Tensor,
        height: int,
        width: int,
        kernel_size: int,
        padding: int,
        scale: torch.Tensor,
        rescale: torch.Tensor,
    ) -> bytes:
        cdf = self.gaussian_conditional.quantized_cdf.tolist()
        cdf_lengths = self.gaussian_conditional.cdf_length.tolist()
        offsets = self.gaussian_conditional.offset.tolist()
        encoder = BufferedRansEncoder()
        symbols: list[int] = []
        indexes: list[int] = []
        masked_weight = self.context_prediction.weight * self.context_prediction.mask

        for h in range(height):
            for w in range(width):
                y_crop = y_hat[:, :, h : h + kernel_size, w : w + kernel_size]
                ctx_params = F.conv2d(
                    y_crop,
                    masked_weight,
                    bias=self.context_prediction.bias,
                )
                hyper_params = params[:, :, h : h + 1, w : w + 1]
                gaussian_params = (
                    self.entropy_parameters(
                        torch.cat((hyper_params, ctx_params), dim=1)
                    )
                    .squeeze(3)
                    .squeeze(2)
                )
                scales_hat, means_hat = gaussian_params.chunk(2, 1)
                symbol_indexes = self.gaussian_conditional.build_indexes(
                    scales_hat * scale
                )
                y_center = y_crop[:, :, padding, padding]
                y_symbols = self.gaussian_conditional.quantize(
                    (y_center - means_hat) * scale, "symbols"
                )
                y_hat[:, :, h + padding, w + padding] = y_symbols * rescale + means_hat
                symbols.extend(y_symbols.squeeze().tolist())
                indexes.extend(symbol_indexes.squeeze().tolist())

        encoder.encode_with_indexes(symbols, indexes, cdf, cdf_lengths, offsets)
        return encoder.flush()

    def decompress(
        self, strings: list[object], shape: tuple[int, int]
    ) -> dict[str, torch.Tensor]:
        """Decode the selected QRAF discrete-rate stream on the model device."""

        if not isinstance(strings, list) or len(strings) != 2:
            raise TypeError("QVRF expects [y_strings, z_strings].")
        y_strings, z_strings = strings
        if not isinstance(y_strings, list) or not isinstance(z_strings, list):
            raise TypeError("QVRF stream containers must both be lists.")

        scale = self._coding_scale()
        rescale = scale.reciprocal()
        z_hat = self.entropy_bottleneck.decompress(z_strings, shape)
        params = self.h_s(z_hat)
        kernel_size = 5
        padding = (kernel_size - 1) // 2
        height = z_hat.size(2) * 4
        width = z_hat.size(3) * 4
        y_hat = torch.zeros(
            (z_hat.size(0), self.M, height + 2 * padding, width + 2 * padding),
            device=z_hat.device,
            dtype=z_hat.dtype,
        )
        for index, y_string in enumerate(y_strings):
            if not isinstance(y_string, bytes):
                raise TypeError("QVRF y stream must contain bytes.")
            self._decompress_ar_scaled(
                y_string,
                y_hat[index : index + 1],
                params[index : index + 1],
                height,
                width,
                kernel_size,
                padding,
                scale,
                rescale,
            )
        y_hat = F.pad(y_hat, (-padding, -padding, -padding, -padding))
        return {"x_hat": self.g_s(y_hat).clamp_(0, 1)}

    def _decompress_ar_scaled(
        self,
        y_string: bytes,
        y_hat: torch.Tensor,
        params: torch.Tensor,
        height: int,
        width: int,
        kernel_size: int,
        padding: int,
        scale: torch.Tensor,
        rescale: torch.Tensor,
    ) -> None:
        cdf = self.gaussian_conditional.quantized_cdf.tolist()
        cdf_lengths = self.gaussian_conditional.cdf_length.tolist()
        offsets = self.gaussian_conditional.offset.tolist()
        decoder = RansDecoder()
        decoder.set_stream(y_string)

        for h in range(height):
            for w in range(width):
                y_crop = y_hat[:, :, h : h + kernel_size, w : w + kernel_size]
                ctx_params = F.conv2d(
                    y_crop,
                    self.context_prediction.weight,
                    bias=self.context_prediction.bias,
                )
                hyper_params = params[:, :, h : h + 1, w : w + 1]
                gaussian_params = self.entropy_parameters(
                    torch.cat((hyper_params, ctx_params), dim=1)
                )
                scales_hat, means_hat = gaussian_params.chunk(2, 1)
                symbol_indexes = self.gaussian_conditional.build_indexes(
                    scales_hat * scale
                )
                symbols = decoder.decode_stream(
                    symbol_indexes.squeeze().tolist(), cdf, cdf_lengths, offsets
                )
                y_symbols = torch.tensor(
                    symbols,
                    device=scales_hat.device,
                    dtype=scales_hat.dtype,
                ).reshape(1, -1, 1, 1)
                y_hat[
                    :, :, h + padding : h + padding + 1, w + padding : w + padding + 1
                ] = (
                    self.gaussian_conditional.dequantize(y_symbols) * rescale
                    + means_hat
                )

    @classmethod
    def from_state_dict(cls, state_dict: Mapping[str, torch.Tensor]) -> "QVRF":
        """Instantiate a raw-compatible QVRF module from its state layout."""

        N = state_dict["g_a.0.conv1.weight"].size(0)
        model = cls(N=N)
        model.load_state_dict(state_dict, strict=True)
        return model
