# Copyright (c) 2021 InvCompress contributors
# Copyright (c) 2026 InterDigital Communications, Inc.
# SPDX-License-Identifier: Apache-2.0

"""InvCompress compatibility model for the official MSE checkpoints.

The released graph replaces Cheng2020's analysis/synthesis transforms with
enhancement, invertible-squeeze, and attention modules. Its hyperprior,
masked autoregressive context, entropy models, and two-stream rANS protocol
are inherited from CompressAI's maintained Cheng2020 implementation.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch import Tensor

from compressai.layers import AttentionBlock
from compressai.models.waseda import Cheng2020Anchor
from compressai.registry import register_model


__all__ = ["InvCompress"]


class _AttentionModule(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.forw_att = AttentionBlock(channels)
        self.back_att = AttentionBlock(channels)

    def forward(self, x: Tensor, *, reverse: bool = False) -> Tensor:
        return self.back_att(x) if reverse else self.forw_att(x)


class _EnhancementModule(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.forw_enh = _EnhancementBlock(channels)
        self.back_enh = _EnhancementBlock(channels)

    def forward(self, x: Tensor, *, reverse: bool = False) -> Tensor:
        return self.back_enh(x) if reverse else self.forw_enh(x)


class _EnhancementBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            _DenseBlock(3, channels),
            nn.Conv2d(channels, channels, kernel_size=1),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.Conv2d(channels, channels, kernel_size=1),
            _DenseBlock(channels, 3),
        )

    def forward(self, x: Tensor) -> Tensor:
        return x + self.layers(x) * 0.2


class _InvertibleCompression(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.in_nc = 3
        self.out_nc = int(channels)
        self.operations = nn.ModuleList()

        for kernel_size in (5, 5, 3, 3):
            self.operations.append(_SqueezeLayer(2))
            self.in_nc *= 4
            self.operations.append(_InvertibleConv1x1(self.in_nc))
            self.operations.extend(
                _CouplingLayer(self.in_nc // 4, self.in_nc * 3 // 4, kernel_size)
                for _ in range(3)
            )

    def forward(self, x: Tensor, *, reverse: bool = False) -> Tensor:
        if not reverse:
            for operation in self.operations:
                x = operation(x)
            batch, channels, height, width = x.shape
            return torch.mean(
                x.reshape(batch, channels // self.out_nc, self.out_nc, height, width),
                dim=1,
            )

        x = x.repeat(1, self.in_nc // self.out_nc, 1, 1)
        for operation in reversed(self.operations):
            x = operation(x, reverse=True)
        return x


class _CouplingLayer(nn.Module):
    def __init__(self, split_len1: int, split_len2: int, kernel_size: int) -> None:
        super().__init__()
        self.split_len1 = int(split_len1)
        self.split_len2 = int(split_len2)
        self.clamp = 1.0
        self.G1 = _Bottleneck(self.split_len1, self.split_len2, kernel_size)
        self.G2 = _Bottleneck(self.split_len2, self.split_len1, kernel_size)
        self.H1 = _Bottleneck(self.split_len1, self.split_len2, kernel_size)
        self.H2 = _Bottleneck(self.split_len2, self.split_len1, kernel_size)

    def forward(self, x: Tensor, *, reverse: bool = False) -> Tensor:
        x1 = x.narrow(1, 0, self.split_len1)
        x2 = x.narrow(1, self.split_len1, self.split_len2)
        if not reverse:
            y1 = x1.mul(
                torch.exp(self.clamp * (torch.sigmoid(self.G2(x2)) * 2.0 - 1.0))
            ) + self.H2(x2)
            y2 = x2.mul(
                torch.exp(self.clamp * (torch.sigmoid(self.G1(y1)) * 2.0 - 1.0))
            ) + self.H1(y1)
        else:
            y2 = (x2 - self.H1(x1)).div(
                torch.exp(self.clamp * (torch.sigmoid(self.G1(x1)) * 2.0 - 1.0))
            )
            y1 = (x1 - self.H2(y2)).div(
                torch.exp(self.clamp * (torch.sigmoid(self.G2(y2)) * 2.0 - 1.0))
            )
        return torch.cat((y1, y2), dim=1)


class _Bottleneck(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int) -> None:
        super().__init__()
        padding = (kernel_size - 1) // 2
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size, padding=padding)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=1)
        self.conv3 = nn.Conv2d(out_channels, out_channels, kernel_size, padding=padding)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x: Tensor) -> Tensor:
        x = self.lrelu(self.conv1(x))
        x = self.lrelu(self.conv2(x))
        return self.conv3(x)


class _SqueezeLayer(nn.Module):
    def __init__(self, factor: int) -> None:
        super().__init__()
        self.factor = int(factor)

    def forward(self, x: Tensor, *, reverse: bool = False) -> Tensor:
        return self._unsqueeze(x) if reverse else self._squeeze(x)

    def _squeeze(self, x: Tensor) -> Tensor:
        batch, channels, height, width = x.shape
        if height % self.factor or width % self.factor:
            raise ValueError("InvCompress squeeze input must be factor-aligned.")
        return (
            x.reshape(
                batch,
                channels,
                height // self.factor,
                self.factor,
                width // self.factor,
                self.factor,
            )
            .permute(0, 3, 5, 1, 2, 4)
            .contiguous()
            .reshape(
                batch,
                self.factor**2 * channels,
                height // self.factor,
                width // self.factor,
            )
        )

    def _unsqueeze(self, x: Tensor) -> Tensor:
        batch, channels, height, width = x.shape
        if channels % self.factor**2:
            raise ValueError("InvCompress unsqueeze channels must be factor-aligned.")
        return (
            x.reshape(
                batch,
                self.factor,
                self.factor,
                channels // self.factor**2,
                height,
                width,
            )
            .permute(0, 3, 4, 1, 5, 2)
            .contiguous()
            .reshape(
                batch,
                channels // self.factor**2,
                height * self.factor,
                width * self.factor,
            )
        )


class _InvertibleConv1x1(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.w_shape = [int(channels), int(channels)]
        self.weight = nn.Parameter(torch.linalg.qr(torch.randn(*self.w_shape))[0])

    def forward(self, x: Tensor, *, reverse: bool = False) -> Tensor:
        if reverse:
            weight = torch.inverse(self.weight.double()).float()
        else:
            weight = self.weight
        return F.conv2d(x, weight.reshape(*self.w_shape, 1, 1))


class _DenseBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        growth_channels: int = 32,
    ) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, growth_channels, 3, padding=1)
        self.conv2 = nn.Conv2d(
            in_channels + growth_channels, growth_channels, 3, padding=1
        )
        self.conv3 = nn.Conv2d(
            in_channels + 2 * growth_channels, growth_channels, 3, padding=1
        )
        self.conv4 = nn.Conv2d(
            in_channels + 3 * growth_channels, growth_channels, 3, padding=1
        )
        self.conv5 = nn.Conv2d(
            in_channels + 4 * growth_channels, out_channels, 3, padding=1
        )
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x: Tensor) -> Tensor:
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat((x, x1), dim=1)))
        x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), dim=1)))
        x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), dim=1)))
        return self.conv5(torch.cat((x, x1, x2, x3, x4), dim=1))


@register_model("invcompress")
class InvCompress(Cheng2020Anchor):
    """Official InvCompress graph with current CompressAI entropy interfaces."""

    def __init__(self, N: int = 192, **kwargs: Any) -> None:
        super().__init__(N=N, **kwargs)
        # The released state has no ordinary Cheng2020 analysis/synthesis keys.
        self.g_a = None
        self.g_s = None
        self.enh = _EnhancementModule(64)
        self.inv = _InvertibleCompression(N)
        self.attention = _AttentionModule(N)

    def g_a_func(self, x: Tensor) -> Tensor:
        return self.attention(self.inv(self.enh(x)))

    def g_s_func(self, x: Tensor) -> Tensor:
        return self.enh(
            self.inv(self.attention(x, reverse=True), reverse=True), reverse=True
        )

    def forward(self, x: Tensor) -> dict[str, Any]:
        y = self.g_a_func(x)
        z = self.h_a(y)
        z_hat, z_likelihoods = self.entropy_bottleneck(z)
        params = self.h_s(z_hat)

        y_hat = self.gaussian_conditional.quantize(
            y, "noise" if self.training else "dequantize"
        )
        ctx_params = self.context_prediction(y_hat)
        scales_hat, means_hat = self.entropy_parameters(
            torch.cat((params, ctx_params), dim=1)
        ).chunk(2, dim=1)
        _, y_likelihoods = self.gaussian_conditional(y, scales_hat, means=means_hat)
        return {
            "x_hat": self.g_s_func(y_hat),
            "likelihoods": {"y": y_likelihoods, "z": z_likelihoods},
        }

    @classmethod
    def from_state_dict(cls, state_dict: Mapping[str, Tensor]) -> "InvCompress":
        model = cls(N=int(state_dict["h_a.0.weight"].shape[0]))
        model.load_state_dict(state_dict, strict=True)
        return model

    def compress(self, x: Tensor) -> dict[str, Any]:
        y = self.g_a_func(x)
        z = self.h_a(y)
        z_strings = self.entropy_bottleneck.compress(z)
        z_hat = self.entropy_bottleneck.decompress(z_strings, z.shape[-2:])
        params = self.h_s(z_hat)

        scale = 4
        kernel_size = 5
        padding = (kernel_size - 1) // 2
        y_height = z_hat.shape[2] * scale
        y_width = z_hat.shape[3] * scale
        y_padded = F.pad(y, (padding, padding, padding, padding))
        y_strings = [
            self._compress_ar(
                y_padded[index : index + 1],
                params[index : index + 1],
                y_height,
                y_width,
                kernel_size,
                padding,
            )
            for index in range(y.shape[0])
        ]
        return {"strings": [y_strings, z_strings], "shape": tuple(z.shape[-2:])}

    def decompress(
        self,
        strings: Sequence[Sequence[bytes]],
        shape: Sequence[int],
    ) -> dict[str, Tensor]:
        if len(strings) != 2:
            raise ValueError("InvCompress payload must contain y and z streams.")

        z_hat = self.entropy_bottleneck.decompress(strings[1], shape)
        params = self.h_s(z_hat)
        scale = 4
        kernel_size = 5
        padding = (kernel_size - 1) // 2
        y_height = z_hat.shape[2] * scale
        y_width = z_hat.shape[3] * scale
        y_hat = torch.zeros(
            (
                z_hat.shape[0],
                self.M,
                y_height + 2 * padding,
                y_width + 2 * padding,
            ),
            device=z_hat.device,
            dtype=z_hat.dtype,
        )
        for index, y_string in enumerate(strings[0]):
            self._decompress_ar(
                y_string,
                y_hat[index : index + 1],
                params[index : index + 1],
                y_height,
                y_width,
                kernel_size,
                padding,
            )
        y_hat = F.pad(y_hat, (-padding, -padding, -padding, -padding))
        return {"x_hat": self.g_s_func(y_hat).clamp_(0, 1)}
