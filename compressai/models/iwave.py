# Copyright (c) 2021-2022, IEEE 1857.11 Working Group
# All rights reserved.
# Complete reference-software terms: licenses/iWave-COPYING.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the copyright notice, this list of
# conditions, and the disclaimer in the iWave reference-software COPYING file
# are retained. The reference software notes that third-party and patent rights
# may apply and are not granted.

"""Minimal MSE model closure for iWave / IEEE 1857.11 reference software.

This module intentionally contains only the MSE neural closure needed to load
the published state dicts.  It preserves the source's flattened parameter
layout so an official raw ``state_dict`` strict-loads without a key converter.
The custom arithmetic-container compatibility layer is deliberately kept
separate from this architecture definition.
"""

from __future__ import annotations

import math

from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch import Tensor

from ._iwave_arithmetic import (
    ArithmeticDecoder,
    ArithmeticEncoder,
    SimpleFrequencyTable,
)

__all__ = ["IWaveMSE"]


_LIFTING_COEFFICIENTS = (
    -1.586134342059924,
    -0.052980118572961,
    0.882911075530934,
    0.443506852043971,
    0.869864451624781,
    1.149604398860241,
)


class _TransformResBlock(nn.Module):
    def __init__(self, internal_channels: int = 16) -> None:
        super().__init__()
        self.internal_channel = internal_channels
        self.padding = nn.ReflectionPad2d(1)
        self.conv1 = nn.Conv2d(internal_channels, internal_channels, 3)
        self.relu = nn.ReLU(inplace=False)
        self.conv2 = nn.Conv2d(internal_channels, internal_channels, 3)

    def forward(self, x: Tensor) -> Tensor:
        residual = self.conv1(self.padding(x))
        residual = self.relu(residual)
        residual = self.conv2(self.padding(residual))
        return x + residual


class _AdditivePredictBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.padding_reflect = nn.ReflectionPad2d(1)
        self.conv_pre = nn.Conv2d(1, 16, 3)
        self.res1 = _TransformResBlock()
        self.res2 = _TransformResBlock()
        self.conv_post = nn.Conv2d(16, 1, 3)

    def forward(self, x: Tensor) -> Tensor:
        x = self.conv_pre(self.padding_reflect(x))
        x = self.res1(x)
        x = self.res2(x)
        return self.conv_post(self.padding_reflect(x))


class _AffinePredictBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.padding_reflect = nn.ReflectionPad2d(1)
        self.conv_pre = nn.Conv2d(1, 16, 3)
        self.res1 = _TransformResBlock()
        self.res2 = _TransformResBlock()
        self.conv_post = nn.Conv2d(16, 1, 3)
        self.conv_logscale_for_affine = nn.Conv2d(16, 1, 3)
        nn.init.zeros_(self.conv_logscale_for_affine.weight)
        nn.init.zeros_(self.conv_logscale_for_affine.bias)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        x = self.conv_pre(self.padding_reflect(x))
        x = self.res1(x)
        x = self.res2(x)
        shift = self.conv_post(self.padding_reflect(x))
        log_scale = self.conv_logscale_for_affine(self.padding_reflect(x))
        return shift, torch.exp(log_scale / 255.0)


def _fixed_skip_weight(values: tuple[float, float, float]) -> nn.Parameter:
    return nn.Parameter(
        torch.tensor(values, dtype=torch.float32).view(1, 1, 3, 1),
        requires_grad=False,
    )


class _AdditiveLifting97(nn.Module):
    def __init__(self, trainable_set: bool) -> None:
        super().__init__()
        self.leran_wavelet_rate = 0.1 if trainable_set else 0.0
        self.skip1 = nn.Conv2d(1, 1, (3, 1), bias=False)
        self.skip1.weight = _fixed_skip_weight(
            (0.0, _LIFTING_COEFFICIENTS[0], _LIFTING_COEFFICIENTS[0])
        )
        self.p_block1 = _AdditivePredictBlock()
        self.skip2 = nn.Conv2d(1, 1, (3, 1), bias=False)
        self.skip2.weight = _fixed_skip_weight(
            (_LIFTING_COEFFICIENTS[1], _LIFTING_COEFFICIENTS[1], 0.0)
        )
        self.p_block2 = _AdditivePredictBlock()
        self.skip3 = nn.Conv2d(1, 1, (3, 1), bias=False)
        self.skip3.weight = _fixed_skip_weight(
            (0.0, _LIFTING_COEFFICIENTS[2], _LIFTING_COEFFICIENTS[2])
        )
        self.p_block3 = _AdditivePredictBlock()
        self.skip4 = nn.Conv2d(1, 1, (3, 1), bias=False)
        self.skip4.weight = _fixed_skip_weight(
            (_LIFTING_COEFFICIENTS[3], _LIFTING_COEFFICIENTS[3], 0.0)
        )
        self.p_block4 = _AdditivePredictBlock()
        self.n_h = 0.0
        self.n_l = 0.0

    def forward_trans(self, low: Tensor, high: Tensor) -> tuple[Tensor, Tensor]:
        paddings = (0, 0, 1, 1)
        skip1 = self.skip1(F.pad(low, paddings, "reflect"))
        high = high + skip1 + self.p_block1(skip1) * self.leran_wavelet_rate
        skip2 = self.skip2(F.pad(high, paddings, "reflect"))
        low = low + skip2 + self.p_block2(skip2) * self.leran_wavelet_rate
        skip3 = self.skip3(F.pad(low, paddings, "reflect"))
        high = high + skip3 + self.p_block3(skip3) * self.leran_wavelet_rate
        skip4 = self.skip4(F.pad(high, paddings, "reflect"))
        low = low + skip4 + self.p_block4(skip4) * self.leran_wavelet_rate
        high = high * (_LIFTING_COEFFICIENTS[4] + self.n_h * self.leran_wavelet_rate)
        low = low * (_LIFTING_COEFFICIENTS[5] + self.n_l * self.leran_wavelet_rate)
        return low, high

    def inverse_trans(self, low: Tensor, high: Tensor) -> tuple[Tensor, Tensor]:
        paddings = (0, 0, 1, 1)
        high = high / (_LIFTING_COEFFICIENTS[4] + self.n_h * self.leran_wavelet_rate)
        low = low / (_LIFTING_COEFFICIENTS[5] + self.n_l * self.leran_wavelet_rate)
        skip4 = self.skip4(F.pad(high, paddings, "reflect"))
        low = low - skip4 - self.p_block4(skip4) * self.leran_wavelet_rate
        skip3 = self.skip3(F.pad(low, paddings, "reflect"))
        high = high - skip3 - self.p_block3(skip3) * self.leran_wavelet_rate
        skip2 = self.skip2(F.pad(high, paddings, "reflect"))
        low = low - skip2 - self.p_block2(skip2) * self.leran_wavelet_rate
        skip1 = self.skip1(F.pad(low, paddings, "reflect"))
        high = high - skip1 - self.p_block1(skip1) * self.leran_wavelet_rate
        return low, high


class _AffineLifting97(nn.Module):
    def __init__(self, trainable_set: bool) -> None:
        super().__init__()
        self.leran_wavelet_rate = 0.1 if trainable_set else 0.0
        self.skip1 = nn.Conv2d(1, 1, (3, 1), bias=False)
        self.skip1.weight = _fixed_skip_weight(
            (0.0, _LIFTING_COEFFICIENTS[0], _LIFTING_COEFFICIENTS[0])
        )
        self.p_block1 = _AffinePredictBlock()
        self.skip2 = nn.Conv2d(1, 1, (3, 1), bias=False)
        self.skip2.weight = _fixed_skip_weight(
            (_LIFTING_COEFFICIENTS[1], _LIFTING_COEFFICIENTS[1], 0.0)
        )
        self.p_block2 = _AffinePredictBlock()
        self.skip3 = nn.Conv2d(1, 1, (3, 1), bias=False)
        self.skip3.weight = _fixed_skip_weight(
            (0.0, _LIFTING_COEFFICIENTS[2], _LIFTING_COEFFICIENTS[2])
        )
        self.p_block3 = _AffinePredictBlock()
        self.skip4 = nn.Conv2d(1, 1, (3, 1), bias=False)
        self.skip4.weight = _fixed_skip_weight(
            (_LIFTING_COEFFICIENTS[3], _LIFTING_COEFFICIENTS[3], 0.0)
        )
        self.p_block4 = _AffinePredictBlock()
        self.n_h = 0.0
        self.n_l = 0.0

    def forward_trans(self, low: Tensor, high: Tensor) -> tuple[Tensor, Tensor]:
        paddings = (0, 0, 1, 1)
        skip1 = self.skip1(F.pad(low, paddings, "reflect"))
        low_net, affine_scale = self.p_block1(skip1)
        high = (high + skip1 + low_net * self.leran_wavelet_rate) * affine_scale
        skip2 = self.skip2(F.pad(high, paddings, "reflect"))
        high_net, affine_scale = self.p_block2(skip2)
        low = (low + skip2 + high_net * self.leran_wavelet_rate) * affine_scale
        skip3 = self.skip3(F.pad(low, paddings, "reflect"))
        low_net, affine_scale = self.p_block3(skip3)
        high = (high + skip3 + low_net * self.leran_wavelet_rate) * affine_scale
        skip4 = self.skip4(F.pad(high, paddings, "reflect"))
        high_net, affine_scale = self.p_block4(skip4)
        low = (low + skip4 + high_net * self.leran_wavelet_rate) * affine_scale
        high = high * (_LIFTING_COEFFICIENTS[4] + self.n_h * self.leran_wavelet_rate)
        low = low * (_LIFTING_COEFFICIENTS[5] + self.n_l * self.leran_wavelet_rate)
        return low, high

    def inverse_trans(self, low: Tensor, high: Tensor) -> tuple[Tensor, Tensor]:
        paddings = (0, 0, 1, 1)
        high = high / (_LIFTING_COEFFICIENTS[4] + self.n_h * self.leran_wavelet_rate)
        low = low / (_LIFTING_COEFFICIENTS[5] + self.n_l * self.leran_wavelet_rate)
        skip4 = self.skip4(F.pad(high, paddings, "reflect"))
        high_net, affine_scale = self.p_block4(skip4)
        low = low / affine_scale - skip4 - high_net * self.leran_wavelet_rate
        skip3 = self.skip3(F.pad(low, paddings, "reflect"))
        low_net, affine_scale = self.p_block3(skip3)
        high = high / affine_scale - skip3 - low_net * self.leran_wavelet_rate
        skip2 = self.skip2(F.pad(high, paddings, "reflect"))
        high_net, affine_scale = self.p_block2(skip2)
        low = low / affine_scale - skip2 - high_net * self.leran_wavelet_rate
        skip1 = self.skip1(F.pad(low, paddings, "reflect"))
        low_net, affine_scale = self.p_block1(skip1)
        high = high / affine_scale - skip1 - low_net * self.leran_wavelet_rate
        return low, high


class _AdditiveWavelet(nn.Module):
    def __init__(self, trainable_set: bool) -> None:
        super().__init__()
        self.lifting = _AdditiveLifting97(trainable_set)

    def forward_trans(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        low, high = self.lifting.forward_trans(x[:, :, 0::2, :], x[:, :, 1::2, :])
        low = low.permute(0, 1, 3, 2)
        ll, hl = self.lifting.forward_trans(low[:, :, 0::2, :], low[:, :, 1::2, :])
        ll = ll.permute(0, 1, 3, 2)
        hl = hl.permute(0, 1, 3, 2)
        high = high.permute(0, 1, 3, 2)
        lh, hh = self.lifting.forward_trans(high[:, :, 0::2, :], high[:, :, 1::2, :])
        return ll, hl, lh.permute(0, 1, 3, 2), hh.permute(0, 1, 3, 2)

    def inverse_trans(self, ll: Tensor, hl: Tensor, lh: Tensor, hh: Tensor) -> Tensor:
        lh = lh.permute(0, 1, 3, 2)
        hh = hh.permute(0, 1, 3, 2)
        lh, hh = self.lifting.inverse_trans(lh, hh)
        high = torch.empty(
            lh.size(0),
            lh.size(1),
            lh.size(2) + hh.size(2),
            lh.size(3),
            device=lh.device,
        )
        high[:, :, 0::2, :] = lh
        high[:, :, 1::2, :] = hh
        high = high.permute(0, 1, 3, 2)
        ll = ll.permute(0, 1, 3, 2)
        hl = hl.permute(0, 1, 3, 2)
        ll, hl = self.lifting.inverse_trans(ll, hl)
        low = torch.empty(
            ll.size(0),
            ll.size(1),
            ll.size(2) + hl.size(2),
            ll.size(3),
            device=ll.device,
        )
        low[:, :, 0::2, :] = ll
        low[:, :, 1::2, :] = hl
        low = low.permute(0, 1, 3, 2)
        low, high = self.lifting.inverse_trans(low, high)
        x = torch.empty(
            low.size(0),
            low.size(1),
            low.size(2) + high.size(2),
            low.size(3),
            device=low.device,
        )
        x[:, :, 0::2, :] = low
        x[:, :, 1::2, :] = high
        return x


class _AffineWavelet(nn.Module):
    def __init__(self, trainable_set: bool) -> None:
        super().__init__()
        self.lifting0 = _AffineLifting97(trainable_set)
        self.lifting1 = _AffineLifting97(trainable_set)
        self.lifting2 = _AffineLifting97(trainable_set)

    def forward_trans(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        low, high = self.lifting0.forward_trans(x[:, :, 0::2, :], x[:, :, 1::2, :])
        low = low.permute(0, 1, 3, 2)
        ll, hl = self.lifting1.forward_trans(low[:, :, 0::2, :], low[:, :, 1::2, :])
        ll = ll.permute(0, 1, 3, 2)
        hl = hl.permute(0, 1, 3, 2)
        high = high.permute(0, 1, 3, 2)
        lh, hh = self.lifting2.forward_trans(high[:, :, 0::2, :], high[:, :, 1::2, :])
        return ll, hl, lh.permute(0, 1, 3, 2), hh.permute(0, 1, 3, 2)

    def inverse_trans(self, ll: Tensor, hl: Tensor, lh: Tensor, hh: Tensor) -> Tensor:
        lh = lh.permute(0, 1, 3, 2)
        hh = hh.permute(0, 1, 3, 2)
        lh, hh = self.lifting2.inverse_trans(lh, hh)
        high = torch.empty(
            lh.size(0),
            lh.size(1),
            lh.size(2) + hh.size(2),
            lh.size(3),
            device=lh.device,
        )
        high[:, :, 0::2, :] = lh
        high[:, :, 1::2, :] = hh
        high = high.permute(0, 1, 3, 2)
        ll = ll.permute(0, 1, 3, 2)
        hl = hl.permute(0, 1, 3, 2)
        ll, hl = self.lifting1.inverse_trans(ll, hl)
        low = torch.empty(
            ll.size(0),
            ll.size(1),
            ll.size(2) + hl.size(2),
            ll.size(3),
            device=ll.device,
        )
        low[:, :, 0::2, :] = ll
        low[:, :, 1::2, :] = hl
        low = low.permute(0, 1, 3, 2)
        low, high = self.lifting0.inverse_trans(low, high)
        x = torch.empty(
            low.size(0),
            low.size(1),
            low.size(2) + high.size(2),
            low.size(3),
            device=low.device,
        )
        x[:, :, 0::2, :] = low
        x[:, :, 1::2, :] = high
        return x


class _ScaleNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.internal_channel = 16
        self.relu = nn.ReLU()
        self.conv1 = nn.Conv2d(1, 16, 3, padding=1)
        self.conv2 = nn.Conv2d(16, 16, 3, padding=1)
        self.conv3 = nn.Conv2d(16, 16, 3, padding=1)
        self.conv4 = nn.Conv2d(16, 1, 3, padding=1)

    def forward(self) -> Tensor:
        zero = self.conv1.weight.new_zeros((1, 1, 1, 1))
        zero = self.relu(self.conv1(zero))
        zero = self.relu(self.conv2(zero))
        zero = self.relu(self.conv3(zero))
        return self.conv4(zero)


class _MaskedConv2d(nn.Conv2d):
    def __init__(self, mask_type: str, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if mask_type not in {"A", "B"}:
            raise ValueError(f"Unsupported iWave mask type: {mask_type!r}")
        self.register_buffer("mask", torch.ones_like(self.weight))
        _, _, height, width = self.weight.shape
        self.mask[:, :, height // 2, width // 2 + (mask_type == "B") :] = 0
        self.mask[:, :, height // 2 + 1 :] = 0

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


class _MaskedResidualBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = _MaskedConv2d("B", channels, channels, 3)
        self.conv2 = _MaskedConv2d("B", channels, channels, 3)
        self.relu = nn.ReLU(inplace=False)

    def forward(self, x: Tensor) -> Tensor:
        residual = self.relu(self.conv1(x))
        residual = self.conv2(residual)
        return residual + x[:, :, 2:-2, 2:-2]


class _ContextResidualBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3)
        self.conv2 = nn.Conv2d(channels, channels, 3)
        self.relu = nn.ReLU(inplace=False)

    def forward(self, x: Tensor) -> Tensor:
        residual = self.relu(self.conv1(x))
        residual = self.conv2(residual)
        return residual + x[:, :, 2:-2, 2:-2]


class _MixtureLikelihood(nn.Module):
    def forward(self, labels: Tensor, parameters: Tensor) -> Tensor:
        channel_count = parameters.size(1)
        if channel_count % 3:
            raise ValueError("iWave entropy parameters must be divisible by three.")
        mixture_count = channel_count // 3
        parameters_by_channel = parameters.chunk(channel_count, dim=1)
        weights = F.softmax(
            torch.cat(parameters_by_channel[2 * mixture_count :], dim=1), dim=1
        )
        likelihood = torch.zeros_like(labels)
        for index in range(mixture_count):
            mean = parameters_by_channel[index]
            scale = parameters_by_channel[index + mixture_count].abs().clamp_min(1e-6)
            distribution = torch.distributions.Normal(mean, scale)
            mass = (
                distribution.cdf(labels + 0.5) - distribution.cdf(labels - 0.5)
            ).abs()
            likelihood = likelihood + weights[:, index : index + 1] * mass
        return likelihood


class _PixelCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.internal_channel = 128
        self.num_params = 9
        self.relu = nn.ReLU(inplace=False)
        self.padding_constant = nn.ConstantPad2d(6, 0)
        self.conv_pre = _MaskedConv2d("A", 1, self.internal_channel, 3)
        self.res1 = _MaskedResidualBlock(self.internal_channel)
        self.res2 = _MaskedResidualBlock(self.internal_channel)
        self.conv_post = _MaskedConv2d(
            "B", self.internal_channel, self.internal_channel, 3
        )
        self.infer = nn.Sequential(
            nn.Conv2d(self.internal_channel, self.internal_channel, 1),
            nn.ReLU(inplace=False),
            nn.Conv2d(self.internal_channel, self.internal_channel, 1),
            nn.ReLU(inplace=False),
            nn.Conv2d(self.internal_channel, self.num_params, 1),
        )
        self.gaussin_entropy_func = _MixtureLikelihood()

    def forward(self, x: Tensor, range_low_bound: int, range_high_bound: int) -> Tensor:
        labels = torch.arange(
            range_low_bound,
            range_high_bound + 1,
            dtype=x.dtype,
            device=x.device,
        ).view(1, 1, 1, -1)
        x = self.conv_pre(x)
        skip = x
        x = self.res1(x)
        x = self.res2(x)
        x = skip[:, :, 4:-4, 4:-4] + x
        x = self.relu(self.conv_post(x))
        parameters = self.infer(x).repeat(1, 1, 1, labels.size(-1))
        likelihood = self.gaussin_entropy_func(labels, parameters) + 1e-5
        return likelihood.squeeze(1).squeeze(1)


class _ContextPixelCNN(nn.Module):
    def __init__(self, context_channels: int) -> None:
        super().__init__()
        self.internal_channel = 128
        self.num_params = 9
        self.relu = nn.ReLU(inplace=False)
        self.conv_pre = _MaskedConv2d("A", 1, self.internal_channel, 3)
        self.res1 = _MaskedResidualBlock(self.internal_channel)
        self.res2 = _MaskedResidualBlock(self.internal_channel)
        self.conv_post = _MaskedConv2d(
            "B", self.internal_channel, self.internal_channel, 3
        )
        self.padding_reflect = nn.ReflectionPad2d(6)
        self.padding_constant = nn.ConstantPad2d(6, 0)
        self.conv_pre_c = nn.Conv2d(context_channels, self.internal_channel, 3)
        self.res1_c = _ContextResidualBlock(self.internal_channel)
        self.res2_c = _ContextResidualBlock(self.internal_channel)
        self.infer = nn.Sequential(
            nn.Conv2d(self.internal_channel, self.internal_channel, 1),
            nn.ReLU(inplace=False),
            nn.Conv2d(self.internal_channel, self.internal_channel, 1),
            nn.ReLU(inplace=False),
            nn.Conv2d(self.internal_channel, self.num_params, 1),
        )
        self.gaussin_entropy_func = _MixtureLikelihood()

    def forward(
        self, x: Tensor, context: Tensor, range_low_bound: int, range_high_bound: int
    ) -> Tensor:
        labels = torch.arange(
            range_low_bound,
            range_high_bound + 1,
            dtype=x.dtype,
            device=x.device,
        ).view(1, 1, 1, -1)
        x = self.conv_pre(x)
        skip = x
        context = self.conv_pre_c(context)
        x = x + context
        x = self.res1(x)
        context = self.res1_c(context)
        x = x + context
        x = self.res2(x)
        context = self.res2_c(context)
        x = x + context
        x = skip[:, :, 4:-4, 4:-4] + x
        x = self.relu(self.conv_post(x))
        parameters = self.infer(x).repeat(1, 1, 1, labels.size(-1))
        likelihood = self.gaussin_entropy_func(labels, parameters) + 1e-5
        return likelihood.squeeze(1).squeeze(1)


class _MeanShift(nn.Conv2d):
    def __init__(
        self,
        rgb_range: float,
        rgb_mean: tuple[float, float, float],
        rgb_std: tuple[float, float, float],
        sign: int = -1,
    ) -> None:
        super().__init__(3, 3, kernel_size=1)
        standard_deviation = torch.tensor(rgb_std)
        self.weight.data = torch.eye(3).view(3, 3, 1, 1)
        self.weight.data.div_(standard_deviation.view(3, 1, 1, 1))
        self.bias.data = sign * rgb_range * torch.tensor(rgb_mean)
        self.bias.data.div_(standard_deviation)
        self.requires_grad_(False)


def _default_conv(in_channels: int, out_channels: int, kernel_size: int) -> nn.Conv2d:
    return nn.Conv2d(in_channels, out_channels, kernel_size, padding=kernel_size // 2)


class _ChannelAttention(nn.Module):
    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv_du = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: Tensor) -> Tensor:
        return x * self.conv_du(self.avg_pool(x))


class _ResidualChannelAttentionBlock(nn.Module):
    def __init__(self, features: int) -> None:
        super().__init__()
        self.body = nn.Sequential(
            _default_conv(features, features, 3),
            nn.ReLU(inplace=True),
            _default_conv(features, features, 3),
            _ChannelAttention(features),
        )
        self.res_scale = 1

    def forward(self, x: Tensor) -> Tensor:
        return x + self.body(x)


class _ResidualGroup(nn.Module):
    def __init__(self, features: int, blocks: int) -> None:
        super().__init__()
        self.body = nn.Sequential(
            *[_ResidualChannelAttentionBlock(features) for _ in range(blocks)],
            _default_conv(features, features, 3),
        )

    def forward(self, x: Tensor) -> Tensor:
        return x + self.body(x)


class _RCAN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        rgb_mean = (0.4488, 0.4371, 0.4040)
        rgb_std = (1.0, 1.0, 1.0)
        self.sub_mean = _MeanShift(255, rgb_mean, rgb_std)
        self.head = nn.Sequential(_default_conv(3, 32, 3))
        self.body = nn.Sequential(
            *[_ResidualGroup(32, 10) for _ in range(10)],
            _default_conv(32, 32, 3),
        )
        self.add_mean = _MeanShift(255, rgb_mean, rgb_std, 1)
        self.tail_ = nn.Sequential(_default_conv(32, 3, 3))

    def forward(self, x: Tensor) -> Tensor:
        x = self.sub_mean(x)
        residual_input = x
        x = self.head(x)
        x = x + self.body(x)
        return self.add_mean(self.tail_(x) + residual_input)


class _IWaveAnalysis(NamedTuple):
    ll: Tensor
    hl: list[Tensor]
    lh: list[Tensor]
    hh: list[Tensor]
    scale: Tensor
    original_size: tuple[int, int]


class IWaveMSE(nn.Module):
    """iWave MSE closure with direct raw state-dict compatibility.

    ``affine=False`` is the q0–q2 architecture; ``affine=True`` is q3–q12.
    They intentionally stay distinct model variants because their wavelet
    module topology and published state dictionaries differ.
    """

    def __init__(
        self,
        initial_scale: float,
        affine: bool,
        model_qp: int = 0,
        qp_scales: Sequence[float] | None = None,
    ) -> None:
        super().__init__()
        self.initial_scale = float(initial_scale)
        self.affine = bool(affine)
        if not 0 <= model_qp <= 12:
            raise ValueError("iWave MSE model_qp must be in [0, 12].")
        self.model_qp = int(model_qp)
        self.qp_scales = tuple(
            float(value) for value in (qp_scales or (initial_scale,))
        )
        if not self.qp_scales or any(value <= 0 for value in self.qp_scales):
            raise ValueError("iWave qp_scales must contain positive values.")
        self._runtime = {"qp_shift": 0}
        self.scale_net = _ScaleNet()
        if self.affine:
            self.wavelet_transform: nn.Module | nn.ModuleList = nn.ModuleList(
                _AffineWavelet(True) for _ in range(4)
            )
        else:
            self.wavelet_transform = _AdditiveWavelet(True)
        self.coding_LL = _PixelCNN()
        self.coding_HL_list = nn.ModuleList(_ContextPixelCNN(1) for _ in range(4))
        self.coding_LH_list = nn.ModuleList(_ContextPixelCNN(2) for _ in range(4))
        self.coding_HH_list = nn.ModuleList(_ContextPixelCNN(3) for _ in range(4))
        self.post = _RCAN()

    def configure_runtime(self, runtime: dict[str, int]) -> None:
        """Select one source-declared qp-shift without changing raw state."""

        unknown = set(runtime).difference({"qp_shift"})
        if unknown:
            raise ValueError(f"Unsupported iWave runtime keys: {sorted(unknown)}")
        shift = runtime.get("qp_shift", 0)
        if isinstance(shift, bool) or not isinstance(shift, int):
            raise TypeError("iWave runtime.qp_shift must be an integer.")
        if not 0 <= shift < len(self.qp_scales):
            raise ValueError(
                f"iWave runtime.qp_shift must be in [0, {len(self.qp_scales) - 1}], "
                f"got {shift}."
            )
        self._runtime = {"qp_shift": shift}

    @property
    def active_initial_scale(self) -> float:
        return self.qp_scales[self._runtime["qp_shift"]]

    def update(self, force: bool = False) -> bool:
        """Match Extend's preparation contract without inventing static CDF state.

        iWave derives its integer frequency table from the current image and
        PixelCNN probabilities while encoding.  There are therefore no
        CompressAI entropy buffers to update or serialize.
        """

        return False

    def _wavelet(self, level: int) -> _AdditiveWavelet | _AffineWavelet:
        if self.affine:
            assert isinstance(self.wavelet_transform, nn.ModuleList)
            wavelet = self.wavelet_transform[level]
            assert isinstance(wavelet, _AffineWavelet)
            return wavelet
        assert isinstance(self.wavelet_transform, _AdditiveWavelet)
        return self.wavelet_transform

    @staticmethod
    def _rgb_to_yuv(x: Tensor) -> Tensor:
        red, green, blue = x[:, 0:1], x[:, 1:2], x[:, 2:3]
        luma = red * 0.299 + green * 0.587 + blue * 0.114
        chroma_u = red * -0.169 + green * -0.331 + blue * 0.499 + 128.0
        chroma_v = red * 0.499 + green * -0.418 + blue * -0.0813 + 128.0
        return torch.cat((luma, chroma_u, chroma_v), dim=1)

    @staticmethod
    def _yuv_to_rgb(x: Tensor) -> Tensor:
        luma, chroma_u, chroma_v = x[:, 0:1], x[:, 1:2] - 128.0, x[:, 2:3] - 128.0
        red = luma + chroma_v * 1.402
        green = luma + chroma_u * -0.344 + chroma_v * -0.714
        blue = luma + chroma_u * 1.772
        return torch.cat((red, green, blue), dim=1)

    @staticmethod
    def _pad_to_sixteen(x: Tensor) -> tuple[Tensor, tuple[int, int]]:
        height, width = (int(value) for value in x.shape[-2:])
        padding = ((16 - height % 16) % 16, (16 - width % 16) % 16)
        return F.pad(x, (0, padding[1], 0, padding[0]), "replicate"), (height, width)

    def analysis(self, x: Tensor) -> _IWaveAnalysis:
        if x.ndim != 4 or x.size(0) != 1 or x.size(1) != 3:
            raise ValueError("iWave MSE expects one RGB image with shape [1, 3, H, W].")
        x, original_size = self._pad_to_sixteen(x * 255.0)
        if min(x.shape[-2:]) < 32:
            raise ValueError(
                "iWave MSE requires a padded height and width of at least 32; "
                "the reference four-level lifting transform uses reflection padding."
            )
        yuv = self._rgb_to_yuv(x).permute(1, 0, 2, 3)
        scale = self.scale_net() + self.active_initial_scale
        ll = yuv
        hl_list: list[Tensor] = []
        lh_list: list[Tensor] = []
        hh_list: list[Tensor] = []
        for level in range(4):
            ll, hl, lh, hh = self._wavelet(level).forward_trans(ll)
            hl_list.append(torch.round(hl / scale))
            lh_list.append(torch.round(lh / scale))
            hh_list.append(torch.round(hh / scale))
        return _IWaveAnalysis(
            torch.round(ll / scale),
            hl_list,
            lh_list,
            hh_list,
            scale,
            original_size,
        )

    @staticmethod
    def _write_binary(encoder: ArithmeticEncoder, value: int, bits: int) -> None:
        if not 0 <= value < 1 << bits:
            raise ValueError(f"iWave {bits}-bit header value is out of range: {value}.")
        frequencies = SimpleFrequencyTable((1, 1))
        for shift in range(bits - 1, -1, -1):
            encoder.write(frequencies, (value >> shift) & 1)

    @staticmethod
    def _read_binary(decoder: ArithmeticDecoder, bits: int) -> int:
        frequencies = SimpleFrequencyTable((1, 1))
        value = 0
        for _ in range(bits):
            value = (value << 1) | decoder.read(frequencies)
        return value

    @staticmethod
    def _uniform_frequencies(symbol_limit: int) -> SimpleFrequencyTable:
        return SimpleFrequencyTable((1,) * symbol_limit)

    @staticmethod
    def _coefficient_bounds(
        analysis: _IWaveAnalysis,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        minimum = np.empty((3, 13), dtype=np.int64)
        maximum = np.empty((3, 13), dtype=np.int64)
        values = ((analysis.ll, 0),)
        values += tuple((analysis.hl[level], 3 * level + 1) for level in range(4))
        values += tuple((analysis.lh[level], 3 * level + 2) for level in range(4))
        values += tuple((analysis.hh[level], 3 * level + 3) for level in range(4))
        for coefficient, index in values:
            for channel in range(3):
                minimum[channel, index] = int(coefficient[channel, 0].min().item())
                maximum[channel, index] = int(coefficient[channel, 0].max().item())
        low_bound = minimum.min(axis=0)
        return minimum, maximum, minimum - low_bound, maximum - low_bound

    @staticmethod
    def _patchify(x: Tensor, height: int, width: int, stride: int) -> Tensor:
        patches = []
        for row in range(0, x.size(2), stride):
            for column in range(0, x.size(3), stride):
                patch = x[:, :, row : row + height, column : column + width]
                if patch.shape[-2:] != (height, width):
                    raise RuntimeError(
                        "iWave patch grid did not cover a padded subband."
                    )
                patches.append(patch)
        return torch.cat(patches, dim=0)

    @staticmethod
    def _unpatchify(x: Tensor, height: int, width: int) -> Tensor:
        patch_height, patch_width = x.shape[-2:]
        if height % patch_height or width % patch_width:
            raise RuntimeError("iWave patch layout is not divisible by its code block.")
        output = torch.empty((3, 1, height, width), device=x.device, dtype=x.dtype)
        index = 0
        for row in range(height // patch_height):
            for column in range(width // patch_width):
                output[
                    :,
                    :,
                    row * patch_height : (row + 1) * patch_height,
                    column * patch_width : (column + 1) * patch_width,
                ] = x[index * 3 : (index + 1) * 3]
                index += 1
        return output

    @staticmethod
    def _subband_padding(height: int, width: int) -> tuple[int, int]:
        block = 64
        return ((block - height % block) % block, (block - width % block) % block)

    @classmethod
    def _subband_patches(cls, coefficients: Tensor, padding: tuple[int, int]) -> Tensor:
        padded = F.pad(coefficients, (0, padding[1], 0, padding[0]), "constant")
        patches = cls._patchify(padded, 64, 64, 64)
        return F.pad(patches, (6, 6, 6, 6), "constant")

    @classmethod
    def _context_patches(cls, context: Tensor, padding: tuple[int, int]) -> Tensor:
        if padding[1] >= context.size(3) or padding[0] >= context.size(2):
            padded = F.pad(context, (0, padding[1], 0, padding[0]), "constant")
        else:
            padded = F.pad(context, (0, padding[1], 0, padding[0]), "reflect")
        padded = F.pad(padded, (6, 6, 6, 6), "reflect")
        patches = []
        for row in range(0, padded.size(2) - 12, 64):
            for column in range(0, padded.size(3) - 12, 64):
                patches.append(padded[:, :, row : row + 76, column : column + 76])
        return torch.cat(patches, dim=0)

    @staticmethod
    def _coefficient_id(
        sample_index: int, row: int, column: int, padded_width: int
    ) -> int:
        horizontal_blocks = padded_width // 64
        patch_index = sample_index // 3
        return (
            (patch_index // horizontal_blocks) * horizontal_blocks * 64 * 64
            + row * padded_width
            + (patch_index % horizontal_blocks) * 64
            + column
        )

    @staticmethod
    def _masked_patch(patches: Tensor, row: int, column: int) -> Tensor:
        current = patches[:, :, row : row + 13, column : column + 13].clone()
        current[:, :, 7:, :] = 0.0
        current[:, :, 6, 6:] = 0.0
        return current

    @staticmethod
    def _quantized_probability_rows(probabilities: Tensor) -> np.ndarray:
        return (probabilities.detach().cpu().numpy() * 1_000_000).astype(np.int64)

    @staticmethod
    def _estimated_symbol_bits(table: SimpleFrequencyTable, symbol: int) -> float:
        return -math.log2(table.get(symbol) / table.get_total())

    def _encode_subband(
        self,
        coefficients: Tensor,
        entropy_model: _PixelCNN | _ContextPixelCNN,
        context: Tensor | None,
        low_bound: int,
        high_bound: int,
        minimum: np.ndarray,
        shift_minimum: np.ndarray,
        shift_maximum: np.ndarray,
        subband_index: int,
        encoder: ArithmeticEncoder | None,
    ) -> float:
        height, width = (int(value) for value in coefficients.shape[-2:])
        padding = self._subband_padding(height, width)
        padded_width = width + padding[1]
        patches = self._subband_patches(coefficients, padding)
        context_patches = (
            None if context is None else self._context_patches(context, padding)
        )
        estimated_bits = 0.0
        coded_coefficients = 0
        for row in range(64):
            for column in range(64):
                current = self._masked_patch(patches, row, column)
                if context_patches is None:
                    probabilities = entropy_model(current, low_bound, high_bound)
                else:
                    probabilities = entropy_model(
                        current,
                        context_patches[:, :, row : row + 13, column : column + 13],
                        low_bound,
                        high_bound,
                    )
                probability_rows = self._quantized_probability_rows(probabilities)
                for sample_index, probability_row in enumerate(probability_rows):
                    coefficient_id = self._coefficient_id(
                        sample_index, row, column, padded_width
                    )
                    if (
                        coefficient_id % padded_width >= width
                        or coefficient_id // padded_width >= height
                    ):
                        continue
                    channel = sample_index % 3
                    lower_shift = int(shift_minimum[channel, subband_index])
                    upper_shift = int(shift_maximum[channel, subband_index])
                    if lower_shift < upper_shift:
                        table = SimpleFrequencyTable(
                            probability_row[lower_shift : upper_shift + 1]
                        )
                        symbol = int(
                            patches[sample_index, 0, row + 6, column + 6].item()
                        )
                        symbol -= int(minimum[channel, subband_index])
                        if not 0 <= symbol < table.get_symbol_limit():
                            raise RuntimeError(
                                "iWave coefficient is outside its header bounds."
                            )
                        if encoder is not None:
                            encoder.write(table, symbol)
                        estimated_bits += self._estimated_symbol_bits(table, symbol)
                    coded_coefficients += 1
        if coded_coefficients != height * width * 3:
            raise RuntimeError("iWave encoder did not visit every subband coefficient.")
        return estimated_bits

    def _decode_subband(
        self,
        *,
        height: int,
        width: int,
        entropy_model: _PixelCNN | _ContextPixelCNN,
        context: Tensor | None,
        low_bound: int,
        high_bound: int,
        minimum: np.ndarray,
        shift_minimum: np.ndarray,
        shift_maximum: np.ndarray,
        subband_index: int,
        decoder: ArithmeticDecoder,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tensor:
        padding = self._subband_padding(height, width)
        padded_width = width + padding[1]
        coefficients = torch.zeros((3, 1, height, width), device=device, dtype=dtype)
        patches = self._subband_patches(coefficients, padding)
        context_patches = (
            None if context is None else self._context_patches(context, padding)
        )
        coded_coefficients = 0
        for row in range(64):
            for column in range(64):
                current = patches[:, :, row : row + 13, column : column + 13]
                if context_patches is None:
                    probabilities = entropy_model(current, low_bound, high_bound)
                else:
                    probabilities = entropy_model(
                        current,
                        context_patches[:, :, row : row + 13, column : column + 13],
                        low_bound,
                        high_bound,
                    )
                probability_rows = self._quantized_probability_rows(probabilities)
                values: list[int] = []
                for sample_index, probability_row in enumerate(probability_rows):
                    coefficient_id = self._coefficient_id(
                        sample_index, row, column, padded_width
                    )
                    if (
                        coefficient_id % padded_width >= width
                        or coefficient_id // padded_width >= height
                    ):
                        values.append(0)
                        continue
                    channel = sample_index % 3
                    lower_shift = int(shift_minimum[channel, subband_index])
                    upper_shift = int(shift_maximum[channel, subband_index])
                    if lower_shift < upper_shift:
                        table = SimpleFrequencyTable(
                            probability_row[lower_shift : upper_shift + 1]
                        )
                        value = decoder.read(table) + int(
                            minimum[channel, subband_index]
                        )
                    else:
                        value = int(minimum[channel, subband_index])
                    values.append(value)
                    coded_coefficients += 1
                patches[:, 0, row + 6, column + 6] = torch.tensor(
                    values, device=device, dtype=dtype
                )
        if coded_coefficients != height * width * 3:
            raise RuntimeError("iWave decoder did not visit every subband coefficient.")
        padded_height = height + padding[0]
        decoded = self._unpatchify(
            patches[:, :, 6:-6, 6:-6], padded_height, padded_width
        )
        return decoded[:, :, :height, :width]

    def _scale_for_shift(self, shift: int) -> Tensor:
        if not 0 <= shift < len(self.qp_scales):
            raise ValueError(f"iWave stream has unsupported qp shift: {shift}.")
        return self.scale_net() + self.qp_scales[shift]

    def _write_header(
        self,
        encoder: ArithmeticEncoder,
        *,
        original_size: tuple[int, int],
        minimum: np.ndarray,
        maximum: np.ndarray,
    ) -> None:
        encoder.write(self._uniform_frequencies(2), 0)  # isLossless
        encoder.write(self._uniform_frequencies(32), self.model_qp)
        encoder.write(self._uniform_frequencies(8), self._runtime["qp_shift"])
        encoder.write(self._uniform_frequencies(2), 0)  # isPostGAN
        self._write_binary(encoder, original_size[0], 15)
        self._write_binary(encoder, original_size[1], 15)
        for channel in range(3):
            for subband in range(13):
                self._write_binary(encoder, int(minimum[channel, subband]) + 6016, 15)
                self._write_binary(encoder, int(maximum[channel, subband]) + 6016, 15)

    def _read_header(
        self, decoder: ArithmeticDecoder
    ) -> tuple[int, int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if decoder.read(self._uniform_frequencies(2)) != 0:
            raise ValueError("iWave container is lossless, not an MSE lossy stream.")
        model_qp = decoder.read(self._uniform_frequencies(32))
        if model_qp != self.model_qp:
            raise ValueError(
                f"iWave container model_qp={model_qp} cannot be decoded by "
                f"model_qp={self.model_qp}."
            )
        qp_shift = decoder.read(self._uniform_frequencies(8))
        if not 0 <= qp_shift < len(self.qp_scales):
            raise ValueError(f"iWave container has unsupported qp_shift={qp_shift}.")
        if decoder.read(self._uniform_frequencies(2)) != 0:
            raise ValueError("iWave MSE container unexpectedly requests PostGAN.")
        height = self._read_binary(decoder, 15)
        width = self._read_binary(decoder, 15)
        if height < 1 or width < 1:
            raise ValueError("iWave container has an invalid image size.")
        minimum = np.empty((3, 13), dtype=np.int64)
        maximum = np.empty((3, 13), dtype=np.int64)
        for channel in range(3):
            for subband in range(13):
                minimum[channel, subband] = self._read_binary(decoder, 15) - 6016
                maximum[channel, subband] = self._read_binary(decoder, 15) - 6016
        if np.any(minimum > maximum):
            raise ValueError("iWave container has invalid coefficient bounds.")
        lower_bound = minimum.min(axis=0)
        shift_minimum = minimum - lower_bound
        shift_maximum = maximum - lower_bound
        return qp_shift, height, width, minimum, maximum, shift_minimum, shift_maximum

    def _encode_latents(
        self,
        analysis: _IWaveAnalysis,
        minimum: np.ndarray,
        maximum: np.ndarray,
        shift_minimum: np.ndarray,
        shift_maximum: np.ndarray,
        encoder: ArithmeticEncoder | None,
    ) -> float:
        lower_bound = minimum.min(axis=0)
        upper_bound = maximum.max(axis=0)
        estimated_bits = self._encode_subband(
            analysis.ll,
            self.coding_LL,
            None,
            int(lower_bound[0]),
            int(upper_bound[0]),
            minimum,
            shift_minimum,
            shift_maximum,
            0,
            encoder,
        )
        ll = analysis.ll * analysis.scale
        hl_list = [value * analysis.scale for value in analysis.hl]
        lh_list = [value * analysis.scale for value in analysis.lh]
        hh_list = [value * analysis.scale for value in analysis.hh]
        for level in range(3, -1, -1):
            estimated_bits += self._encode_subband(
                analysis.hl[level],
                self.coding_HL_list[level],
                ll,
                int(lower_bound[3 * level + 1]),
                int(upper_bound[3 * level + 1]),
                minimum,
                shift_minimum,
                shift_maximum,
                3 * level + 1,
                encoder,
            )
            estimated_bits += self._encode_subband(
                analysis.lh[level],
                self.coding_LH_list[level],
                torch.cat((ll, hl_list[level]), dim=1),
                int(lower_bound[3 * level + 2]),
                int(upper_bound[3 * level + 2]),
                minimum,
                shift_minimum,
                shift_maximum,
                3 * level + 2,
                encoder,
            )
            estimated_bits += self._encode_subband(
                analysis.hh[level],
                self.coding_HH_list[level],
                torch.cat((ll, hl_list[level], lh_list[level]), dim=1),
                int(lower_bound[3 * level + 3]),
                int(upper_bound[3 * level + 3]),
                minimum,
                shift_minimum,
                shift_maximum,
                3 * level + 3,
                encoder,
            )
            ll = self._wavelet(level).inverse_trans(
                ll, hl_list[level], lh_list[level], hh_list[level]
            )
        return estimated_bits

    def _decode_latents(
        self,
        *,
        original_size: tuple[int, int],
        shift: int,
        minimum: np.ndarray,
        maximum: np.ndarray,
        shift_minimum: np.ndarray,
        shift_maximum: np.ndarray,
        decoder: ArithmeticDecoder,
    ) -> _IWaveAnalysis:
        padded_height = (original_size[0] + 15) // 16 * 16
        padded_width = (original_size[1] + 15) // 16 * 16
        lower_bound = minimum.min(axis=0)
        upper_bound = maximum.max(axis=0)
        device = self.scale_net.conv1.weight.device
        dtype = self.scale_net.conv1.weight.dtype
        ll = self._decode_subband(
            height=padded_height // 16,
            width=padded_width // 16,
            entropy_model=self.coding_LL,
            context=None,
            low_bound=int(lower_bound[0]),
            high_bound=int(upper_bound[0]),
            minimum=minimum,
            shift_minimum=shift_minimum,
            shift_maximum=shift_maximum,
            subband_index=0,
            decoder=decoder,
            device=device,
            dtype=dtype,
        )
        scale = self._scale_for_shift(shift)
        decoded_hl: list[Tensor] = [torch.empty(0, device=device) for _ in range(4)]
        decoded_lh: list[Tensor] = [torch.empty(0, device=device) for _ in range(4)]
        decoded_hh: list[Tensor] = [torch.empty(0, device=device) for _ in range(4)]
        ll_context = ll * scale
        for level in range(3, -1, -1):
            height = padded_height // (2 ** (level + 1))
            width = padded_width // (2 ** (level + 1))
            hl = self._decode_subband(
                height=height,
                width=width,
                entropy_model=self.coding_HL_list[level],
                context=ll_context,
                low_bound=int(lower_bound[3 * level + 1]),
                high_bound=int(upper_bound[3 * level + 1]),
                minimum=minimum,
                shift_minimum=shift_minimum,
                shift_maximum=shift_maximum,
                subband_index=3 * level + 1,
                decoder=decoder,
                device=device,
                dtype=dtype,
            )
            hl_context = hl * scale
            lh = self._decode_subband(
                height=height,
                width=width,
                entropy_model=self.coding_LH_list[level],
                context=torch.cat((ll_context, hl_context), dim=1),
                low_bound=int(lower_bound[3 * level + 2]),
                high_bound=int(upper_bound[3 * level + 2]),
                minimum=minimum,
                shift_minimum=shift_minimum,
                shift_maximum=shift_maximum,
                subband_index=3 * level + 2,
                decoder=decoder,
                device=device,
                dtype=dtype,
            )
            lh_context = lh * scale
            hh = self._decode_subband(
                height=height,
                width=width,
                entropy_model=self.coding_HH_list[level],
                context=torch.cat((ll_context, hl_context, lh_context), dim=1),
                low_bound=int(lower_bound[3 * level + 3]),
                high_bound=int(upper_bound[3 * level + 3]),
                minimum=minimum,
                shift_minimum=shift_minimum,
                shift_maximum=shift_maximum,
                subband_index=3 * level + 3,
                decoder=decoder,
                device=device,
                dtype=dtype,
            )
            decoded_hl[level] = hl
            decoded_lh[level] = lh
            decoded_hh[level] = hh
            ll_context = self._wavelet(level).inverse_trans(
                ll_context, hl_context, lh_context, hh * scale
            )
        return _IWaveAnalysis(
            ll, decoded_hl, decoded_lh, decoded_hh, scale, original_size
        )

    def compress_file_container(
        self, image: Tensor, original_size: tuple[int, int]
    ) -> bytes:
        analysis = self.analysis(image)
        if analysis.original_size != tuple(int(value) for value in original_size):
            raise ValueError("iWave file-container size must match the input image.")
        minimum, maximum, shift_minimum, shift_maximum = self._coefficient_bounds(
            analysis
        )
        encoder = ArithmeticEncoder()
        self._write_header(
            encoder,
            original_size=analysis.original_size,
            minimum=minimum,
            maximum=maximum,
        )
        self._encode_latents(
            analysis,
            minimum,
            maximum,
            shift_minimum,
            shift_maximum,
            encoder,
        )
        return encoder.finish()

    def decompress_file_container(self, payload: bytes) -> Tensor:
        decoder = ArithmeticDecoder(payload)
        (
            shift,
            height,
            width,
            minimum,
            maximum,
            shift_minimum,
            shift_maximum,
        ) = self._read_header(decoder)
        analysis = self._decode_latents(
            original_size=(height, width),
            shift=shift,
            minimum=minimum,
            maximum=maximum,
            shift_minimum=shift_minimum,
            shift_maximum=shift_maximum,
            decoder=decoder,
        )
        return self.reconstruct(analysis)

    def estimate_file_container(
        self, image: Tensor, original_size: tuple[int, int]
    ) -> tuple[Tensor, float]:
        analysis = self.analysis(image)
        if analysis.original_size != tuple(int(value) for value in original_size):
            raise ValueError("iWave estimate size must match the input image.")
        minimum, maximum, shift_minimum, shift_maximum = self._coefficient_bounds(
            analysis
        )
        # 1 lossless flag + 5 model bits + 3 shift bits + 1 PostGAN flag +
        # 30 image-size bits + 3 x 13 x 2 x 15 coefficient-bound bits.
        header_bits = 1.0 + 5.0 + 3.0 + 1.0 + 30.0 + 3.0 * 13.0 * 2.0 * 15.0
        estimated_bits = header_bits + self._encode_latents(
            analysis,
            minimum,
            maximum,
            shift_minimum,
            shift_maximum,
            None,
        )
        return self.reconstruct(analysis), estimated_bits

    def _postprocess(self, reconstruction: Tensor) -> Tensor:
        height, width = (int(value) for value in reconstruction.shape[-2:])
        height_edges = (0, height // 3, height // 3 * 2, height)
        width_edges = (0, width // 3, width // 3 * 2, width)
        output = torch.empty_like(reconstruction)
        for row in range(3):
            for column in range(3):
                top = max(height_edges[row] - 64, 0) - height_edges[row]
                bottom = min(height_edges[row + 1] + 64, height) - height_edges[row + 1]
                left = max(width_edges[column] - 64, 0) - width_edges[column]
                right = (
                    min(width_edges[column + 1] + 64, width) - width_edges[column + 1]
                )
                patch = self.post(
                    reconstruction[
                        ...,
                        height_edges[row] + top : height_edges[row + 1] + bottom,
                        width_edges[column] + left : width_edges[column + 1] + right,
                    ]
                )
                output[
                    ...,
                    height_edges[row] : height_edges[row + 1],
                    width_edges[column] : width_edges[column + 1],
                ] = patch[
                    ...,
                    -top : patch.size(-2) - bottom,
                    -left : patch.size(-1) - right,
                ]
        return output

    def reconstruct(self, analysis: _IWaveAnalysis) -> Tensor:
        ll = analysis.ll * analysis.scale
        hl_list = [value * analysis.scale for value in analysis.hl]
        lh_list = [value * analysis.scale for value in analysis.lh]
        hh_list = [value * analysis.scale for value in analysis.hh]
        for level in range(4):
            index = 3 - level
            ll = self._wavelet(index).inverse_trans(
                ll, hl_list[index], lh_list[index], hh_list[index]
            )
        reconstruction = self._yuv_to_rgb(ll.permute(1, 0, 2, 3))
        height, width = analysis.original_size
        reconstruction = reconstruction[..., :height, :width]
        reconstruction = self._postprocess(reconstruction)
        return torch.round(reconstruction).clamp(0, 255) / 255.0

    def forward(self, x: Tensor) -> dict[str, Tensor]:
        return {"x_hat": self.reconstruct(self.analysis(x))}
