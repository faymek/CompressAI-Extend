# Copyright (c) 2021 EIDOSlab
#
# This file adapts the released Efficient-PIC implementation from
# https://github.com/EIDOSLAB/Efficient-PIC-with-Variance-Aware-Masking
# (MIT License). The original notice is retained above. Changes are limited to
# a self-contained legacy checkpoint adapter which reuses CompressAI's GDN,
# convolution, Gaussian conditional, and rANS implementations.

"""Legacy-compatible Efficient-PIC progressive image codec.

The WACV 2025 release stores a single base-plus-enhancement checkpoint with
an older ``_matrix*`` entropy-bottleneck state layout and a pre-containerised
window-attention layout.  :class:`EfficientPICLegacy` preserves those names so
the public state dict can strict-load directly; no raw-checkpoint converter or
author repository is needed at runtime.

Progressive coding uses one hyperprior stream, ten base-slice streams, and one
ten-slice residual stream for each selected prefix level.  The nested
``strings`` mapping deliberately contains only payload bytes, not the
author demo's optional ``bits.pkl`` convenience container.
"""

from __future__ import annotations

import math

from collections.abc import Mapping, Sequence
from typing import Any

import torch
import torch.nn as nn

from torch import Tensor

from compressai.entropy_models import GaussianConditional
from compressai.entropy_models.entropy_models_vbr import EntropyBottleneckVbr
from compressai.layers import GDN, conv1x1, conv3x3, subpel_conv3x3
from compressai.models.base import CompressionModel, get_scale_table
from compressai.models.utils import conv, deconv, update_registered_buffers

__all__ = ["EfficientPICLegacy"]


def _ste_round(input_tensor: Tensor) -> Tensor:
    """Straight-through rounding used by the released likelihood path."""

    return torch.round(input_tensor) - input_tensor.detach() + input_tensor


def _window_partition(input_tensor: Tensor, window_size: int) -> Tensor:
    batch_size, height, width, channels = input_tensor.shape
    if height % window_size or width % window_size:
        raise ValueError(
            "Efficient-PIC attention requires window-aligned features; "
            f"got {(height, width)} for window_size={window_size}."
        )
    output = input_tensor.view(
        batch_size,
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
    batch_size = int(windows.shape[0] / (height * width / window_size**2))
    output = windows.view(
        batch_size,
        height // window_size,
        width // window_size,
        window_size,
        window_size,
        -1,
    )
    return (
        output.permute(0, 1, 3, 2, 4, 5)
        .contiguous()
        .view(batch_size, height, width, -1)
    )


class _LegacyWindowAttention(nn.Module):
    """Source-layout window attention with no runtime dependency on ``timm``."""

    def __init__(
        self,
        dim: int,
        *,
        window_size: int,
        num_heads: int,
        qkv_bias: bool = True,
    ) -> None:
        super().__init__()
        if dim % num_heads:
            raise ValueError("dim must be divisible by num_heads.")
        self.dim = int(dim)
        self.window_size = (int(window_size), int(window_size))
        self.num_heads = int(num_heads)
        self.scale = (dim // num_heads) ** -0.5

        table_size = (2 * window_size - 1) ** 2
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros(table_size, num_heads)
        )
        coords_h = torch.arange(window_size)
        coords_w = torch.arange(window_size)
        coords = torch.stack(torch.meshgrid(coords_h, coords_w, indexing="ij"))
        coords_flatten = torch.flatten(coords, 1)
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()
        relative_coords[:, :, 0] += window_size - 1
        relative_coords[:, :, 1] += window_size - 1
        relative_coords[:, :, 0] *= 2 * window_size - 1
        self.register_buffer("relative_position_index", relative_coords.sum(-1))

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(0.0)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(0.0)
        self.softmax = nn.Softmax(dim=-1)
        nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)

    def forward(self, input_tensor: Tensor, mask: Tensor | None = None) -> Tensor:
        batch_windows, token_count, channels = input_tensor.shape
        qkv = (
            self.qkv(input_tensor)
            .reshape(
                batch_windows,
                token_count,
                3,
                self.num_heads,
                channels // self.num_heads,
            )
            .permute(2, 0, 3, 1, 4)
            .contiguous()
        )
        query, key, value = qkv[0], qkv[1], qkv[2]
        attention = (query * self.scale) @ key.transpose(-2, -1)
        relative_bias = self.relative_position_bias_table[
            self.relative_position_index.reshape(-1)
        ].view(token_count, token_count, -1)
        attention = attention + relative_bias.permute(2, 0, 1).unsqueeze(0)
        if mask is not None:
            windows_per_image = mask.shape[0]
            attention = attention.view(
                batch_windows // windows_per_image,
                windows_per_image,
                self.num_heads,
                token_count,
                token_count,
            ) + mask.unsqueeze(1).unsqueeze(0)
            attention = attention.view(-1, self.num_heads, token_count, token_count)
        attention = self.attn_drop(self.softmax(attention))
        output = (
            (attention @ value)
            .transpose(1, 2)
            .reshape(batch_windows, token_count, channels)
        )
        return self.proj_drop(self.proj(output))


class _LegacyWinBasedAttention(nn.Module):
    """Released ``WinBasedAttention`` module with its original state layout."""

    def __init__(
        self,
        dim: int,
        *,
        num_heads: int,
        window_size: int,
        shift_size: int,
    ) -> None:
        super().__init__()
        if not 0 <= shift_size < window_size:
            raise ValueError("shift_size must be in [0, window_size).")
        self.window_size = int(window_size)
        self.shift_size = int(shift_size)
        self.attn = _LegacyWindowAttention(
            dim,
            window_size=window_size,
            num_heads=num_heads,
        )
        self.drop_path = nn.Identity()

    def _attention_mask(
        self, height: int, width: int, device: torch.device
    ) -> Tensor | None:
        if self.shift_size == 0:
            return None
        image_mask = torch.zeros((1, height, width, 1), device=device)
        h_slices = (
            slice(0, -self.window_size),
            slice(-self.window_size, -self.shift_size),
            slice(-self.shift_size, None),
        )
        w_slices = h_slices
        count = 0
        for h_slice in h_slices:
            for w_slice in w_slices:
                image_mask[:, h_slice, w_slice, :] = count
                count += 1
        mask_windows = _window_partition(image_mask, self.window_size).view(
            -1, self.window_size**2
        )
        attention_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
        return attention_mask.masked_fill(
            attention_mask != 0, float(-100.0)
        ).masked_fill(attention_mask == 0, float(0.0))

    def forward(self, input_tensor: Tensor) -> Tensor:
        _, _, height, width = input_tensor.shape
        shortcut = input_tensor
        output = input_tensor.permute(0, 2, 3, 1).contiguous()
        attention_mask = self._attention_mask(height, width, output.device)
        if self.shift_size:
            output = torch.roll(
                output,
                shifts=(-self.shift_size, -self.shift_size),
                dims=(1, 2),
            )
        windows = _window_partition(output, self.window_size).view(
            -1, self.window_size**2, output.shape[-1]
        )
        windows = self.attn(windows, mask=attention_mask)
        output = _window_reverse(
            windows.view(-1, self.window_size, self.window_size, windows.shape[-1]),
            self.window_size,
            height,
            width,
        )
        if self.shift_size:
            output = torch.roll(
                output,
                shifts=(self.shift_size, self.shift_size),
                dims=(1, 2),
            )
        output = output.permute(0, 3, 1, 2).contiguous()
        return shortcut + self.drop_path(output)


class _LegacyResidualUnit(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            conv1x1(channels, channels // 2),
            nn.GELU(),
            conv3x3(channels // 2, channels // 2),
            nn.GELU(),
            conv1x1(channels // 2, channels),
        )
        self.relu = nn.GELU()

    def forward(self, input_tensor: Tensor) -> Tensor:
        return self.relu(self.conv(input_tensor) + input_tensor)


class _LegacyWinNoShiftAttention(nn.Module):
    """Released attention block; names intentionally match the raw checkpoint."""

    def __init__(
        self,
        dim: int,
        *,
        num_heads: int = 8,
        window_size: int = 8,
        shift_size: int = 0,
    ) -> None:
        super().__init__()
        self.conv_a = nn.Sequential(*(_LegacyResidualUnit(dim) for _ in range(3)))
        self.conv_b = nn.Sequential(
            _LegacyWinBasedAttention(
                dim,
                num_heads=num_heads,
                window_size=window_size,
                shift_size=shift_size,
            ),
            *(_LegacyResidualUnit(dim) for _ in range(3)),
            conv1x1(dim, dim),
        )

    def forward(self, input_tensor: Tensor) -> Tensor:
        return input_tensor + self.conv_a(input_tensor) * torch.sigmoid(
            self.conv_b(input_tensor)
        )


class _PointBasedChannelMask(nn.Module):
    """Variance-aware masks used by the released progressive payload schedule."""

    @staticmethod
    def _mask_for_scale(scale: Tensor, quality: float) -> Tensor:
        if quality >= 10:
            return torch.ones_like(scale)
        if quality == 0:
            return torch.zeros_like(scale)
        fraction = min(float(quality), 10.0) * 0.1
        output = torch.zeros_like(scale)
        for batch_index, sample in enumerate(scale):
            threshold = torch.quantile(sample.reshape(-1), 1.0 - fraction)
            output[batch_index] = (sample >= threshold).to(scale.dtype)
        return output

    def forward(self, scale: Tensor, quality: float) -> Tensor:
        return self._mask_for_scale(scale, quality)

    def progressive_mask(self, scales: Sequence[Tensor], quality: float) -> Tensor:
        return torch.stack(
            [self._mask_for_scale(scale, quality).squeeze(0) for scale in scales]
        )


def _entropy_transform(input_channels: int, output_channels: int) -> nn.Sequential:
    return nn.Sequential(
        conv(input_channels, 224, kernel_size=3, stride=1),
        nn.GELU(),
        conv(224, 176, kernel_size=3, stride=1),
        nn.GELU(),
        conv(176, 128, kernel_size=3, stride=1),
        nn.GELU(),
        conv(128, 64, kernel_size=3, stride=1),
        nn.GELU(),
        conv(64, output_channels, kernel_size=3, stride=1),
    )


class EfficientPICLegacy(CompressionModel):
    """Public WACV 2025 Efficient-PIC checkpoint, base plus progressive MSE.

    The model's architecture parameters are state-dict identity.  The selected
    progressive prefix is deliberately a non-state point runtime control set by
    ``configure_runtime({"quality_index": ...})`` after strict loading.
    """

    def __init__(
        self,
        N: int = 192,
        M: int = 640,
        division_dimension: Sequence[int] = (320, 640),
        dim_chunk: int = 32,
        multiple_decoder: bool = True,
        multiple_encoder: bool = False,
        multiple_hyperprior: bool = True,
        support_progressive_slices: int = 5,
        delta_encode: bool = True,
        total_mu_rep: bool = True,
        all_scalable: bool = True,
        mask_policy: str = "point-based-std",
        q_levels: Sequence[float] = (
            0.01,
            0.05,
            0.1,
            0.25,
            0.5,
            0.6,
            0.7,
            0.8,
            0.9,
            1.0,
            2.0,
            3.0,
            4.0,
            4.5,
            10.0,
        ),
    ) -> None:
        super().__init__()
        division = tuple(int(value) for value in division_dimension)
        levels = tuple(float(value) for value in q_levels)
        if len(division) != 2 or not 0 < division[0] <= division[1] == M:
            raise ValueError("division_dimension must be (base_channels, M).")
        if N <= 0 or M <= 0 or dim_chunk <= 0 or M % dim_chunk:
            raise ValueError(
                "N/M/dim_chunk must be positive and M divisible by dim_chunk."
            )
        if division[0] % dim_chunk or division[1] % dim_chunk:
            raise ValueError(
                "division_dimension values must be divisible by dim_chunk."
            )
        if not multiple_decoder or multiple_encoder or not multiple_hyperprior:
            raise ValueError(
                "The released Efficient-PIC checkpoint requires "
                "multiple_decoder=True, multiple_encoder=False, and "
                "multiple_hyperprior=True."
            )
        if not delta_encode or not total_mu_rep or not all_scalable:
            raise ValueError(
                "The released checkpoint requires its documented progressive flags."
            )
        if mask_policy != "point-based-std":
            raise ValueError(
                "Only the released point-based-std mask policy is supported."
            )
        if not levels or any(
            not math.isfinite(value) or value <= 0 or value > 10 for value in levels
        ):
            raise ValueError("q_levels must be finite values in (0, 10].")
        if tuple(sorted(levels)) != levels or len(set(levels)) != len(levels):
            raise ValueError("q_levels must be strictly increasing.")

        self.N = int(N)
        self.M = int(M)
        self.dim_chunk = int(dim_chunk)
        self.division_dimension = division
        self.division_channel = division[0]
        self.num_slices = M // dim_chunk
        self.ns0 = division[0] // dim_chunk
        self.ns1 = division[1] // dim_chunk
        self.max_support_slices = 5
        self.support_progressive_slices = int(support_progressive_slices)
        self.delta_encode = bool(delta_encode)
        self.total_mu_rep = bool(total_mu_rep)
        self.all_scalable = bool(all_scalable)
        self.mask_policy = mask_policy
        self.q_levels = levels
        self._quality_index = 0

        self.entropy_bottleneck = EntropyBottleneckVbr(self.N)
        self.gaussian_conditional = GaussianConditional(None)
        self.masking = _PointBasedChannelMask()

        self.g_a = nn.Sequential(
            conv(3, N, kernel_size=5, stride=2),
            GDN(N),
            conv(N, N, kernel_size=5, stride=2),
            GDN(N),
            _LegacyWinNoShiftAttention(N, num_heads=8, window_size=8, shift_size=4),
            conv(N, N, kernel_size=5, stride=2),
            GDN(N),
            conv(N, M, kernel_size=5, stride=2),
            _LegacyWinNoShiftAttention(M, num_heads=8, window_size=4, shift_size=2),
        )
        self.g_s = nn.ModuleList(
            nn.Sequential(
                _LegacyWinNoShiftAttention(
                    division[0], num_heads=8, window_size=4, shift_size=2
                ),
                deconv(division[0], N, kernel_size=5, stride=2),
                GDN(N, inverse=True),
                deconv(N, N, kernel_size=5, stride=2),
                GDN(N, inverse=True),
                _LegacyWinNoShiftAttention(N, num_heads=8, window_size=8, shift_size=4),
                deconv(N, N, kernel_size=5, stride=2),
                GDN(N, inverse=True),
                deconv(N, 3, kernel_size=5, stride=2),
            )
            for _ in range(2)
        )

        self.h_a = nn.Sequential(
            conv3x3(M, 320),
            nn.GELU(),
            conv3x3(320, 288),
            nn.GELU(),
            conv3x3(288, 256, stride=2),
            nn.GELU(),
            conv3x3(256, 224),
            nn.GELU(),
            conv3x3(224, N, stride=2),
        )
        self.h_mean_s = nn.ModuleList(
            nn.Sequential(
                conv3x3(N, 192),
                nn.GELU(),
                subpel_conv3x3(192, 224, 2),
                nn.GELU(),
                conv3x3(224, 256),
                nn.GELU(),
                subpel_conv3x3(256, 288, 2),
                nn.GELU(),
                conv3x3(288, division[0]),
            )
            for _ in range(2)
        )
        self.h_scale_s = nn.ModuleList(
            nn.Sequential(
                conv3x3(N, 192),
                nn.GELU(),
                subpel_conv3x3(192, 224, 2),
                nn.GELU(),
                conv3x3(224, 256),
                nn.GELU(),
                subpel_conv3x3(256, 288, 2),
                nn.GELU(),
                conv3x3(288, division[0]),
            )
            for _ in range(2)
        )

        base_channels = division[0]
        progressive_channels = division[1] - division[0]
        progressive_limit = self.support_progressive_slices + 1
        self.cc_mean_transforms = nn.ModuleList(
            _entropy_transform(base_channels + dim_chunk * min(index, 5), dim_chunk)
            for index in range(self.ns0)
        )
        self.cc_scale_transforms = nn.ModuleList(
            _entropy_transform(base_channels + dim_chunk * min(index, 5), dim_chunk)
            for index in range(self.ns0)
        )
        self.lrp_transforms = nn.ModuleList(
            _entropy_transform(base_channels + dim_chunk * min(index + 1, 6), dim_chunk)
            for index in range(self.ns0)
        )
        self.cc_mean_transforms_prog = nn.ModuleList(
            _entropy_transform(
                progressive_channels + dim_chunk * min(index + 1, progressive_limit),
                dim_chunk,
            )
            for index in range(self.ns1 - self.ns0)
        )
        self.cc_scale_transforms_prog = nn.ModuleList(
            _entropy_transform(
                progressive_channels + dim_chunk * min(index + 1, progressive_limit),
                dim_chunk,
            )
            for index in range(self.ns1 - self.ns0)
        )
        self.lrp_transforms_prog = nn.ModuleList(
            _entropy_transform(
                progressive_channels
                + dim_chunk * min(index + 2, progressive_limit + 1),
                dim_chunk,
            )
            for index in range(self.ns0)
        )

    def configure_runtime(self, runtime: Mapping[str, Any]) -> None:
        if set(runtime) != {"quality_index"}:
            raise ValueError(
                "Efficient-PIC runtime configuration must contain only 'quality_index'."
            )
        quality_index = runtime["quality_index"]
        if isinstance(quality_index, bool) or not isinstance(quality_index, int):
            raise TypeError("quality_index must be an integer.")
        if not 0 <= quality_index <= len(self.q_levels):
            raise ValueError(
                f"quality_index must be in [0, {len(self.q_levels)}], got {quality_index}."
            )
        self._quality_index = quality_index

    def load_state_dict(self, state_dict: Mapping[str, Tensor], strict: bool = True):
        for module, name, buffers in (
            (
                self.entropy_bottleneck,
                "entropy_bottleneck",
                ("_quantized_cdf", "_offset", "_cdf_length"),
            ),
            (
                self.gaussian_conditional,
                "gaussian_conditional",
                ("_quantized_cdf", "_offset", "_cdf_length", "scale_table"),
            ),
        ):
            if all(f"{name}.{buffer}" in state_dict for buffer in buffers):
                update_registered_buffers(module, name, buffers, state_dict)
        return nn.Module.load_state_dict(self, state_dict, strict=strict)

    def aux_loss(self) -> Tensor:
        return self.entropy_bottleneck.loss()

    def update(self, force: bool = False) -> bool:
        updated = self.gaussian_conditional.update_scale_table(
            get_scale_table(), force=force
        )
        updated |= self.entropy_bottleneck.update(force=force)
        return bool(updated)

    def _hyperprior_parameters(
        self, z_hat: Tensor, *, progressive: bool
    ) -> tuple[Tensor, Tensor]:
        means_base = self.h_mean_s[0](z_hat)
        scales_base = self.h_scale_s[0](z_hat)
        if not progressive:
            return means_base, scales_base
        return (
            torch.cat([means_base, self.h_mean_s[1](z_hat)], dim=1),
            torch.cat([scales_base, self.h_scale_s[1](z_hat)], dim=1),
        )

    def _base_context(
        self,
        y_hat_slices: list[Tensor],
        latent_means: Tensor,
        latent_scales: Tensor,
        slice_index: int,
        y_shape: tuple[int, int],
    ) -> tuple[Tensor, Tensor, Tensor]:
        support_count = min(self.max_support_slices, slice_index)
        support_slices = y_hat_slices[:support_count]
        mean_support = torch.cat(
            [latent_means[:, : self.division_channel], *support_slices], dim=1
        )
        scale_support = torch.cat(
            [latent_scales[:, : self.division_channel], *support_slices], dim=1
        )
        mu = self.cc_mean_transforms[slice_index](mean_support)[
            :, :, : y_shape[0], : y_shape[1]
        ]
        scale = self.cc_scale_transforms[slice_index](scale_support)[
            :, :, : y_shape[0], : y_shape[1]
        ]
        return mean_support, mu, scale

    def _progressive_context(
        self,
        base_slices: Sequence[Tensor],
        latent_means: Tensor,
        latent_scales: Tensor,
        y_shape: tuple[int, int],
    ) -> tuple[list[Tensor], list[Tensor], list[Tensor]]:
        mean_supports: list[Tensor] = []
        means: list[Tensor] = []
        scales: list[Tensor] = []
        mu_total: list[Tensor] = []
        scale_total: list[Tensor] = []
        for current_index in range(self.ns1 - self.ns0):
            support_count = min(self.support_progressive_slices, current_index)
            support_mean = [base_slices[current_index]]
            support_scale = [base_slices[current_index]]
            if support_count:
                support_mean.extend(
                    mu_total[current_index - support_count : current_index]
                )
                support_scale.extend(
                    scale_total[current_index - support_count : current_index]
                )
            mean_support = torch.cat(
                [latent_means[:, self.division_channel :], *support_mean], dim=1
            )
            scale_support = torch.cat(
                [latent_scales[:, self.division_channel :], *support_scale], dim=1
            )
            mu_full = self.cc_mean_transforms_prog[current_index](mean_support)
            scale_full = self.cc_scale_transforms_prog[current_index](scale_support)
            mu_total.append(mu_full + base_slices[current_index])
            mu = mu_full[:, :, : y_shape[0], : y_shape[1]]
            scale = scale_full[:, :, : y_shape[0], : y_shape[1]]
            scale_total.append(scale)
            mean_supports.append(mean_support)
            means.append(mu)
            scales.append(scale)
        return mean_supports, means, scales

    def _progressive_masks(self, scales: Sequence[Tensor]) -> list[Tensor]:
        masks: list[Tensor] = []
        for index in range(self._quality_index):
            start = 0.0 if index == 0 else self.q_levels[index - 1]
            end = self.q_levels[index]
            masks.append(
                self.masking.progressive_mask(scales, end)
                - self.masking.progressive_mask(scales, start)
            )
        return masks

    def _decode_base(
        self, z_hat: Tensor, base_strings: Sequence[Sequence[bytes]]
    ) -> tuple[list[Tensor], Tensor, Tensor]:
        latent_means, latent_scales = self._hyperprior_parameters(
            z_hat, progressive=False
        )
        y_shape = (z_hat.shape[-2] * 4, z_hat.shape[-1] * 4)
        y_hat_slices: list[Tensor] = []
        for slice_index, strings in enumerate(base_strings):
            mean_support, mu, scale = self._base_context(
                y_hat_slices,
                latent_means,
                latent_scales,
                slice_index,
                y_shape,
            )
            indexes = self.gaussian_conditional.build_indexes(scale)
            symbols = self.gaussian_conditional.decompress(strings, indexes)
            y_hat = self.gaussian_conditional.dequantize(symbols, mu)
            lrp = 0.5 * torch.tanh(
                self.lrp_transforms[slice_index](
                    torch.cat([mean_support, y_hat], dim=1)
                )
            )
            y_hat_slices.append(y_hat + lrp)
        return y_hat_slices, latent_means, latent_scales

    def forward(self, x: Tensor) -> dict[str, Tensor | dict[str, Tensor]]:
        y = self.g_a(x)
        y_shape = tuple(y.shape[-2:])
        z = self.h_a(y)
        _, z_likelihoods = self.entropy_bottleneck(z, training=self.training)
        z_offset = self.entropy_bottleneck._get_medians()
        z_hat = _ste_round(z - z_offset) + z_offset
        latent_means, latent_scales = self._hyperprior_parameters(
            z_hat, progressive=self._quality_index > 0
        )
        y_slices = y.chunk(self.num_slices, dim=1)
        base_slices: list[Tensor] = []
        base_likelihoods: list[Tensor] = []
        for slice_index in range(self.ns0):
            mean_support, mu, scale = self._base_context(
                base_slices,
                latent_means,
                latent_scales,
                slice_index,
                y_shape,
            )
            _, likelihood = self.gaussian_conditional(
                y_slices[slice_index], scale, mu, training=self.training
            )
            y_hat = _ste_round(y_slices[slice_index] - mu) + mu
            lrp = 0.5 * torch.tanh(
                self.lrp_transforms[slice_index](
                    torch.cat([mean_support, y_hat], dim=1)
                )
            )
            base_slices.append(y_hat + lrp)
            base_likelihoods.append(likelihood)
        likelihoods: dict[str, Tensor] = {
            "z": z_likelihoods,
            "y_base": torch.cat(base_likelihoods, dim=1),
        }
        if self._quality_index == 0:
            return {
                "x_hat": self.g_s[0](torch.cat(base_slices, dim=1)).clamp_(0, 1),
                "likelihoods": likelihoods,
            }

        mean_supports, means, scales = self._progressive_context(
            base_slices, latent_means, latent_scales, y_shape
        )
        residuals = torch.stack(
            [
                y_slices[self.ns0 + index] - y_slices[index] - means[index]
                for index in range(self.ns1 - self.ns0)
            ]
        ).squeeze(1)
        scales_stacked = torch.stack(scales).squeeze(1)
        selected_symbols = torch.zeros_like(residuals)
        for index, mask in enumerate(self._progressive_masks(scales)):
            _, likelihood = self.gaussian_conditional(
                residuals * mask,
                scales_stacked * mask,
                training=self.training,
            )
            likelihoods[f"y_progressive_{index}"] = likelihood
            selected_symbols = selected_symbols + torch.round(residuals) * mask
        residual_slices = (
            selected_symbols.reshape(1, self.division_channel, *y_shape)
            + torch.cat(means, dim=1)
        ).chunk(self.ns0, dim=1)
        progressive_slices: list[Tensor] = []
        for index, residual in enumerate(residual_slices):
            lrp = 0.5 * torch.tanh(
                self.lrp_transforms_prog[index](
                    torch.cat([mean_supports[index], residual], dim=1)
                )
            )
            progressive_slices.append(residual + lrp + base_slices[index])
        return {
            "x_hat": self.g_s[1](torch.cat(progressive_slices, dim=1)).clamp_(0, 1),
            "likelihoods": likelihoods,
        }

    def compress(self, x: Tensor) -> dict[str, Any]:
        y = self.g_a(x)
        y_shape = tuple(y.shape[-2:])
        z = self.h_a(y)
        z_strings = self.entropy_bottleneck.compress(z)
        z_hat = self.entropy_bottleneck.decompress(z_strings, z.shape[-2:])
        latent_means, latent_scales = self._hyperprior_parameters(
            z_hat, progressive=self._quality_index > 0
        )
        y_slices = y.chunk(self.num_slices, dim=1)
        base_slices: list[Tensor] = []
        base_strings: list[list[bytes]] = []
        for slice_index in range(self.ns0):
            mean_support, mu, scale = self._base_context(
                base_slices,
                latent_means,
                latent_scales,
                slice_index,
                y_shape,
            )
            indexes = self.gaussian_conditional.build_indexes(scale)
            base_strings.append(
                self.gaussian_conditional.compress(y_slices[slice_index], indexes, mu)
            )
            y_hat = (
                self.gaussian_conditional.quantize(
                    y_slices[slice_index], "symbols", mu
                ).to(mu.dtype)
                + mu
            )
            lrp = 0.5 * torch.tanh(
                self.lrp_transforms[slice_index](
                    torch.cat([mean_support, y_hat], dim=1)
                )
            )
            base_slices.append(y_hat + lrp)

        progressive_strings: list[list[bytes]] = []
        if self._quality_index:
            mean_supports, means, scales = self._progressive_context(
                base_slices, latent_means, latent_scales, y_shape
            )
            del mean_supports
            residual_symbols = torch.stack(
                [
                    self.gaussian_conditional.quantize(
                        y_slices[self.ns0 + index] - y_slices[index] - means[index],
                        "symbols",
                    )
                    for index in range(self.ns1 - self.ns0)
                ]
            ).squeeze(1)
            indexes = torch.stack(
                [self.gaussian_conditional.build_indexes(scale) for scale in scales]
            ).squeeze(1)
            for mask in self._progressive_masks(scales):
                progressive_strings.append(
                    self.gaussian_conditional.compress(
                        (residual_symbols * mask).to(dtype=y.dtype), indexes * mask
                    )
                )
        return {
            "strings": {
                "z": z_strings,
                "base": base_strings,
                "progressive": progressive_strings,
            },
            "shape": tuple(z.shape[-2:]),
        }

    def decompress(
        self, strings: Mapping[str, Any], shape: Sequence[int]
    ) -> dict[str, Tensor]:
        if not isinstance(strings, Mapping):
            raise TypeError("Efficient-PIC strings must be a mapping.")
        z_strings = strings.get("z")
        base_strings = strings.get("base")
        progressive_strings = strings.get("progressive")
        if not isinstance(z_strings, Sequence) or not isinstance(
            base_strings, Sequence
        ):
            raise TypeError(
                "Efficient-PIC strings require z and base stream sequences."
            )
        if not isinstance(progressive_strings, Sequence):
            raise TypeError("Efficient-PIC progressive streams must be a sequence.")
        if len(base_strings) != self.ns0:
            raise ValueError(
                f"Expected {self.ns0} base streams, got {len(base_strings)}."
            )
        if len(progressive_strings) != self._quality_index:
            raise ValueError(
                "The payload's progressive stream count does not match the configured "
                f"quality index {self._quality_index}."
            )
        z_hat = self.entropy_bottleneck.decompress(z_strings, tuple(shape))
        base_slices, _, _ = self._decode_base(z_hat, base_strings)
        if self._quality_index == 0:
            return {"x_hat": self.g_s[0](torch.cat(base_slices, dim=1)).clamp_(0, 1)}

        latent_means, latent_scales = self._hyperprior_parameters(
            z_hat, progressive=True
        )
        y_shape = (z_hat.shape[-2] * 4, z_hat.shape[-1] * 4)
        mean_supports, means, scales = self._progressive_context(
            base_slices, latent_means, latent_scales, y_shape
        )
        scales_stacked = torch.stack(scales).squeeze(1)
        indexes = torch.stack(
            [self.gaussian_conditional.build_indexes(scale) for scale in scales]
        ).squeeze(1)
        selected_symbols = torch.zeros_like(scales_stacked)
        for stream, mask in zip(progressive_strings, self._progressive_masks(scales)):
            decoded = self.gaussian_conditional.decompress(stream, indexes * mask)
            selected_symbols = selected_symbols + decoded * mask
        residual_slices = (
            selected_symbols.reshape(1, self.division_channel, *y_shape)
            + torch.cat(means, dim=1)
        ).chunk(self.ns0, dim=1)
        progressive_slices: list[Tensor] = []
        for index, residual in enumerate(residual_slices):
            lrp = 0.5 * torch.tanh(
                self.lrp_transforms_prog[index](
                    torch.cat([mean_supports[index], residual], dim=1)
                )
            )
            progressive_slices.append(residual + lrp + base_slices[index])
        return {"x_hat": self.g_s[1](torch.cat(progressive_slices, dim=1)).clamp_(0, 1)}
