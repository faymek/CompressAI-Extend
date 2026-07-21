"""MambaIC compatibility model for the released lambda=0.025 checkpoint.

This is a narrow port of the author-maintained reimplementation.  Its tensor
and module names intentionally match the public raw state dict, so preparation
can strict-load the original checkpoint directly and create a standard
CompressAI-Extend artifact without a converter.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as functional

from compressai.entropy_models import EntropyBottleneck, GaussianConditional
from compressai.layers import AttentionBlock
from compressai.models.base import CompressionModel, get_scale_table
from compressai.registry import register_model

from .layers import DropPath, VSSBlock, conv, deconv


def _conv1x1(in_channels: int, out_channels: int, stride: int = 1) -> nn.Conv2d:
    return nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride)


class WMSA(nn.Module):
    """Source-compatible window multi-head self-attention."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        head_dim: int,
        window_size: int,
        attention_type: str,
    ) -> None:
        super().__init__()
        if input_dim % head_dim:
            raise ValueError("WMSA input_dim must be divisible by head_dim.")
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.head_dim = head_dim
        self.scale = head_dim**-0.5
        self.n_heads = input_dim // head_dim
        self.window_size = window_size
        self.type = attention_type
        self.embedding_layer = nn.Linear(input_dim, 3 * input_dim, bias=True)
        self.linear = nn.Linear(input_dim, output_dim)

        positions = torch.zeros(
            (2 * window_size - 1) * (2 * window_size - 1), self.n_heads
        )
        nn.init.trunc_normal_(positions, std=0.02)
        positions = positions.view(
            2 * window_size - 1, 2 * window_size - 1, self.n_heads
        ).permute(2, 0, 1)
        self.relative_position_params = nn.Parameter(positions)

    def _relative_embedding(self) -> torch.Tensor:
        coordinates = torch.arange(
            self.window_size, device=self.relative_position_params.device
        )
        row, column = torch.meshgrid(coordinates, coordinates, indexing="ij")
        points = torch.stack((row.reshape(-1), column.reshape(-1)), dim=-1)
        relation = points[:, None, :] - points[None, :, :] + self.window_size - 1
        return self.relative_position_params[:, relation[..., 0], relation[..., 1]]

    def _mask(self, height_windows: int, width_windows: int) -> torch.Tensor:
        window = self.window_size
        mask = torch.zeros(
            height_windows,
            width_windows,
            window,
            window,
            window,
            window,
            dtype=torch.bool,
            device=self.relative_position_params.device,
        )
        if self.type == "W":
            return mask
        split = window - window // 2
        mask[-1, :, :split, :, split:, :] = True
        mask[-1, :, split:, :, :split, :] = True
        mask[:, -1, :, :split, :, split:] = True
        mask[:, -1, :, split:, :, :split] = True
        return mask.reshape(1, 1, height_windows * width_windows, window**2, window**2)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        if self.type != "W":
            shift = -(self.window_size // 2)
            value = torch.roll(value, shifts=(shift, shift), dims=(1, 2))
        batch, height, width, channels = value.shape
        window = self.window_size
        if height % window or width % window:
            raise ValueError(
                f"WMSA requires dimensions divisible by {window}, got {(height, width)}."
            )
        height_windows = height // window
        width_windows = width // window
        windows = value.reshape(
            batch, height_windows, window, width_windows, window, channels
        ).permute(0, 1, 3, 2, 4, 5)
        windows = windows.reshape(
            batch, height_windows * width_windows, window**2, channels
        )

        qkv = self.embedding_layer(windows).reshape(
            batch,
            height_windows * width_windows,
            window**2,
            3 * self.n_heads,
            self.head_dim,
        )
        qkv = qkv.permute(3, 0, 1, 2, 4)
        query, key, value = qkv.chunk(3, dim=0)
        similarity = torch.einsum("hbwpc,hbwqc->hbwpq", query, key) * self.scale
        similarity = similarity + self._relative_embedding().view(
            self.n_heads, 1, 1, window**2, window**2
        )
        if self.type != "W":
            similarity = similarity.masked_fill_(
                self._mask(height_windows, width_windows), float("-inf")
            )
        probabilities = torch.softmax(similarity, dim=-1)
        output = torch.einsum("hbwij,hbwjc->hbwic", probabilities, value)
        output = output.permute(1, 2, 3, 0, 4).reshape(
            batch, height_windows * width_windows, window**2, channels
        )
        output = self.linear(output)
        output = output.reshape(
            batch, height_windows, width_windows, window, window, channels
        ).permute(0, 1, 3, 2, 4, 5)
        output = output.reshape(batch, height, width, channels)
        if self.type != "W":
            output = torch.roll(
                output,
                shifts=(self.window_size // 2, self.window_size // 2),
                dims=(1, 2),
            )
        return output


class Block(nn.Module):
    """One regular or shifted source Swin block."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        head_dim: int,
        window_size: int,
        drop_path: float,
        attention_type: str = "W",
    ) -> None:
        super().__init__()
        if attention_type not in {"W", "SW"}:
            raise ValueError(f"Unsupported attention type {attention_type!r}.")
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.type = attention_type
        self.ln1 = nn.LayerNorm(input_dim)
        self.msa = WMSA(input_dim, input_dim, head_dim, window_size, attention_type)
        self.drop_path = DropPath(drop_path) if drop_path > 0 else nn.Identity()
        self.ln2 = nn.LayerNorm(input_dim)
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, 4 * input_dim),
            nn.GELU(),
            nn.Linear(4 * input_dim, output_dim),
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        value = value + self.drop_path(self.msa(self.ln1(value)))
        return value + self.drop_path(self.mlp(self.ln2(value)))


class SwinBlock(nn.Module):
    """Two source Swin blocks, with robust padding for diagnostic tiny inputs."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        head_dim: int,
        window_size: int,
        drop_path: float,
    ) -> None:
        super().__init__()
        self.block_1 = Block(
            input_dim, output_dim, head_dim, window_size, drop_path, attention_type="W"
        )
        self.block_2 = Block(
            input_dim, output_dim, head_dim, window_size, drop_path, attention_type="SW"
        )
        self.window_size = window_size

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        original_height, original_width = value.shape[-2:]
        pad_height = (-original_height) % self.window_size
        pad_width = (-original_width) % self.window_size
        if pad_height or pad_width:
            value = functional.pad(value, (0, pad_width, 0, pad_height))
        value = value.permute(0, 2, 3, 1)
        value = self.block_1(value)
        value = self.block_2(value)
        value = value.permute(0, 3, 1, 2)
        return value[..., :original_height, :original_width]


class SWAtten(AttentionBlock):
    """Author attention wrapper that reuses CompressAI's native block."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        head_dim: int,
        window_size: int,
        drop_path: float,
        inter_dim: int | None = 192,
    ) -> None:
        if inter_dim is None:
            super().__init__(N=input_dim)
            self.non_local_block = SwinBlock(
                input_dim, input_dim, head_dim, window_size, drop_path
            )
        else:
            super().__init__(N=inter_dim)
            self.non_local_block = SwinBlock(
                inter_dim, inter_dim, head_dim, window_size, drop_path
            )
            self.in_conv = _conv1x1(input_dim, inter_dim)
            self.out_conv = _conv1x1(inter_dim, output_dim)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        value = self.in_conv(value)
        identity = value
        non_local = self.non_local_block(value)
        a = self.conv_a(value)
        b = self.conv_b(non_local)
        output = a * torch.sigmoid(b)
        output += identity
        return self.out_conv(output)


class CheckboardMaskedConv2d(nn.Conv2d):
    """Checkerboard context convolution without mutating stored weights."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.register_buffer("mask", torch.zeros_like(self.weight.data))
        self.mask[:, :, 0::2, 1::2] = 1
        self.mask[:, :, 1::2, 0::2] = 1

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return functional.conv2d(
            value,
            self.weight * self.mask,
            self.bias,
            self.stride,
            self.padding,
            self.dilation,
            self.groups,
        )


@register_model("mambaic")
class MambaIC(CompressionModel):
    """Released MambaIC reimplementation architecture (MSE lambda=0.025)."""

    def __init__(
        self,
        depths: Sequence[int] = (2, 2, 9, 2),
        drop_path_rate: float = 0.1,
        N: int = 128,
        M: int = 320,
        num_slices: int = 5,
        max_support_slices: int = 5,
        **_: object,
    ) -> None:
        super().__init__()
        depths = tuple(int(depth) for depth in depths)
        if len(depths) != 4:
            raise ValueError("MambaIC expects exactly four transform depth stages.")
        if num_slices != 5:
            raise ValueError(
                "The released MambaIC checkpoint requires five latent slices."
            )
        if M % num_slices:
            raise ValueError("MambaIC M must be divisible by num_slices.")

        self.depths = list(depths)
        self.N = N
        self.window_size = 8
        self.num_slices = num_slices
        self.max_support_slices = max_support_slices
        self.M = M
        paths = [item.item() for item in torch.linspace(0, drop_path_rate, sum(depths))]
        channels_per_slice = M // num_slices

        def vss(hidden_dim: int, path_index: int) -> VSSBlock:
            return VSSBlock(
                hidden_dim=hidden_dim,
                drop_path=paths[path_index],
                norm_layer=nn.LayerNorm,
                ssm_d_state=16,
                ssm_ratio=2.0,
                ssm_dt_rank="auto",
                ssm_conv=3,
                ssm_conv_bias=True,
                ssm_drop_rate=0.0,
                ssm_init="v0",
                forward_type="v2",
            )

        down_1 = [vss(2 * N, index) for index in range(depths[0])]
        down_1.append(conv(2 * N, 2 * N, kernel_size=3, stride=2))
        down_2 = [vss(2 * N, index + depths[0]) for index in range(depths[1])]
        down_2.append(conv(2 * N, 2 * N, kernel_size=3, stride=2))
        down_3 = [
            vss(2 * N, index + depths[0] + depths[1]) for index in range(depths[2])
        ]
        down_3.append(conv(2 * N, M, kernel_size=3, stride=2))
        self.g_a = nn.Sequential(
            conv(3, 2 * N, kernel_size=5, stride=2), *down_1, *down_2, *down_3
        )

        hyper_down = [
            vss(2 * N, index + depths[0] + depths[1] + depths[2])
            for index in range(depths[3])
        ]
        hyper_down.append(conv(2 * N, 192, kernel_size=3, stride=2))
        self.h_a = nn.Sequential(conv(M, 2 * N, kernel_size=3, stride=2), *hyper_down)

        reversed_depths = tuple(reversed(depths))
        hyper_up_mean = [vss(2 * N, index) for index in range(reversed_depths[0])]
        hyper_up_mean.append(deconv(2 * N, M, kernel_size=3, stride=2))
        self.h_mean_s = nn.Sequential(
            deconv(192, 2 * N, kernel_size=3, stride=2), *hyper_up_mean
        )
        hyper_up_scale = [vss(2 * N, index) for index in range(reversed_depths[0])]
        hyper_up_scale.append(deconv(2 * N, M, kernel_size=3, stride=2))
        self.h_scale_s = nn.Sequential(
            deconv(192, 2 * N, kernel_size=3, stride=2), *hyper_up_scale
        )

        up_1 = [
            vss(2 * N, index + reversed_depths[0])
            for index in range(reversed_depths[1])
        ]
        up_1.append(deconv(2 * N, 2 * N, kernel_size=3, stride=2))
        up_2 = [
            vss(2 * N, index + reversed_depths[0] + reversed_depths[1])
            for index in range(reversed_depths[2])
        ]
        up_2.append(deconv(2 * N, 2 * N, kernel_size=3, stride=2))
        up_3 = [
            vss(
                2 * N,
                index + reversed_depths[0] + reversed_depths[1] + reversed_depths[2],
            )
            for index in range(reversed_depths[3])
        ]
        up_3.append(deconv(2 * N, 3, kernel_size=5, stride=2))
        self.g_s = nn.Sequential(
            deconv(M, 2 * N, kernel_size=3, stride=2), *up_1, *up_2, *up_3
        )

        self.atten_mean = nn.ModuleList(
            nn.Sequential(
                SWAtten(
                    M + channels_per_slice * min(index, 5),
                    M + channels_per_slice * min(index, 5),
                    16,
                    self.window_size,
                    0,
                    inter_dim=128,
                )
            )
            for index in range(num_slices)
        )
        self.atten_scale = nn.ModuleList(
            nn.Sequential(
                SWAtten(
                    M + channels_per_slice * min(index, 5),
                    M + channels_per_slice * min(index, 5),
                    16,
                    self.window_size,
                    0,
                    inter_dim=128,
                )
            )
            for index in range(num_slices)
        )

        def transform(in_channels: int, out_channels: int) -> nn.Sequential:
            return nn.Sequential(
                conv(in_channels, 224, stride=1, kernel_size=3),
                nn.GELU(),
                conv(224, 128, stride=1, kernel_size=3),
                nn.GELU(),
                conv(128, out_channels, stride=1, kernel_size=3),
            )

        self.cc_mean_transforms = nn.ModuleList(
            transform(M + channels_per_slice * min(index, 5), channels_per_slice)
            for index in range(num_slices)
        )
        self.cc_scale_transforms = nn.ModuleList(
            transform(M + channels_per_slice * min(index, 5), channels_per_slice)
            for index in range(num_slices)
        )
        self.lrp_transforms = nn.ModuleList(
            transform(M + channels_per_slice * min(index + 1, 6), channels_per_slice)
            for index in range(num_slices)
        )
        self.anchor_atten_mean = nn.ModuleList(
            nn.Sequential(
                SWAtten(
                    channels_per_slice,
                    channels_per_slice,
                    16,
                    self.window_size,
                    0,
                    inter_dim=128,
                )
            )
            for _ in range(num_slices)
        )
        self.anchor_atten_scale = nn.ModuleList(
            nn.Sequential(
                SWAtten(
                    channels_per_slice,
                    channels_per_slice,
                    16,
                    self.window_size,
                    0,
                    inter_dim=128,
                )
            )
            for _ in range(num_slices)
        )

        context_depths = (2, 2, 2, 2, 2)
        context_paths = [
            item.item()
            for item in torch.linspace(0, drop_path_rate, sum(context_depths))
        ]

        def context_stage(index: int, in_channels: int) -> nn.Sequential:
            offset = sum(context_depths[:index])
            blocks = [
                VSSBlock(
                    hidden_dim=in_channels,
                    drop_path=context_paths[offset + block],
                    norm_layer=nn.LayerNorm,
                    ssm_d_state=16,
                    ssm_ratio=2.0,
                    ssm_dt_rank="auto",
                    ssm_conv=3,
                    ssm_conv_bias=True,
                    ssm_drop_rate=0.0,
                    ssm_init="v0",
                    forward_type="v2",
                )
                for block in range(context_depths[index])
            ]
            blocks.append(
                conv(in_channels, 2 * channels_per_slice, kernel_size=3, stride=1)
            )
            return nn.Sequential(*blocks)

        self.context_vss_1 = context_stage(0, 2 * M + 2 * channels_per_slice)
        self.context_vss_2 = context_stage(1, 2 * M + 4 * channels_per_slice)
        self.context_vss_3 = context_stage(2, 2 * M + 4 * channels_per_slice)
        self.context_vss_4 = context_stage(3, 2 * M + 4 * channels_per_slice)
        self.context_vss_5 = context_stage(4, 2 * M + 4 * channels_per_slice)
        # The author checkpoint intentionally contains both alias namespaces.
        self.context_vss = nn.ModuleList(
            (
                self.context_vss_1,
                self.context_vss_2,
                self.context_vss_3,
                self.context_vss_4,
                self.context_vss_5,
            )
        )
        self.context_prediction = nn.ModuleList(
            CheckboardMaskedConv2d(
                channels_per_slice,
                2 * channels_per_slice,
                kernel_size=5,
                padding=2,
                stride=1,
            )
            for _ in range(num_slices)
        )

        self.entropy_bottleneck = EntropyBottleneck(192)
        self.gaussian_conditional = GaussianConditional(None)

    def update(
        self, scale_table: torch.Tensor | None = None, force: bool = False
    ) -> bool:
        if scale_table is None:
            scale_table = get_scale_table()
        updated = self.gaussian_conditional.update_scale_table(scale_table, force=force)
        updated |= self.entropy_bottleneck.update(force=force)
        return updated

    @classmethod
    def from_state_dict(cls, state_dict: dict[str, torch.Tensor]) -> "MambaIC":
        model = cls(
            N=state_dict["g_a.0.weight"].shape[0] // 2,
            M=state_dict["g_a.6.weight"].shape[0],
        )
        model.load_state_dict(state_dict)
        return model

    def _slice_parameters(
        self,
        slice_index: int,
        latent_means: torch.Tensor,
        latent_scales: torch.Tensor,
        reconstructed_slices: list[torch.Tensor],
        y_shape: tuple[int, int],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        support_slices = (
            reconstructed_slices
            if self.max_support_slices < 0
            else reconstructed_slices[: self.max_support_slices]
        )
        mean_support = torch.cat([latent_means, *support_slices], dim=1)
        mean_support = self.atten_mean[slice_index](mean_support)
        mean = self.cc_mean_transforms[slice_index](mean_support)[
            :, :, : y_shape[0], : y_shape[1]
        ]
        scale_support = torch.cat([latent_scales, *support_slices], dim=1)
        scale_support = self.atten_scale[slice_index](scale_support)
        scale = self.cc_scale_transforms[slice_index](scale_support)[
            :, :, : y_shape[0], : y_shape[1]
        ]
        if slice_index == 0:
            support = torch.cat([latent_means, latent_scales], dim=1)
        else:
            support = torch.cat([mean, scale, latent_means, latent_scales], dim=1)
        return mean_support, support, mean, scale

    @staticmethod
    def _split_anchor_non_anchor(
        value: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        anchor = torch.zeros_like(value)
        non_anchor = torch.zeros_like(value)
        anchor[:, :, 0::2, 0::2] = value[:, :, 0::2, 0::2]
        anchor[:, :, 1::2, 1::2] = value[:, :, 1::2, 1::2]
        non_anchor[:, :, 0::2, 1::2] = value[:, :, 0::2, 1::2]
        non_anchor[:, :, 1::2, 0::2] = value[:, :, 1::2, 0::2]
        return anchor, non_anchor

    @staticmethod
    def _ste_round(value: torch.Tensor) -> torch.Tensor:
        return torch.round(value) - value.detach() + value

    def _context_parameters(
        self,
        slice_index: int,
        anchor_context: torch.Tensor,
        support: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        means, scales = self.context_vss[slice_index](
            torch.cat([anchor_context, support], dim=1)
        ).chunk(2, dim=1)
        return (
            self.anchor_atten_mean[slice_index](means),
            self.anchor_atten_scale[slice_index](scales),
        )

    @staticmethod
    def _anchor_tensor_from_compact(
        compact: torch.Tensor, height: int, width: int
    ) -> torch.Tensor:
        result = compact.new_zeros((compact.size(0), compact.size(1), height, width))
        result[:, :, 0::2, 0::2] = compact[:, :, 0::2, :]
        result[:, :, 1::2, 1::2] = compact[:, :, 1::2, :]
        return result

    @staticmethod
    def _non_anchor_tensor_from_compact(
        compact: torch.Tensor, height: int, width: int
    ) -> torch.Tensor:
        result = compact.new_zeros((compact.size(0), compact.size(1), height, width))
        result[:, :, 0::2, 1::2] = compact[:, :, 0::2, :]
        result[:, :, 1::2, 0::2] = compact[:, :, 1::2, :]
        return result

    @staticmethod
    def _compact_anchor(value: torch.Tensor) -> torch.Tensor:
        result = value.new_zeros(
            (value.size(0), value.size(1), value.size(2), value.size(3) // 2)
        )
        result[:, :, 0::2, :] = value[:, :, 0::2, 0::2]
        result[:, :, 1::2, :] = value[:, :, 1::2, 1::2]
        return result

    @staticmethod
    def _compact_non_anchor(value: torch.Tensor) -> torch.Tensor:
        result = value.new_zeros(
            (value.size(0), value.size(1), value.size(2), value.size(3) // 2)
        )
        result[:, :, 0::2, :] = value[:, :, 0::2, 1::2]
        result[:, :, 1::2, :] = value[:, :, 1::2, 0::2]
        return result

    def forward(
        self, x: torch.Tensor
    ) -> dict[str, torch.Tensor | dict[str, torch.Tensor]]:
        y = self.g_a(x)
        batch, channels, height, width = y.shape
        y_shape = (height, width)
        z = self.h_a(y)
        _, z_likelihoods = self.entropy_bottleneck(z)
        z_offset = self.entropy_bottleneck._get_medians()
        z_hat = (
            torch.round(z - z_offset)
            - (z - z_offset).detach()
            + (z - z_offset)
            + z_offset
        )
        latent_scales = self.h_scale_s(z_hat)
        latent_means = self.h_mean_s(z_hat)

        anchor, non_anchor = self._split_anchor_non_anchor(y)
        y_slices = y.chunk(self.num_slices, 1)
        anchor_slices = anchor.chunk(self.num_slices, 1)
        non_anchor_slices = non_anchor.chunk(self.num_slices, 1)
        context_slices = torch.zeros(
            batch, channels * 2, height, width, dtype=y.dtype, device=y.device
        ).chunk(self.num_slices, 1)
        y_hat_slices: list[torch.Tensor] = []
        y_hat_for_synthesis: list[torch.Tensor] = []
        y_likelihoods: list[torch.Tensor] = []

        for index, y_slice in enumerate(y_slices):
            mean_support, support, _, _ = self._slice_parameters(
                index, latent_means, latent_scales, y_hat_slices, y_shape
            )
            means_anchor, scales_anchor = self._context_parameters(
                index, context_slices[index], support
            )
            scales_hat = torch.zeros_like(y_slice)
            means_hat = torch.zeros_like(y_slice)
            scales_hat[:, :, 0::2, 0::2] = scales_anchor[:, :, 0::2, 0::2]
            scales_hat[:, :, 1::2, 1::2] = scales_anchor[:, :, 1::2, 1::2]
            means_hat[:, :, 0::2, 0::2] = means_anchor[:, :, 0::2, 0::2]
            means_hat[:, :, 1::2, 1::2] = means_anchor[:, :, 1::2, 1::2]

            anchor_quantized = (
                self._ste_round(anchor_slices[index] - means_anchor) + means_anchor
            )
            anchor_quantized[:, :, 0::2, 1::2] = 0
            anchor_quantized[:, :, 1::2, 0::2] = 0
            anchor_for_synthesis = anchor_quantized.clone()

            masked_context = self.context_prediction[index](anchor_quantized)
            means_non_anchor, scales_non_anchor = self._context_parameters(
                index, masked_context, support
            )
            scales_hat[:, :, 0::2, 1::2] = scales_non_anchor[:, :, 0::2, 1::2]
            scales_hat[:, :, 1::2, 0::2] = scales_non_anchor[:, :, 1::2, 0::2]
            means_hat[:, :, 0::2, 1::2] = means_non_anchor[:, :, 0::2, 1::2]
            means_hat[:, :, 1::2, 0::2] = means_non_anchor[:, :, 1::2, 0::2]
            _, likelihood = self.gaussian_conditional(
                y_slice, scales_hat, means=means_hat
            )

            non_anchor_quantized = (
                self._ste_round(non_anchor_slices[index] - means_non_anchor)
                + means_non_anchor
            )
            non_anchor_quantized[:, :, 0::2, 0::2] = 0
            non_anchor_quantized[:, :, 1::2, 1::2] = 0
            non_anchor_for_synthesis = non_anchor_quantized.clone()

            y_hat_slice = anchor_quantized + non_anchor_quantized
            y_hat_slice_for_synthesis = anchor_for_synthesis + non_anchor_for_synthesis
            lrp = 0.5 * torch.tanh(
                self.lrp_transforms[index](
                    torch.cat([mean_support, y_hat_slice], dim=1)
                )
            )
            y_hat_slice = y_hat_slice + lrp
            y_hat_slice_for_synthesis = y_hat_slice_for_synthesis + lrp
            y_hat_slices.append(y_hat_slice)
            y_hat_for_synthesis.append(y_hat_slice_for_synthesis)
            y_likelihoods.append(likelihood)

        y_hat = torch.cat(y_hat_for_synthesis, dim=1)
        return {
            "x_hat": self.g_s(y_hat),
            "likelihoods": {"y": torch.cat(y_likelihoods, dim=1), "z": z_likelihoods},
            "y": y,
            "z": z,
        }

    def compress(self, x: torch.Tensor) -> dict[str, object]:
        y = self.g_a(x)
        batch, channels, height, width = y.shape
        y_shape = (height, width)
        z = self.h_a(y)
        z_strings = self.entropy_bottleneck.compress(z)
        z_hat = self.entropy_bottleneck.decompress(z_strings, z.shape[-2:])
        latent_scales = self.h_scale_s(z_hat)
        latent_means = self.h_mean_s(z_hat)
        y_slices = y.chunk(self.num_slices, 1)
        context_slices = torch.zeros(
            batch, channels * 2, height, width, dtype=y.dtype, device=y.device
        ).chunk(self.num_slices, 1)
        y_hat_slices: list[torch.Tensor] = []
        y_strings: list[list[list[bytes]]] = []

        for index, y_slice in enumerate(y_slices):
            mean_support, support, _, _ = self._slice_parameters(
                index, latent_means, latent_scales, y_hat_slices, y_shape
            )
            means_anchor, scales_anchor = self._context_parameters(
                index, context_slices[index], support
            )
            anchor_values = self._compact_anchor(y_slice)
            anchor_means = self._compact_anchor(means_anchor)
            anchor_scales = self._compact_anchor(scales_anchor)
            anchor_indexes = self.gaussian_conditional.build_indexes(anchor_scales)
            anchor_strings = self.gaussian_conditional.compress(
                anchor_values, anchor_indexes, means=anchor_means
            )
            anchor_quantized = self.gaussian_conditional.decompress(
                anchor_strings, anchor_indexes, means=anchor_means
            )
            anchor_decoded = self._anchor_tensor_from_compact(
                anchor_quantized, height, width
            )

            masked_context = self.context_prediction[index](anchor_decoded)
            means_non_anchor, scales_non_anchor = self._context_parameters(
                index, masked_context, support
            )
            non_anchor_values = self._compact_non_anchor(y_slice)
            non_anchor_means = self._compact_non_anchor(means_non_anchor)
            non_anchor_scales = self._compact_non_anchor(scales_non_anchor)
            non_anchor_indexes = self.gaussian_conditional.build_indexes(
                non_anchor_scales
            )
            non_anchor_strings = self.gaussian_conditional.compress(
                non_anchor_values, non_anchor_indexes, means=non_anchor_means
            )
            non_anchor_quantized = self.gaussian_conditional.decompress(
                non_anchor_strings, non_anchor_indexes, means=non_anchor_means
            )
            non_anchor_decoded = self._non_anchor_tensor_from_compact(
                non_anchor_quantized, height, width
            )
            y_hat_slice = anchor_decoded + non_anchor_decoded
            lrp = 0.5 * torch.tanh(
                self.lrp_transforms[index](
                    torch.cat([mean_support, y_hat_slice], dim=1)
                )
            )
            y_hat_slices.append(y_hat_slice + lrp)
            y_strings.append([anchor_strings, non_anchor_strings])

        return {"strings": [y_strings, z_strings], "shape": z.shape[-2:]}

    def decompress(
        self, strings: list[object], shape: tuple[int, int]
    ) -> dict[str, torch.Tensor]:
        if not isinstance(strings, list) or len(strings) != 2:
            raise ValueError(
                "MambaIC bitstreams must contain y slice streams and z streams."
            )
        z_hat = self.entropy_bottleneck.decompress(strings[1], shape)
        batch = z_hat.size(0)
        latent_scales = self.h_scale_s(z_hat)
        latent_means = self.h_mean_s(z_hat)
        height, width = z_hat.shape[2] * 4, z_hat.shape[3] * 4
        y_strings = strings[0]
        if not isinstance(y_strings, list) or len(y_strings) != self.num_slices:
            raise ValueError("MambaIC bitstream has an unexpected number of y slices.")
        context_slices = torch.zeros(
            batch,
            self.M * 2,
            height,
            width,
            dtype=z_hat.dtype,
            device=z_hat.device,
        ).chunk(self.num_slices, 1)
        y_hat_slices: list[torch.Tensor] = []

        for index in range(self.num_slices):
            mean_support, support, _, _ = self._slice_parameters(
                index, latent_means, latent_scales, y_hat_slices, (height, width)
            )
            means_anchor, scales_anchor = self._context_parameters(
                index, context_slices[index], support
            )
            anchor_means = self._compact_anchor(means_anchor)
            anchor_scales = self._compact_anchor(scales_anchor)
            anchor_indexes = self.gaussian_conditional.build_indexes(anchor_scales)
            slice_streams = y_strings[index]
            if not isinstance(slice_streams, list) or len(slice_streams) != 2:
                raise ValueError(
                    "MambaIC y slice must contain anchor and non-anchor streams."
                )
            anchor_quantized = self.gaussian_conditional.decompress(
                slice_streams[0], anchor_indexes, means=anchor_means
            )
            anchor_decoded = self._anchor_tensor_from_compact(
                anchor_quantized, height, width
            )

            masked_context = self.context_prediction[index](anchor_decoded)
            means_non_anchor, scales_non_anchor = self._context_parameters(
                index, masked_context, support
            )
            non_anchor_means = self._compact_non_anchor(means_non_anchor)
            non_anchor_scales = self._compact_non_anchor(scales_non_anchor)
            non_anchor_indexes = self.gaussian_conditional.build_indexes(
                non_anchor_scales
            )
            non_anchor_quantized = self.gaussian_conditional.decompress(
                slice_streams[1], non_anchor_indexes, means=non_anchor_means
            )
            non_anchor_decoded = self._non_anchor_tensor_from_compact(
                non_anchor_quantized, height, width
            )
            y_hat_slice = anchor_decoded + non_anchor_decoded
            lrp = 0.5 * torch.tanh(
                self.lrp_transforms[index](
                    torch.cat([mean_support, y_hat_slice], dim=1)
                )
            )
            y_hat_slices.append(y_hat_slice + lrp)

        return {"x_hat": self.g_s(torch.cat(y_hat_slices, dim=1)).clamp_(0, 1)}
