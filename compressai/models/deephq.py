# SPDX-License-Identifier: LicenseRef-DeepHQ-Research-NonCommercial
#
# DeepHQ phase-3 compatibility model.
#
# The hierarchical quantizer and progressive float-CDF transport are derived
# from Jooyoung Lee, Se Yoon Jeong, and Munchurl Kim's public DeepHQ source
# release (revision f90a08946ec7c857eef9873bdedbfcdfcbc6f7f4). Those DeepHQ
# extensions are usable and redistributable for research and non-commercial
# purposes only. The complete upstream notice is retained in
# ``licenses/DeepHQ-LICENSE``. The surrounding CompressAI primitives retain
# their own licenses.
"""DeepHQ phase-3 progressive image-compression compatibility model.

The released checkpoint has one TCM transform and eight nested latent
quantization layers. Its progressive transport is intentionally not converted
to CompressAI rANS: each selected latent symbol uses DeepHQ's floating-CDF
``torchac`` stream. The optional dependency is imported only by actual coding,
so ordinary model construction and likelihood estimation remain usable without
it.
"""

from __future__ import annotations

import math

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as functional

from torch import Tensor

from compressai.entropy_models import EntropyBottleneck, GaussianConditional
from compressai.layers import (
    AttentionBlock,
    ResidualBlock,
    ResidualBlockUpsample,
    ResidualBlockWithStride,
    conv3x3,
    subpel_conv3x3,
)
from compressai.models.base import CompressionModel, get_scale_table
from compressai.models.utils import conv, update_registered_buffers
from compressai.registry import register_model

__all__ = ["DeepHQ"]


class _DropPath(nn.Module):
    """State-free stochastic depth matching the released inference behavior."""

    def __init__(self, probability: float = 0.0) -> None:
        super().__init__()
        self.probability = float(probability)

    def forward(self, value: Tensor) -> Tensor:
        if self.probability == 0.0 or not self.training:
            return value
        keep_probability = 1.0 - self.probability
        shape = (value.shape[0],) + (1,) * (value.ndim - 1)
        random_tensor = keep_probability + torch.rand(
            shape, dtype=value.dtype, device=value.device
        )
        return value.div(keep_probability) * random_tensor.floor_()


def _conv1x1(in_channels: int, out_channels: int, stride: int = 1) -> nn.Conv2d:
    return nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride)


class _WMSA(nn.Module):
    """Released DeepHQ window attention with tensor-native reshapes.

    Attribute names intentionally retain the author checkpoint layout. The
    dynamic pad is in :class:`_SwinBlock`, not here, so weights and ordinary
    divisible-window arithmetic remain source-compatible.
    """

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
        if attention_type not in {"W", "SW"}:
            raise ValueError(f"Unsupported window-attention type: {attention_type!r}")
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.head_dim = int(head_dim)
        self.scale = self.head_dim**-0.5
        self.n_heads = self.input_dim // self.head_dim
        self.window_size = int(window_size)
        self.type = attention_type
        self.embedding_layer = nn.Linear(self.input_dim, 3 * self.input_dim, bias=True)
        self.relative_position_params = nn.Parameter(
            torch.zeros(
                (2 * self.window_size - 1) * (2 * self.window_size - 1),
                self.n_heads,
            )
        )
        self.linear = nn.Linear(self.input_dim, self.output_dim)
        nn.init.trunc_normal_(self.relative_position_params, std=0.02)
        self.relative_position_params = nn.Parameter(
            self.relative_position_params.view(
                2 * self.window_size - 1,
                2 * self.window_size - 1,
                self.n_heads,
            )
            .transpose(1, 2)
            .transpose(0, 1)
        )

    def _relative_embedding(self) -> Tensor:
        coordinates = torch.arange(
            self.window_size, device=self.relative_position_params.device
        )
        row, column = torch.meshgrid(coordinates, coordinates, indexing="ij")
        points = torch.stack((row.reshape(-1), column.reshape(-1)), dim=-1)
        relation = points[:, None, :] - points[None, :, :] + self.window_size - 1
        return self.relative_position_params[:, relation[..., 0], relation[..., 1]]

    def _attention_mask(self, height_windows: int, width_windows: int) -> Tensor:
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

    def forward(self, value: Tensor) -> Tensor:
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
        similarity = similarity + self._relative_embedding().reshape(
            self.n_heads, 1, 1, window**2, window**2
        )
        if self.type != "W":
            similarity = similarity.masked_fill_(
                self._attention_mask(height_windows, width_windows), float("-inf")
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


class _Block(nn.Module):
    """One released regular or shifted DeepHQ Swin block."""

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
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.type = attention_type
        self.ln1 = nn.LayerNorm(input_dim)
        self.msa = _WMSA(input_dim, input_dim, head_dim, window_size, attention_type)
        self.drop_path = _DropPath(drop_path) if drop_path > 0 else nn.Identity()
        self.ln2 = nn.LayerNorm(input_dim)
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, 4 * input_dim),
            nn.GELU(),
            nn.Linear(4 * input_dim, output_dim),
        )

    def forward(self, value: Tensor) -> Tensor:
        value = value + self.drop_path(self.msa(self.ln1(value)))
        return value + self.drop_path(self.mlp(self.ln2(value)))


class _SwinBlock(nn.Module):
    """Two DeepHQ window blocks with the required dynamic compatibility pad.

    The released source directly rearranges a 9x9 hyper-synthesis feature map
    into 8x8 windows, which raises at runtime on the card's 128-aligned
    protocol. Padding the attention-only feature map on the trailing edges and
    cropping it afterwards is the minimal compatibility change: all weights,
    transform geometry, latent values, and the divisible-window path remain
    unchanged.
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        head_dim: int,
        window_size: int,
        drop_path: float,
    ) -> None:
        super().__init__()
        self.block_1 = _Block(
            input_dim, output_dim, head_dim, window_size, drop_path, attention_type="W"
        )
        self.block_2 = _Block(
            input_dim, output_dim, head_dim, window_size, drop_path, attention_type="SW"
        )
        self.window_size = int(window_size)

    def forward(self, value: Tensor) -> Tensor:
        height, width = value.shape[-2:]
        pad_height = (-height) % self.window_size
        pad_width = (-width) % self.window_size
        if pad_height or pad_width:
            value = functional.pad(value, (0, pad_width, 0, pad_height))
        value = value.permute(0, 2, 3, 1)
        value = self.block_1(value)
        value = self.block_2(value)
        return value.permute(0, 3, 1, 2)[..., :height, :width]


class _ConvTransBlock(nn.Module):
    """Released TCM mixed convolution/transformer block."""

    def __init__(
        self,
        conv_dim: int,
        trans_dim: int,
        head_dim: int,
        window_size: int,
        drop_path: float,
        attention_type: str = "W",
    ) -> None:
        super().__init__()
        self.conv_dim = int(conv_dim)
        self.trans_dim = int(trans_dim)
        self.head_dim = int(head_dim)
        self.window_size = int(window_size)
        self.drop_path = float(drop_path)
        self.type = attention_type
        self.trans_block = _Block(
            self.trans_dim,
            self.trans_dim,
            self.head_dim,
            self.window_size,
            self.drop_path,
            attention_type,
        )
        total = self.conv_dim + self.trans_dim
        self.conv1_1 = nn.Conv2d(total, total, 1, 1, 0, bias=True)
        self.conv1_2 = nn.Conv2d(total, total, 1, 1, 0, bias=True)
        self.conv_block = ResidualBlock(self.conv_dim, self.conv_dim)

    def forward(self, value: Tensor) -> Tensor:
        conv_value, trans_value = torch.split(
            self.conv1_1(value), (self.conv_dim, self.trans_dim), dim=1
        )
        conv_value = self.conv_block(conv_value) + conv_value
        trans_value = self.trans_block(trans_value.permute(0, 2, 3, 1))
        trans_value = trans_value.permute(0, 3, 1, 2)
        residual = self.conv1_2(torch.cat((conv_value, trans_value), dim=1))
        return value + residual


class _SWAtten(AttentionBlock):
    """DeepHQ's source-compatible attention wrapper."""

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
            self.non_local_block = _SwinBlock(
                input_dim, input_dim, head_dim, window_size, drop_path
            )
        else:
            super().__init__(N=inter_dim)
            self.non_local_block = _SwinBlock(
                inter_dim, inter_dim, head_dim, window_size, drop_path
            )
            self.in_conv = _conv1x1(input_dim, inter_dim)
            self.out_conv = _conv1x1(inter_dim, output_dim)

    def forward(self, value: Tensor) -> Tensor:
        value = self.in_conv(value)
        identity = value
        non_local = self.non_local_block(value)
        output = self.conv_a(value) * torch.sigmoid(self.conv_b(non_local))
        return self.out_conv(output + identity)


class _ImportanceMap(nn.Module):
    """Released phase-3 importance predictor with checkpoint-compatible keys."""

    def __init__(self, N: int, M: int) -> None:
        super().__init__()
        self.deconv1 = nn.ConvTranspose2d(
            N, N, kernel_size=3, stride=2, padding=1, output_padding=1
        )
        self.relu1 = nn.ReLU(inplace=True)
        self.deconv2 = nn.ConvTranspose2d(
            N, N * 3 // 2, kernel_size=3, stride=2, padding=1, output_padding=1
        )
        self.relu2 = nn.ReLU(inplace=True)
        self.conv_out = nn.Conv2d(N * 3 // 2, M, kernel_size=3, stride=1, padding=1)

    def forward(self, value: Tensor) -> Tensor:
        value = self.relu1(self.deconv1(value))
        value = self.relu2(self.deconv2(value))
        value = self.conv_out(value) + 5.0
        return torch.sigmoid(torch.clamp(value, -20.0, 20.0))

    def coding_forward(self, value: Tensor) -> Tensor:
        """Produce the coding-compatible importance map reproducibly.

        The same rounded masks drive rate estimation and every progressive
        float-CDF symbol.  All three paths therefore share this evaluation so
        encoder and decoder remain synchronized after arbitrary image shapes.
        """

        value = self.relu1(_coding_conv_transpose2d(self.deconv1, value))
        value = self.relu2(_coding_conv_transpose2d(self.deconv2, value))
        value = self.conv_out(value) + 5.0
        return torch.sigmoid(torch.clamp(value, -20.0, 20.0))


def _coding_conv_transpose2d(
    module: nn.ConvTranspose2d, value: Tensor
) -> Tensor:
    """Evaluate a coding deconvolution through zero insertion and ``conv2d``.

    CUDA's transposed-convolution implementation can retain tiny
    shape-dependent numerical differences between the encoder and decoder
    passes.  For DeepHQ, those values are rounded into progressive masks, so a
    few ULPs can select a different float-CDF stream.  This algebraically
    equivalent path preserves the learned weights and bias without changing
    global or point-level cuDNN behavior.
    """

    if module.groups != 1:
        raise RuntimeError("DeepHQ coding deconvolution expects one group.")

    stride_height, stride_width = module.stride
    output_padding_height, output_padding_width = module.output_padding
    height, width = value.shape[-2:]
    expanded = value.new_zeros(
        value.shape[0],
        value.shape[1],
        (height - 1) * stride_height + 1 + output_padding_height,
        (width - 1) * stride_width + 1 + output_padding_width,
    )
    expanded[:, :, ::stride_height, ::stride_width] = value

    kernel_height, kernel_width = module.kernel_size
    dilation_height, dilation_width = module.dilation
    padding = (
        dilation_height * (kernel_height - 1) - module.padding[0],
        dilation_width * (kernel_width - 1) - module.padding[1],
    )
    weight = module.weight.permute(1, 0, 2, 3).flip((-2, -1))
    return functional.conv2d(
        expanded,
        weight,
        module.bias,
        stride=1,
        padding=padding,
        dilation=module.dilation,
    )


def _require_torchac() -> Any:
    try:
        import torchac
    except ModuleNotFoundError as error:
        raise ModuleNotFoundError(
            "DeepHQ actual coding requires torchac. Install the isolated "
            "'lic-deephq' UV group before calling compress() or decompress()."
        ) from error
    return torchac


@register_model("deephq")
@register_model("deephq-phase3")
class DeepHQ(CompressionModel):
    """Released DeepHQ phase-3 MSE model with an eight-level prefix curve.

    The public phase-3 checkpoint is tied to the exact N=128/M=320,
    single-slice architecture. Each quality label selects a cumulative prefix
    of the same standard artifact through :meth:`configure_runtime`.
    """

    levels = 8
    input_multiple = 128

    def __init__(
        self,
        config: Sequence[int] = (2, 2, 2, 2, 2, 2),
        head_dim: Sequence[int] = (8, 16, 32, 32, 16, 8),
        drop_path_rate: float = 0.0,
        N: int = 128,
        M: int = 320,
        num_slices: int = 1,
        max_support_slices: int = 5,
        **_: object,
    ) -> None:
        # DeepHQ's hyperlatent has 192 channels, not the image-transform N.
        # Construct that checkpoint-compatible bottleneck explicitly below
        # instead of using CompressionModel's deprecated convenience argument.
        super().__init__()
        config = tuple(int(value) for value in config)
        head_dim = tuple(int(value) for value in head_dim)
        if config != (2, 2, 2, 2, 2, 2):
            raise ValueError(
                "The released DeepHQ phase-3 checkpoint requires config=(2,)*6."
            )
        if head_dim != (8, 16, 32, 32, 16, 8):
            raise ValueError(
                "The released DeepHQ phase-3 checkpoint requires its fixed head_dim."
            )
        if (N, M, num_slices, max_support_slices) != (128, 320, 1, 5):
            raise ValueError(
                "The released DeepHQ phase-3 checkpoint requires "
                "N=128, M=320, num_slices=1, max_support_slices=5."
            )

        self.config = config
        self.head_dim = head_dim
        self.window_size = 8
        self.num_slices = int(num_slices)
        self.max_support_slices = int(max_support_slices)
        self.N = int(N)
        self.M = int(M)
        drop_paths = torch.linspace(0, float(drop_path_rate), sum(config)).tolist()

        def stage(depth: int, head: int, tail: nn.Module) -> list[nn.Module]:
            return [
                _ConvTransBlock(
                    N,
                    N,
                    head,
                    self.window_size,
                    float(drop_paths[index]),
                    "W" if index % 2 == 0 else "SW",
                )
                for index in range(depth)
            ] + [tail]

        self.m_down1 = stage(
            config[0], head_dim[0], ResidualBlockWithStride(2 * N, 2 * N, 2)
        )
        self.m_down2 = stage(
            config[1], head_dim[1], ResidualBlockWithStride(2 * N, 2 * N, 2)
        )
        self.m_down3 = stage(config[2], head_dim[2], conv3x3(2 * N, M, stride=2))
        self.m_up1 = stage(
            config[3], head_dim[3], ResidualBlockUpsample(2 * N, 2 * N, 2)
        )
        self.m_up2 = stage(
            config[4], head_dim[4], ResidualBlockUpsample(2 * N, 2 * N, 2)
        )
        self.m_up3 = stage(config[5], head_dim[5], subpel_conv3x3(2 * N, 3, 2))

        self.g_a = nn.Sequential(
            ResidualBlockWithStride(3, 2 * N, 2),
            *self.m_down1,
            *self.m_down2,
            *self.m_down3,
        )
        self.g_s = nn.Sequential(
            ResidualBlockUpsample(M, 2 * N, 2),
            *self.m_up1,
            *self.m_up2,
            *self.m_up3,
        )

        self.ha_down1 = [
            _ConvTransBlock(N, N, 32, 4, 0.0, "W" if index % 2 == 0 else "SW")
            for index in range(config[0])
        ] + [conv3x3(2 * N, 192, stride=2)]
        self.h_a = nn.Sequential(ResidualBlockWithStride(M, 2 * N, 2), *self.ha_down1)

        self.hs_up1 = [
            _ConvTransBlock(N, N, 32, 4, 0.0, "W" if index % 2 == 0 else "SW")
            for index in range(config[3])
        ] + [subpel_conv3x3(2 * N, M, 2)]
        self.h_mean_s = nn.Sequential(
            ResidualBlockUpsample(192, 2 * N, 2), *self.hs_up1
        )

        self.hs_up2 = [
            _ConvTransBlock(N, N, 32, 4, 0.0, "W" if index % 2 == 0 else "SW")
            for index in range(config[3])
        ] + [subpel_conv3x3(2 * N, M, 2)]
        self.h_scale_s = nn.Sequential(
            ResidualBlockUpsample(192, 2 * N, 2), *self.hs_up2
        )

        channels_per_slice = M // self.num_slices
        self.importance_map = _ImportanceMap(192, M)
        self.atten_mean = nn.ModuleList(
            nn.Sequential(
                _SWAtten(
                    M + channels_per_slice * min(index, 5),
                    M + channels_per_slice * min(index, 5),
                    16,
                    self.window_size,
                    0.0,
                    inter_dim=128,
                )
            )
            for index in range(self.num_slices)
        )
        self.atten_scale = nn.ModuleList(
            nn.Sequential(
                _SWAtten(
                    M + channels_per_slice * min(index, 5),
                    M + channels_per_slice * min(index, 5),
                    16,
                    self.window_size,
                    0.0,
                    inter_dim=128,
                )
            )
            for index in range(self.num_slices)
        )
        self.cc_mean_transforms = nn.ModuleList(
            nn.Sequential(
                conv(
                    M + channels_per_slice * min(index, 5), 224, stride=1, kernel_size=3
                ),
                nn.GELU(),
                conv(224, 128, stride=1, kernel_size=3),
                nn.GELU(),
                conv(128, channels_per_slice, stride=1, kernel_size=3),
            )
            for index in range(self.num_slices)
        )
        self.cc_scale_transforms = nn.ModuleList(
            nn.Sequential(
                conv(
                    M + channels_per_slice * min(index, 5), 224, stride=1, kernel_size=3
                ),
                nn.GELU(),
                conv(224, 128, stride=1, kernel_size=3),
                nn.GELU(),
                conv(128, channels_per_slice, stride=1, kernel_size=3),
            )
            for index in range(self.num_slices)
        )
        self.lrp_transforms = nn.ModuleList(
            nn.Sequential(
                conv(
                    M + channels_per_slice * min(index + 1, 6),
                    224,
                    stride=1,
                    kernel_size=3,
                ),
                nn.GELU(),
                conv(224, 128, stride=1, kernel_size=3),
                nn.GELU(),
                conv(128, channels_per_slice, stride=1, kernel_size=3),
            )
            for index in range(self.num_slices)
        )
        self.entropy_bottleneck = EntropyBottleneck(192)
        self.gaussian_conditional = GaussianConditional(None)
        tiny = 1e-5
        self.QV = nn.Parameter(torch.ones(self.levels, M) + tiny)
        self.IQV = nn.Parameter(torch.ones(self.levels, M) + tiny)
        self.gamma = nn.Parameter(torch.ones(self.levels, M))
        self._quality_index = self.levels - 1

    def update(self, scale_table: Tensor | None = None, force: bool = False) -> bool:
        if scale_table is None:
            scale_table = get_scale_table()
        updated = self.gaussian_conditional.update_scale_table(scale_table, force=force)
        return bool(updated | super().update(force=force))

    def configure_runtime(self, runtime: Mapping[str, Any]) -> None:
        if set(runtime) != {"quality_index"}:
            raise ValueError("DeepHQ point.runtime must contain only quality_index.")
        quality_index = runtime["quality_index"]
        if isinstance(quality_index, bool) or not isinstance(quality_index, int):
            raise TypeError("DeepHQ quality_index must be an integer.")
        if not 0 <= quality_index < self.levels:
            raise ValueError(f"DeepHQ quality_index must be in [0, {self.levels - 1}].")
        self._quality_index = quality_index

    def get_masks(self, importance_map: Tensor) -> list[Tensor]:
        mask = torch.zeros_like(importance_map)
        masks = []
        for gamma in self.gamma:
            adjusted = importance_map ** gamma.view(1, -1, 1, 1)
            if self.training:
                rounded = torch.round(torch.rand_like(adjusted) + adjusted - 0.5)
            else:
                rounded = torch.round(adjusted)
            mask = mask + (1 - mask) * rounded
            masks.append(mask.clone())
        return masks

    def load_state_dict(self, state_dict: Mapping[str, Tensor], strict: bool = True):
        normalized = {
            key.removeprefix("module."): value for key, value in state_dict.items()
        }
        update_registered_buffers(
            self.gaussian_conditional,
            "gaussian_conditional",
            ["_quantized_cdf", "_offset", "_cdf_length", "scale_table"],
            normalized,
        )
        return super().load_state_dict(normalized, strict=strict)

    @classmethod
    def from_state_dict(cls, state_dict: Mapping[str, Tensor]) -> "DeepHQ":
        model = cls()
        model.load_state_dict(state_dict, strict=True)
        return model

    def _check_image(self, image: Tensor) -> None:
        if image.ndim != 4 or image.shape[0] != 1 or image.shape[1] != 3:
            raise ValueError("DeepHQ actual coding requires a single RGB image tensor.")
        height, width = image.shape[-2:]
        if height % self.input_multiple or width % self.input_multiple:
            raise ValueError(
                "DeepHQ requires height and width divisible by "
                f"{self.input_multiple}, got {(height, width)}."
            )

    def _analysis_context(
        self, image: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, list[Tensor]]:
        self._check_image(image)
        y = self.g_a(image)
        z = self.h_a(y)
        z_offset = self.entropy_bottleneck._get_medians()
        z_hat = torch.round(z - z_offset) + z_offset
        y_height, y_width = y.shape[-2:]
        mean_support = self.atten_mean[0](self.h_mean_s(z_hat))
        scale_support = self.atten_scale[0](self.h_scale_s(z_hat))
        means = self.cc_mean_transforms[0](mean_support)[..., :y_height, :y_width]
        scales = self.cc_scale_transforms[0](scale_support)[..., :y_height, :y_width]
        masks = self.get_masks(self.importance_map.coding_forward(z_hat))
        return y, z, means, scales, masks

    @staticmethod
    def _initial_bounds(
        delta: Tensor, height: int, width: int, symbols: int
    ) -> tuple[Tensor, Tensor]:
        lower = (delta * (symbols / 2) * -1.0).unsqueeze(-1).unsqueeze(-1)
        upper = (delta * (symbols / 2)).unsqueeze(-1).unsqueeze(-1)
        return lower.repeat(1, height, width), upper.repeat(1, height, width)

    @staticmethod
    def _symbol_count(y_star: Tensor, delta: Tensor) -> int:
        maximum = (y_star / delta.view(1, -1, 1, 1)).max().item()
        return max(1, 2 * math.ceil(maximum) + 1)

    @staticmethod
    def _boundary_list(
        mask: Tensor,
        y_star: Tensor | None,
        lower: Tensor,
        upper: Tensor,
        delta: Tensor,
        symbols: int,
        threshold: float = 0.3,
    ) -> tuple[Tensor, Tensor | None, Tensor, Tensor]:
        mask = mask.bool()
        selected = int(mask.sum().item())
        if selected == 0:
            boundaries = lower.new_empty((symbols + 1, 0))
            indexes = torch.empty(0, dtype=torch.long, device=lower.device)
            return (
                boundaries,
                indexes if y_star is not None else None,
                lower.clone(),
                upper.clone(),
            )

        selected_lower = lower[mask]
        selected_upper = upper[mask]
        center = (selected_lower + selected_upper) / 2
        base = (
            torch.linspace(
                -(symbols - 1) / 2,
                -(symbols - 1) / 2 + symbols,
                symbols + 1,
                device=lower.device,
                dtype=lower.dtype,
            ).unsqueeze(1)
            - 0.5
        )
        boundaries = base.expand(-1, selected)
        selected_delta = delta.view(-1, 1, 1).expand_as(lower)[mask]
        ratio = (
            (center - selected_lower - 0.5 * selected_delta) % selected_delta
        ) / selected_delta
        offset = torch.clamp(center - selected_lower - 0.5 * selected_delta, min=0.0)
        adjusted_delta = (center - selected_lower) / (
            torch.floor_divide(offset, selected_delta) + 0.5
        )
        normal = boundaries * selected_delta.unsqueeze(0) + center.unsqueeze(0)
        adjusted = boundaries * adjusted_delta.unsqueeze(0) + center.unsqueeze(0)
        boundaries = torch.where(ratio.unsqueeze(0) < threshold, adjusted, normal)

        indexes = None
        if y_star is not None:
            selected_y = y_star[mask].unsqueeze(0)
            below = (boundaries < selected_y)[:-1]
            above = (boundaries > selected_y)[1:]
            indexes = torch.argmax((below & above).to(torch.int64), dim=0)

        boundaries = torch.maximum(boundaries, selected_lower.unsqueeze(0))
        boundaries = torch.minimum(boundaries, selected_upper.unsqueeze(0))
        next_lower = lower.clone()
        next_upper = upper.clone()
        if indexes is not None:
            next_lower[mask] = torch.gather(boundaries, 0, indexes.unsqueeze(0))[0]
            next_upper[mask] = torch.gather(boundaries, 0, indexes.unsqueeze(0) + 1)[0]
        return boundaries, indexes, next_lower, next_upper

    @staticmethod
    def _cdf_list(boundaries: Tensor, scales: Tensor) -> Tensor:
        if boundaries.shape[1] == 0:
            return boundaries
        boundaries = boundaries.to(dtype=torch.float64)
        scales = scales.to(dtype=torch.float64)

        def normal_cdf(value: Tensor) -> Tensor:
            return 0.5 * (1 + torch.erf(value / (scales * 2**0.5)))

        cdf = normal_cdf(boundaries) - normal_cdf(boundaries[0:1])
        denominator = normal_cdf(boundaries[-1:]) - normal_cdf(boundaries[0:1])
        cdf = cdf * 1e8
        denominator = denominator * 1e8
        valid = (denominator > 0).to(boundaries.dtype)
        cdf = cdf / (denominator + (1.0 - valid))
        uniform = (boundaries - boundaries[0:1]) / (boundaries[-1:] - boundaries[0:1])
        return torch.clamp(cdf * valid + uniform * (1.0 - valid), min=0.0, max=1.0)

    @staticmethod
    def _torchac_cdf(cdf: Tensor) -> Tensor:
        # torchac is sensitive to the NumPy allocation backing this tensor.
        # In particular, a mere ``astype(..., copy=True)`` can produce an
        # invalid stream despite bitwise-identical values. Keep the author's
        # explicit owned-array allocation, which is the smallest known
        # compatibility boundary for its float-CDF extension.
        source = cdf.permute(1, 0).detach().cpu().numpy().astype(np.float32)
        array = np.ones(source.shape, dtype=np.float32)
        array[:, :] = source[:, :]
        return torch.from_numpy(array)

    @staticmethod
    def _estimate_cdf_list(boundaries: Tensor, scales: Tensor) -> Tensor:
        """Return a finite continuous-PMF CDF for rate estimation only.

        The released coder can retain a zero-width refinement interval. Its
        author CDF helper consequently produces one NaN column through the
        ``0 / 0`` uniform fallback, although torchac still accepts the
        compatibility array after normalization. Actual coding must preserve
        that behavior for source-compatible streams. For a rate estimate, the
        limiting distribution is instead represented by a finite uniform CDF
        over that degenerate column.
        """

        cdf = DeepHQ._cdf_list(boundaries, scales)
        invalid_columns = ~torch.isfinite(cdf).all(dim=0)
        if not bool(invalid_columns.any()):
            return cdf
        fallback = torch.linspace(
            0.0,
            1.0,
            cdf.shape[0],
            dtype=cdf.dtype,
            device=cdf.device,
        ).unsqueeze(1)
        cdf = cdf.clone()
        cdf[:, invalid_columns] = fallback.expand(-1, int(invalid_columns.sum()))
        return cdf

    @staticmethod
    def _apply_lrp(
        mean_support: Tensor, latent: Tensor, transform: nn.Module
    ) -> Tensor:
        return latent + 0.5 * torch.tanh(
            transform(torch.cat((mean_support, latent), dim=1))
        )

    def _reconstruction(
        self,
        latent_star: Tensor,
        means: Tensor,
        quality_index: int,
        mean_support: Tensor,
    ) -> Tensor:
        delta = self.QV[quality_index].view(1, -1, 1, 1)
        inverse_delta = self.IQV[quality_index].view(1, -1, 1, 1)
        latent = (latent_star + means) / delta * inverse_delta
        return self._apply_lrp(mean_support, latent, self.lrp_transforms[0])

    def forward(self, image: Tensor) -> dict[str, Tensor | dict[str, Tensor]]:
        """Return a continuous-PMF rate estimate for the selected prefix.

        This does not call ``torchac``. It evaluates the same boundary PMFs as
        actual coding, before float32 CDF quantization and finite stream
        overhead, so the card can explicitly measure their rate difference.
        """

        y, z, means, scales, masks = self._analysis_context(image)
        _, z_likelihoods = self.entropy_bottleneck(z)
        y_star = y - means
        symbols = self._symbol_count(y_star, self.QV[0])
        lower: Tensor | None = None
        upper: Tensor | None = None
        latent_star = torch.zeros_like(scales)
        estimated_y_bits = z_likelihoods.new_zeros(())
        mean_support = self.atten_mean[0](
            self.h_mean_s(
                torch.round(z - self.entropy_bottleneck._get_medians())
                + self.entropy_bottleneck._get_medians()
            )
        )

        for quality_index in range(self._quality_index + 1):
            mask = masks[quality_index]
            if lower is None or upper is None:
                lower, upper = self._initial_bounds(
                    self.QV[quality_index], y.shape[-2], y.shape[-1], symbols
                )
            boundaries, indexes, lower, upper = self._boundary_list(
                mask[0], y_star[0], lower, upper, self.QV[quality_index], symbols
            )
            if indexes is None or indexes.numel() == 0:
                continue
            cdf = self._estimate_cdf_list(boundaries, scales[mask.bool()])
            upper_probability = torch.gather(cdf, 0, (indexes + 1).unsqueeze(0))[0]
            lower_probability = torch.gather(cdf, 0, indexes.unsqueeze(0))[0]
            probabilities = torch.clamp(
                upper_probability - lower_probability,
                min=torch.finfo(cdf.dtype).tiny,
            )
            estimated_y_bits = estimated_y_bits - torch.log2(probabilities).sum()
            latent_star[mask.bool()] = (
                lower[mask[0].bool()] + upper[mask[0].bool()]
            ) / 2

        reconstruction = self.g_s(
            self._reconstruction(latent_star, means, self._quality_index, mean_support)
        ).clamp(0, 1)
        z_bits = -torch.log2(
            torch.clamp(z_likelihoods, min=torch.finfo(z_likelihoods.dtype).tiny)
        ).sum()
        return {
            "x_hat": reconstruction,
            "likelihoods": {"z": z_likelihoods},
            "estimated_bits": z_bits + estimated_y_bits.to(dtype=z_bits.dtype),
        }

    @torch.inference_mode()
    def compress(self, image: Tensor) -> dict[str, Any]:
        """Encode the selected progressive prefix as ordinary ``strings``."""

        torchac = _require_torchac()
        y, z, means, scales, masks = self._analysis_context(image)
        z_strings = self.entropy_bottleneck.compress(z)
        z_hat = self.entropy_bottleneck.decompress(z_strings, z.shape[-2:])
        y_height, y_width = y.shape[-2:]
        mean_support = self.atten_mean[0](self.h_mean_s(z_hat))
        scale_support = self.atten_scale[0](self.h_scale_s(z_hat))
        means = self.cc_mean_transforms[0](mean_support)[..., :y_height, :y_width]
        scales = self.cc_scale_transforms[0](scale_support)[..., :y_height, :y_width]
        masks = self.get_masks(self.importance_map.coding_forward(z_hat))
        y_star = y - means
        symbols = self._symbol_count(y_star, self.QV[0])
        lower: Tensor | None = None
        upper: Tensor | None = None
        y_strings: list[list[bytes]] = []

        for quality_index in range(self._quality_index + 1):
            mask = masks[quality_index]
            if lower is None or upper is None:
                lower, upper = self._initial_bounds(
                    self.QV[quality_index], y_height, y_width, symbols
                )
            boundaries, indexes, lower, upper = self._boundary_list(
                mask[0], y_star[0], lower, upper, self.QV[quality_index], symbols
            )
            if indexes is None or indexes.numel() == 0:
                y_strings.append([b""])
                continue
            cdf = self._torchac_cdf(self._cdf_list(boundaries, scales[mask.bool()]))
            stream = torchac.encode_float_cdf(
                cdf,
                indexes.to(dtype=torch.int16, device="cpu"),
                check_input_bounds=True,
                needs_normalization=True,
            )
            y_strings.append([stream])

        return {
            "strings": [z_strings, y_strings],
            "shape": {
                "z": tuple(int(value) for value in z.shape[-2:]),
                "y": (int(y_height), int(y_width)),
                "symbol_count": int(symbols),
            },
        }

    @torch.inference_mode()
    def decompress(self, strings: Any, shape: Any) -> dict[str, Tensor]:
        """Decode a selected prefix returned by :meth:`compress`."""

        torchac = _require_torchac()
        if not isinstance(strings, (list, tuple)) or len(strings) != 2:
            raise TypeError("DeepHQ strings must be [z_strings, y_prefix_strings].")
        if not isinstance(shape, Mapping):
            raise TypeError(
                "DeepHQ shape must be the syntax mapping returned by compress()."
            )
        z_shape = tuple(int(value) for value in shape.get("z", ()))
        y_shape = tuple(int(value) for value in shape.get("y", ()))
        symbols = int(shape.get("symbol_count", 0))
        if len(z_shape) != 2 or len(y_shape) != 2 or symbols <= 0:
            raise ValueError(
                "DeepHQ shape lacks valid z, y, or symbol_count syntax fields."
            )
        z_strings, y_strings = strings
        if (
            not isinstance(y_strings, (list, tuple))
            or len(y_strings) != self._quality_index + 1
        ):
            raise ValueError(
                "DeepHQ stream count does not match the selected runtime prefix."
            )
        z_hat = self.entropy_bottleneck.decompress(z_strings, z_shape)
        mean_support = self.atten_mean[0](self.h_mean_s(z_hat))
        scale_support = self.atten_scale[0](self.h_scale_s(z_hat))
        means = self.cc_mean_transforms[0](mean_support)[
            ..., : y_shape[0], : y_shape[1]
        ]
        scales = self.cc_scale_transforms[0](scale_support)[
            ..., : y_shape[0], : y_shape[1]
        ]
        masks = self.get_masks(self.importance_map.coding_forward(z_hat))
        lower: Tensor | None = None
        upper: Tensor | None = None
        latent_star = torch.zeros_like(scales)

        for quality_index, streams_at_level in enumerate(y_strings):
            if (
                not isinstance(streams_at_level, (list, tuple))
                or len(streams_at_level) != 1
            ):
                raise TypeError(
                    "Each DeepHQ default-prefix level must contain one torchac stream."
                )
            mask = masks[quality_index]
            if lower is None or upper is None:
                lower, upper = self._initial_bounds(
                    self.QV[quality_index], y_shape[0], y_shape[1], symbols
                )
            boundaries, _, lower, upper = self._boundary_list(
                mask[0], None, lower, upper, self.QV[quality_index], symbols
            )
            if boundaries.shape[1] == 0:
                continue
            cdf = self._torchac_cdf(self._cdf_list(boundaries, scales[mask.bool()]))
            indexes = torch.as_tensor(
                torchac.decode_float_cdf(cdf, streams_at_level[0]),
                dtype=torch.long,
                device=boundaries.device,
            ).reshape(-1)
            if indexes.numel() != boundaries.shape[1]:
                raise RuntimeError(
                    "DeepHQ decoded a different number of selected symbols."
                )
            selected_lower = torch.gather(boundaries, 0, indexes.unsqueeze(0))[0]
            selected_upper = torch.gather(boundaries, 0, indexes.unsqueeze(0) + 1)[0]
            lower = lower.clone()
            upper = upper.clone()
            lower[mask[0].bool()] = selected_lower
            upper[mask[0].bool()] = selected_upper
            latent_star[mask.bool()] = (selected_lower + selected_upper) / 2

        reconstruction = self.g_s(
            self._reconstruction(latent_star, means, self._quality_index, mean_support)
        ).clamp(0, 1)
        return {"x_hat": reconstruction}
