"""Compatibility implementation of the public FTIC / FLIC MSE checkpoints.

The model keeps the author architecture while exposing CompressAI's normal
``compress``/``decompress`` API. Its default batch range backend consumes the
same dynamic CDF rows as the author implementation without Python per-symbol
calls; the author file-backed backend remains available for diagnostics.
"""

from __future__ import annotations

import os

from collections import OrderedDict
from collections.abc import Mapping, Sequence
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import torch.nn as nn

from einops import rearrange
from torch import Tensor

from compressai.entropy_models import EntropyBottleneck
from compressai.layers import (
    ResidualBlockUpsample,
    ResidualBlockWithStride,
    conv3x3,
    subpel_conv3x3,
)
from compressai.models.base import CompressionModel
from compressai.ops import LowerBound
from compressai.registry import register_model

from .entropy_models import GsnConditionalLocScaleShift
from .range_codec import encode_sequence as encode_batch_range_sequence
from .range_codec import open_decoder as open_batch_range_decoder
from .tca import TCA_EntropyModel


def _img_to_windows(inputs: Tensor, height: int, width: int) -> Tensor:
    batch, channels, _, _ = inputs.shape
    inputs = inputs.view(
        batch,
        channels,
        inputs.size(2) // height,
        height,
        inputs.size(3) // width,
        width,
    )
    return (
        inputs.permute(0, 2, 4, 3, 5, 1)
        .contiguous()
        .reshape(-1, height * width, channels)
    )


def _windows_to_img(
    inputs: Tensor, height_window: int, width_window: int, height: int, width: int
) -> Tensor:
    batch = int(inputs.shape[0] / (height * width / height_window / width_window))
    inputs = inputs.view(
        batch,
        height // height_window,
        width // width_window,
        height_window,
        width_window,
        -1,
    )
    return inputs.permute(0, 1, 3, 2, 4, 5).contiguous().view(batch, height, width, -1)


def _ste_round(inputs: Tensor) -> Tensor:
    return torch.round(inputs) - inputs.detach() + inputs


class _DropPath(nn.Module):
    """Small local DropPath implementation; FLIC release checkpoints use 0.0."""

    def __init__(self, drop_prob: float = 0.0) -> None:
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, inputs: Tensor) -> Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return inputs
        keep_prob = 1.0 - self.drop_prob
        shape = (inputs.shape[0],) + (1,) * (inputs.ndim - 1)
        random = keep_prob + torch.rand(shape, dtype=inputs.dtype, device=inputs.device)
        random.floor_()
        return inputs.div(keep_prob) * random


class WindowAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        idx: int,
        split_size: int = 8,
        dim_out: int | None = None,
        num_heads: int = 6,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        qk_scale: float | None = None,
        position_bias: bool = True,
    ) -> None:
        del proj_drop
        super().__init__()
        self.dim = dim
        self.dim_out = dim_out or dim
        self.split_size = split_size
        self.num_heads = num_heads
        self.idx = idx
        self.position_bias = position_bias
        self.scale = qk_scale or (dim // num_heads) ** -0.5
        if idx == 0:
            height_window, width_window = split_size * 2, split_size * 2
        elif idx == 1:
            height_window, width_window = split_size // 2, split_size // 2
        elif idx == 2:
            height_window, width_window = split_size // 2, split_size * 2
        elif idx == 3:
            height_window, width_window = split_size * 2, split_size // 2
        else:
            raise ValueError(f"Unsupported FLIC window branch: {idx}.")
        self.H_sp = height_window
        self.W_sp = width_window
        self.window_size = [height_window, width_window]
        self.attn_drop = nn.Dropout(attn_drop)
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * height_window - 1) * (2 * width_window - 1), num_heads)
        )
        coords_h = torch.arange(height_window)
        coords_w = torch.arange(width_window)
        coords = torch.stack(torch.meshgrid(coords_h, coords_w, indexing="ij"))
        coords_flatten = torch.flatten(coords, 1)
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()
        relative_coords[:, :, 0] += height_window - 1
        relative_coords[:, :, 1] += width_window - 1
        relative_coords[:, :, 0] *= 2 * width_window - 1
        self.register_buffer("relative_position_index", relative_coords.sum(-1))

    def _to_windows(self, inputs: Tensor, height: int, width: int) -> Tensor:
        batch, _, channels = inputs.shape
        inputs = (
            inputs.transpose(-2, -1).contiguous().view(batch, channels, height, width)
        )
        inputs = _img_to_windows(inputs, self.H_sp, self.W_sp)
        return (
            inputs.reshape(
                -1, self.H_sp * self.W_sp, self.num_heads, channels // self.num_heads
            )
            .permute(0, 2, 1, 3)
            .contiguous()
        )

    def forward(
        self, qkv: Tensor, height: int, width: int, mask: Tensor | None = None
    ) -> Tensor:
        q, k, v = qkv[0], qkv[1], qkv[2]
        batch, tokens, channels = q.shape
        if tokens != height * width:
            raise ValueError(
                "FLIC window attention received inconsistent spatial tokens."
            )
        q = self._to_windows(q, height, width) * self.scale
        k = self._to_windows(k, height, width)
        v = self._to_windows(v, height, width)
        attention = q @ k.transpose(-2, -1)
        bias = self.relative_position_bias_table[
            self.relative_position_index.view(-1)
        ].view(self.H_sp * self.W_sp, self.H_sp * self.W_sp, -1)
        attention = attention + bias.permute(2, 0, 1).contiguous().unsqueeze(0)
        window_tokens = attention.shape[-1]
        if mask is not None:
            windows = mask.shape[0]
            attention = attention.view(
                batch, windows, self.num_heads, window_tokens, window_tokens
            )
            attention = attention + mask.unsqueeze(1).unsqueeze(0)
            attention = attention.view(-1, self.num_heads, window_tokens, window_tokens)
        attention = nn.functional.softmax(attention, dim=-1, dtype=attention.dtype)
        outputs = self.attn_drop(attention) @ v
        outputs = outputs.transpose(1, 2).reshape(-1, self.H_sp * self.W_sp, channels)
        return _windows_to_img(outputs, self.H_sp, self.W_sp, height, width)


class WindowFrequencyModulation(nn.Module):
    def __init__(self, dim: int, window_size: int) -> None:
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.ratio = 1
        self.complex_weight = nn.Parameter(
            torch.cat(
                (
                    torch.ones(window_size, window_size // 2 + 1, self.ratio * dim, 1),
                    torch.zeros(window_size, window_size // 2 + 1, self.ratio * dim, 1),
                ),
                dim=-1,
            )
        )

    def forward(self, inputs: Tensor, height: int, width: int) -> Tensor:
        batch, _, channels = inputs.shape
        inputs = inputs.view(batch, height, width, self.ratio * channels).to(
            torch.float32
        )
        inputs = rearrange(
            inputs,
            "b (w1 p1) (w2 p2) c -> b w1 w2 p1 p2 c",
            p1=self.window_size,
            p2=self.window_size,
        )
        inputs = torch.fft.rfft2(inputs, dim=(3, 4), norm="ortho")
        inputs = inputs * torch.view_as_complex(self.complex_weight)
        inputs = torch.fft.irfft2(
            inputs,
            s=(self.window_size, self.window_size),
            dim=(3, 4),
            norm="ortho",
        )
        return rearrange(inputs, "b w1 w2 p1 p2 c -> b (w1 p1) (w2 p2) c").view(
            batch, -1, channels
        )


class Swin_FDWA(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        window_size: int = 8,
        window_size_fm: int = 16,
        shift_size: int = 4,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = False,
        qk_scale: float | None = None,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        drop_path: float = 0.0,
        norm_layer: type[nn.Module] = nn.LayerNorm,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.split_size = window_size
        self.shift_size = shift_size
        self.mlp_ratio = mlp_ratio
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.norm1 = norm_layer(dim)
        self.branch_num = 4
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(drop)
        self.attns = nn.ModuleList(
            [
                WindowAttention(
                    dim // self.branch_num,
                    idx=index,
                    split_size=window_size,
                    num_heads=num_heads // self.branch_num,
                    dim_out=dim // self.branch_num,
                    qk_scale=qk_scale,
                    attn_drop=attn_drop,
                    proj_drop=drop,
                    position_bias=True,
                )
                for index in range(self.branch_num)
            ]
        )
        self.drop_path = _DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.fm = WindowFrequencyModulation(dim, window_size_fm)
        self.ffn = nn.Sequential(
            nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim)
        )
        self.norm2 = norm_layer(dim)

    def forward(self, inputs: Tensor, input_size: tuple[int, int]) -> Tensor:
        height, width = input_size
        batch, tokens, channels = inputs.shape
        if tokens != height * width:
            raise ValueError("FLIC Swin block received inconsistent spatial tokens.")
        normalized = self.norm1(inputs)
        qkv = self.qkv(normalized).reshape(batch, -1, 3, channels).permute(2, 0, 1, 3)
        if self.shift_size > 0:
            qkv = qkv.view(3, batch, height, width, channels)
            qkv0, qkv1, qkv2, qkv3 = qkv.chunk(4, 4)
            qkv_0 = torch.roll(qkv0, (-self.split_size, -self.split_size), (2, 3)).view(
                3, batch, tokens, channels // 4
            )
            qkv_1 = torch.roll(
                qkv1, (-self.split_size // 4, -self.split_size // 4), (2, 3)
            ).view(3, batch, tokens, channels // 4)
            qkv_2 = torch.roll(
                qkv2, (-self.split_size // 4, -self.split_size), (2, 3)
            ).view(3, batch, tokens, channels // 4)
            qkv_3 = torch.roll(
                qkv3, (-self.split_size, -self.split_size // 4), (2, 3)
            ).view(3, batch, tokens, channels // 4)
            outputs = [
                torch.roll(
                    self.attns[0](qkv_0, height, width),
                    (self.split_size, self.split_size),
                    (1, 2),
                ),
                torch.roll(
                    self.attns[1](qkv_1, height, width),
                    (self.split_size // 4, self.split_size // 4),
                    (1, 2),
                ),
                torch.roll(
                    self.attns[2](qkv_2, height, width),
                    (self.split_size // 4, self.split_size),
                    (1, 2),
                ),
                torch.roll(
                    self.attns[3](qkv_3, height, width),
                    (self.split_size, self.split_size // 4),
                    (1, 2),
                ),
            ]
            attended = torch.cat(
                [value.view(batch, tokens, channels // 4) for value in outputs], 2
            )
        else:
            chunks = qkv.chunk(4, 3)
            attended = torch.cat(
                [
                    attention(chunk, height, width).view(batch, tokens, channels // 4)
                    for attention, chunk in zip(self.attns, chunks, strict=True)
                ],
                2,
            )
        attended = self.proj(attended)
        outputs = inputs + self.drop_path(attended)
        return outputs + self.fm(self.ffn(self.norm2(outputs)), height, width)


class FAT_Block(nn.Module):
    def __init__(
        self,
        trans_dim: int,
        head_dim: int,
        window_size: int,
        window_size_fm: int,
        drop_path: float,
        type: str = "W",
        hyper: bool = False,
    ) -> None:
        del hyper
        super().__init__()
        if type not in ("W", "SW"):
            raise ValueError(f"Unsupported FLIC FAT type: {type}.")
        self.trans_dim = trans_dim
        self.head_dim = head_dim
        self.drop_path = drop_path
        self.type = type
        self.trans_block = Swin_FDWA(
            dim=trans_dim,
            num_heads=head_dim,
            window_size=window_size,
            window_size_fm=window_size_fm,
            shift_size=0 if type == "W" else window_size // 2,
        )
        self.conv1_1 = nn.Conv2d(trans_dim, trans_dim, 1, 1, 0, bias=True)
        self.conv1_2 = nn.Conv2d(trans_dim, trans_dim, 1, 1, 0, bias=True)

    def forward(self, inputs: Tensor) -> Tensor:
        transformed = self.conv1_1(inputs)
        _, _, height, width = transformed.shape
        transformed = rearrange(transformed, "b c h w -> b (h w) c")
        transformed = self.trans_block(transformed, (height, width))
        transformed = rearrange(transformed, "b (h w) c -> b c h w", h=height, w=width)
        return inputs + self.conv1_2(transformed)


def _range_coder_types() -> tuple[type, type]:
    try:
        from range_coder import RangeDecoder, RangeEncoder
    except ModuleNotFoundError as error:
        raise ModuleNotFoundError(
            "FLIC's author-stream diagnostic backend requires range-coder==1.1. "
            "Run `uv sync --locked --no-default-groups --group eval --group lic-flic`."
        ) from error
    return RangeEncoder, RangeDecoder


@register_model("FLIC")
class FrequencyAwareTransFormer(CompressionModel):
    """Public FTIC/FLIC MSE model with standard CompressAI byte-stream API."""

    def __init__(
        self,
        config: Sequence[int] = (2, 2, 2, 2, 2, 2),
        head_dim: Sequence[int] = (8, 16, 32, 32, 16, 8),
        drop_path_rate: float = 0.0,
        N: int = 128,
        M: int = 320,
        num_slices: int = 5,
        max_support_slices: int = 5,
        use_tca_cache: bool = False,
        range_backend: str = "batch",
        **kwargs: object,
    ) -> None:
        del kwargs
        super().__init__()
        if M != 320 or N != 128 or num_slices != 5:
            raise ValueError(
                "Public FLIC checkpoints require N=128, M=320, and num_slices=5."
            )
        self.config = list(config)
        self.head_dim = list(head_dim)
        self.window_size = 8
        self.num_slices = num_slices
        self.max_support_slices = max_support_slices
        self.tca_depth = 12
        self.tca_ratio = 4
        self.lower_bound = 0.01
        self.M = M
        self.use_tca_cache = bool(use_tca_cache)
        if range_backend not in {"batch", "author"}:
            raise ValueError("FLIC range_backend must be 'batch' or 'author'.")
        self.range_backend = range_backend
        dpr = [value.item() for value in torch.linspace(0, drop_path_rate, sum(config))]
        n1, n2, n3 = 96, 144, 256

        m_down1 = [
            FAT_Block(
                n1,
                self.head_dim[0],
                self.window_size,
                self.window_size * 2,
                dpr[index],
                "W" if not index % 2 else "SW",
            )
            for index in range(config[0])
        ] + [ResidualBlockWithStride(n1, n2, stride=2)]
        m_down2 = [
            FAT_Block(
                n2,
                self.head_dim[1],
                self.window_size,
                self.window_size * 2,
                dpr[index + 2],
                "W" if not index % 2 else "SW",
            )
            for index in range(config[1])
        ] + [ResidualBlockWithStride(n2, n3, stride=2)]
        m_down3 = [
            FAT_Block(
                n3,
                self.head_dim[2],
                self.window_size,
                self.window_size * 2,
                dpr[index + 4],
                "W" if not index % 2 else "SW",
            )
            for index in range(config[2])
        ] + [conv3x3(n3, M, stride=2)]
        dpr = dpr[::-1]
        m_up1 = [
            FAT_Block(
                n3,
                self.head_dim[3],
                self.window_size,
                self.window_size * 2,
                dpr[index],
                "W" if not index % 2 else "SW",
            )
            for index in range(config[3])
        ] + [ResidualBlockUpsample(n3, n2, 2)]
        m_up2 = [
            FAT_Block(
                n2,
                self.head_dim[4],
                self.window_size,
                self.window_size * 2,
                dpr[index + 2],
                "W" if not index % 2 else "SW",
            )
            for index in range(config[4])
        ] + [ResidualBlockUpsample(n2, n1, 2)]
        m_up3 = [
            FAT_Block(
                n1,
                self.head_dim[5],
                self.window_size,
                self.window_size * 2,
                dpr[index + 4],
                "W" if not index % 2 else "SW",
            )
            for index in range(config[5])
        ] + [subpel_conv3x3(n1, 3, 2)]
        self.g_a = nn.Sequential(
            *([ResidualBlockWithStride(3, n1, 2)] + m_down1 + m_down2 + m_down3)
        )
        self.g_s = nn.Sequential(
            *([ResidualBlockUpsample(M, n3, 2)] + m_up1 + m_up2 + m_up3)
        )

        ha_down1 = [
            FAT_Block(N * 2, 32, 2, 4, 0, "W" if not index % 2 else "SW", True)
            for index in range(config[0])
        ] + [conv3x3(2 * N, 192, stride=2)]
        self.h_a = nn.Sequential(*([ResidualBlockWithStride(320, n3, 2)] + ha_down1))
        hs_up1 = [
            FAT_Block(N * 2, 32, 2, 4, 0, "W" if not index % 2 else "SW", True)
            for index in range(config[3])
        ] + [subpel_conv3x3(2 * N, 320, 2)]
        self.h_mean_s = nn.Sequential(
            *([ResidualBlockUpsample(192, 2 * N, 2)] + hs_up1)
        )
        hs_up2 = [
            FAT_Block(N * 2, 32, 2, 4, 0, "W" if not index % 2 else "SW", True)
            for index in range(config[3])
        ] + [subpel_conv3x3(2 * N, 320, 2)]
        self.h_scale_s = nn.Sequential(
            *([ResidualBlockUpsample(192, 2 * N, 2)] + hs_up2)
        )
        self.tca = TCA_EntropyModel(
            dim=M, ratio=self.tca_ratio, depth=self.tca_depth, slices=self.num_slices
        )
        self.entropy_bottleneck = EntropyBottleneck(192)
        self.gaussian_conditional = GsnConditionalLocScaleShift(
            num_scales=256, num_means=100, min_scale=self.lower_bound, tail_mass=2**-8
        )

    @staticmethod
    def normalize_legacy_state_dict(
        state_dict: Mapping[str, Tensor],
    ) -> OrderedDict[str, Tensor]:
        """Map legacy EntropyBottleneck names without transforming values."""

        normalized: OrderedDict[str, Tensor] = OrderedDict()
        for key, value in state_dict.items():
            new_key = key
            for old_name, new_name in (
                ("entropy_bottleneck._matrix", "entropy_bottleneck.matrices."),
                ("entropy_bottleneck._bias", "entropy_bottleneck.biases."),
                ("entropy_bottleneck._factor", "entropy_bottleneck.factors."),
            ):
                if key.startswith(old_name):
                    suffix = key.removeprefix(old_name)
                    if suffix.isdigit():
                        new_key = new_name + suffix
                    break
            if new_key in normalized and normalized[new_key] is not value:
                raise RuntimeError(
                    f"Ambiguous FLIC legacy key mapping for {new_key!r}."
                )
            normalized[new_key] = value
        return normalized

    def load_state_dict(self, state_dict: Mapping[str, Tensor], strict: bool = True):
        normalized = self.normalize_legacy_state_dict(state_dict)
        # ``CompressionModel`` knows how to resize built-in entropy-model CDF
        # buffers, but FLIC owns a model-local indexed conditional.  Its CDF
        # tables are empty in raw author checkpoints and populated in standard
        # artifacts, so size those six buffers before the fresh strict load.
        conditional = self.gaussian_conditional._entropy_model
        prefix = "gaussian_conditional._entropy_model."
        for name in (
            "_offset",
            "_quantized_cdf",
            "_cdf_length",
            "_indexes_table",
            "_prior_mean",
            "_prior_scale",
        ):
            source = normalized.get(prefix + name)
            if isinstance(source, Tensor):
                current = conditional._buffers.get(name)
                if current is None or current.shape != source.shape:
                    conditional._buffers[name] = torch.empty_like(source)
        return super().load_state_dict(normalized, strict=strict)

    @classmethod
    def from_state_dict(
        cls, state_dict: Mapping[str, Tensor]
    ) -> "FrequencyAwareTransFormer":
        model = cls()
        model.load_state_dict(state_dict, strict=True)
        return model

    def update(
        self,
        scale_table: Tensor | None = None,
        force: bool = False,
        update_quantiles: bool = False,
    ) -> bool:
        del scale_table
        updated = self.entropy_bottleneck.update(
            force=force, update_quantiles=update_quantiles
        )
        return bool(self.gaussian_conditional.update(force=force) or updated)

    def forward(self, inputs: Tensor) -> dict[str, Tensor | dict[str, Tensor]]:
        y = self.g_a(inputs)
        z = self.h_a(y)
        _, z_likelihoods = self.entropy_bottleneck(z)
        z_offset = self.entropy_bottleneck._get_medians()
        z_hat = _ste_round(z - z_offset) + z_offset
        scales_hyper = self.h_scale_s(z_hat)
        means_hyper = self.h_mean_s(z_hat)
        y_hat = _ste_round(y)
        means, scales, lrp = self.tca(torch.cat((means_hyper, scales_hyper), 1), y_hat)
        _, y_likelihoods = self.gaussian_conditional(y, scales, means)
        x_hat = self.g_s(y_hat + 0.5 * torch.tanh(lrp))
        return {
            "x_hat": x_hat,
            "likelihoods": {"y": y_likelihoods, "z": z_likelihoods},
            "para": {"means": means, "scales": scales, "y": y},
        }

    def _likelihood(self, inputs: Tensor, scales: Tensor, means: Tensor) -> Tensor:
        scales = LowerBound(self.lower_bound).to(inputs.device)(scales)
        values = torch.abs(inputs - means)
        upper = self._standardized_cumulative((0.5 - values) / scales)
        lower = self._standardized_cumulative((-0.5 - values) / scales)
        return upper - lower

    @staticmethod
    def _standardized_cumulative(inputs: Tensor) -> Tensor:
        return 0.5 * torch.erfc(float(-(2**-0.5)) * inputs)

    @torch.no_grad()
    def _cdf_rows(self, means: Tensor, scales: Tensor, minmax: int) -> np.ndarray:
        """Build fixed-precision dynamic CDF rows in h/w/channel order.

        This is the CUDA-side table construction from the historical FLIC
        implementation, adapted to the author stream's h/w/channel traversal.
        Keeping normalization and the cumulative sum on CUDA avoids copying a
        ``(symbols, channels, height, width)`` floating-point tensor to NumPy
        for every causal slice. The terminal-bin correction is required by the
        fixed 16-bit range backend and is applied identically on encode/decode.
        """

        if means.size(0) != 1:
            raise ValueError("FLIC actual coding currently supports batch size one.")
        precision = 16
        total_mass = 1 << precision
        samples = torch.arange(
            0, 2 * minmax + 1, dtype=means.dtype, device=means.device
        ).view(-1, 1, 1, 1)
        pmf = self._likelihood(
            samples,
            scales[0].unsqueeze(0),
            means[0].unsqueeze(0) + minmax,
        ).clamp_min(1.0 / total_mass)
        pmf = pmf / pmf.sum(dim=0, keepdim=True)
        frequencies = torch.round(pmf * total_mass).to(torch.int64)
        rows = frequencies.permute(2, 3, 1, 0).reshape(-1, frequencies.shape[0])
        cdf = torch.zeros(
            rows.shape[0],
            rows.shape[1] + 1,
            dtype=torch.int64,
            device=means.device,
        )
        torch.cumsum(rows, dim=1, out=cdf[:, 1:])
        cdf_total = cdf[:, -1].clamp_min(1)
        overfull = cdf_total > total_mass
        if overfull.any():
            cdf[overfull, 1:] = torch.round(
                cdf[overfull, 1:].float()
                * (total_mass / cdf_total[overfull].float()).unsqueeze(1)
            ).to(torch.int64)
        cdf[:, -1] = total_mass
        height, width = means.shape[-2:]
        channels = means.shape[1]
        return (
            cdf.cpu()
            .numpy()
            .astype(np.int32, copy=False)
            .reshape(height, width, channels, -1)
        )

    @torch.no_grad()
    def _author_cdf_rows(
        self, means: Tensor, scales: Tensor, minmax: int
    ) -> np.ndarray:
        """Reconstruct release-era NumPy rows for author-stream diagnostics."""

        if means.size(0) != 1:
            raise ValueError("FLIC actual coding currently supports batch size one.")
        samples = torch.arange(
            0, 2 * minmax + 1, dtype=means.dtype, device=means.device
        ).view(-1, 1, 1, 1)
        pmf = self._likelihood(
            samples,
            scales[0].unsqueeze(0),
            means[0].unsqueeze(0) + minmax,
        )
        pmf_np = pmf.cpu().numpy()
        pmf_np = np.clip(pmf_np, 1.0 / 65536.0, 1.0)
        pmf_np = np.round(pmf_np / np.sum(pmf_np, axis=0, keepdims=True) * 65536.0)
        cdf = np.concatenate((np.zeros_like(pmf_np[:1]), np.cumsum(pmf_np, axis=0)), 0)
        return cdf.transpose(2, 3, 1, 0).astype(np.int32, copy=False)

    @staticmethod
    def _minmax(y: Tensor) -> int:
        rounded = torch.round(y)
        return max(int(torch.abs(rounded).amax().item()), 1)

    @staticmethod
    def _slice_symbols(y_slice: Tensor, minmax: int) -> np.ndarray:
        symbols = torch.round(y_slice)[0].detach().cpu().numpy().transpose(1, 2, 0)
        return np.ascontiguousarray(symbols.reshape(-1) + minmax, dtype=np.int32)

    def _slice_cdf_rows(self, means: Tensor, scales: Tensor, minmax: int) -> np.ndarray:
        cdfs = self._cdf_rows(means, scales, minmax)
        return np.ascontiguousarray(cdfs.reshape(-1, cdfs.shape[-1]), dtype=np.int32)

    def _encode_y_author(
        self, y: Tensor, means: Tensor, scales: Tensor, minmax: int
    ) -> bytes:
        RangeEncoder, _ = _range_coder_types()
        channels_per_slice = self.M // self.num_slices
        with TemporaryDirectory(prefix="caext-flic-") as directory:
            path = Path(directory) / "y.bin"
            encoder = RangeEncoder(str(path))
            try:
                for slice_index in range(self.num_slices):
                    start = slice_index * channels_per_slice
                    end = start + channels_per_slice
                    cdfs = self._author_cdf_rows(
                        means[:, start:end], scales[:, start:end], minmax
                    )
                    symbols = (
                        torch.round(y[:, start:end])[0]
                        .detach()
                        .cpu()
                        .numpy()
                        .transpose(1, 2, 0)
                    )
                    for height_index in range(symbols.shape[0]):
                        for width_index in range(symbols.shape[1]):
                            for channel_index in range(symbols.shape[2]):
                                encoder.encode(
                                    [
                                        int(
                                            symbols[
                                                height_index, width_index, channel_index
                                            ]
                                            + minmax
                                        )
                                    ],
                                    cdfs[
                                        height_index, width_index, channel_index
                                    ].tolist(),
                                )
            finally:
                encoder.close()
            return path.read_bytes()

    def _encode_y(self, y: Tensor, means: Tensor, scales: Tensor, minmax: int) -> bytes:
        if self.range_backend == "author":
            return self._encode_y_author(y, means, scales, minmax)
        channels_per_slice = self.M // self.num_slices
        cdf_rows = []
        symbols = []
        for slice_index in range(self.num_slices):
            start = slice_index * channels_per_slice
            end = start + channels_per_slice
            cdf_rows.append(
                self._slice_cdf_rows(means[:, start:end], scales[:, start:end], minmax)
            )
            symbols.append(self._slice_symbols(y[:, start:end], minmax))
        return encode_batch_range_sequence(
            np.concatenate(symbols), np.concatenate(cdf_rows)
        )

    def _encode_y_cached(self, y: Tensor, hyper: Tensor, minmax: int) -> bytes:
        """Encode through the experimental slice cache with matching CDF state.

        The cache changes floating-point evaluation order, so it must construct
        the encoder CDF rows as well as the decoder CDF rows. It is deliberately
        separate from the author-stream diagnostic backend: that stream is used
        only for the uncached source comparison.
        """

        if self.range_backend != "batch":
            raise ValueError(
                "FLIC TCA cache is supported by the batch range backend only."
            )
        channels_per_slice = self.M // self.num_slices
        cdf_rows = []
        symbols = []
        state = self.tca.begin_incremental(hyper)
        previous_slice: Tensor | None = None
        for slice_index in range(self.num_slices):
            start = slice_index * channels_per_slice
            end = start + channels_per_slice
            means, scales, _ = self.tca.advance_incremental(state, previous_slice)
            cdf_rows.append(self._slice_cdf_rows(means, scales, minmax))
            symbols.append(self._slice_symbols(y[:, start:end], minmax))
            previous_slice = torch.round(y[:, start:end])
        return encode_batch_range_sequence(
            np.concatenate(symbols), np.concatenate(cdf_rows)
        )

    def compress(self, inputs: Tensor) -> dict[str, object]:
        if inputs.size(0) != 1:
            raise ValueError("FLIC actual coding currently supports batch size one.")
        y = self.g_a(inputs)
        z = self.h_a(y)
        z_strings = self.entropy_bottleneck.compress(z)
        z_hat = self.entropy_bottleneck.decompress(z_strings, z.size()[-2:])
        hyper = torch.cat((self.h_mean_s(z_hat), self.h_scale_s(z_hat)), 1)
        minmax = self._minmax(y)
        if self.use_tca_cache:
            y_string = self._encode_y_cached(y, hyper, minmax)
        else:
            means, scales, _ = self.tca(hyper, torch.round(y))
            y_string = self._encode_y(y, means, scales, minmax)
        return {
            "strings": [[y_string], z_strings],
            "shape": {
                "z": tuple(int(value) for value in z.shape[-2:]),
                "minmax": minmax,
                "range_backend": self.range_backend,
                "tca_cache": self.use_tca_cache,
            },
        }

    def _decode_y_author(
        self,
        z_hat: Tensor,
        hyper: Tensor,
        y_string: bytes,
        minmax: int,
        use_tca_cache: bool,
    ) -> tuple[Tensor, Tensor]:
        _, RangeDecoder = _range_coder_types()
        height, width = z_hat.shape[-2] * 4, z_hat.shape[-1] * 4
        channels_per_slice = self.M // self.num_slices
        y_hat_coded = torch.zeros(
            (1, self.M, height, width), dtype=z_hat.dtype, device=z_hat.device
        )
        lrp_coded = torch.zeros_like(y_hat_coded)
        state = self.tca.begin_incremental(hyper) if use_tca_cache else None
        previous_slice: Tensor | None = None
        with TemporaryDirectory(prefix="caext-flic-") as directory:
            path = Path(directory) / "y.bin"
            path.write_bytes(y_string)
            decoder = RangeDecoder(str(path))
            try:
                for slice_index in range(self.num_slices):
                    start = slice_index * channels_per_slice
                    end = start + channels_per_slice
                    if state is None:
                        means, scales, lrp = self.tca(hyper, y_hat_coded)
                        means, scales, lrp = (
                            means[:, start:end],
                            scales[:, start:end],
                            lrp[:, start:end],
                        )
                    else:
                        means, scales, lrp = self.tca.advance_incremental(
                            state, previous_slice
                        )
                    cdfs = self._author_cdf_rows(means, scales, minmax)
                    decoded = np.empty(
                        (height, width, channels_per_slice), dtype=np.float32
                    )
                    for height_index in range(height):
                        for width_index in range(width):
                            for channel_index in range(channels_per_slice):
                                decoded[height_index, width_index, channel_index] = (
                                    decoder.decode(
                                        1,
                                        cdfs[
                                            height_index, width_index, channel_index
                                        ].tolist(),
                                    )[0]
                                    - minmax
                                )
                    previous_slice = (
                        torch.from_numpy(decoded).permute(2, 0, 1).unsqueeze(0)
                    )
                    previous_slice = previous_slice.to(
                        device=z_hat.device, dtype=z_hat.dtype
                    )
                    y_hat_coded[:, start:end] = previous_slice
                    lrp_coded[:, start:end] = lrp
            finally:
                decoder.close()
        return y_hat_coded, lrp_coded

    def _decode_y_batch(
        self,
        z_hat: Tensor,
        hyper: Tensor,
        y_string: bytes,
        minmax: int,
        use_tca_cache: bool,
    ) -> tuple[Tensor, Tensor]:
        height, width = z_hat.shape[-2] * 4, z_hat.shape[-1] * 4
        channels_per_slice = self.M // self.num_slices
        y_hat_coded = torch.zeros(
            (1, self.M, height, width), dtype=z_hat.dtype, device=z_hat.device
        )
        lrp_coded = torch.zeros_like(y_hat_coded)
        decoder = open_batch_range_decoder(y_string)
        state = self.tca.begin_incremental(hyper) if use_tca_cache else None
        previous_slice: Tensor | None = None
        for slice_index in range(self.num_slices):
            start = slice_index * channels_per_slice
            end = start + channels_per_slice
            if state is None:
                means, scales, lrp = self.tca(hyper, y_hat_coded)
                means, scales, lrp = (
                    means[:, start:end],
                    scales[:, start:end],
                    lrp[:, start:end],
                )
            else:
                means, scales, lrp = self.tca.advance_incremental(state, previous_slice)
            cdf_rows = self._slice_cdf_rows(means, scales, minmax)
            decoded = decoder.decode_many(cdf_rows, 16).reshape(
                height, width, channels_per_slice
            )
            decoded = decoded.astype(np.float32, copy=False) - minmax
            y_hat_slice = torch.from_numpy(decoded).permute(2, 0, 1).unsqueeze(0)
            y_hat_slice = y_hat_slice.to(device=z_hat.device, dtype=z_hat.dtype)
            y_hat_coded[:, start:end] = y_hat_slice
            lrp_coded[:, start:end] = lrp
            previous_slice = y_hat_slice
        return y_hat_coded, lrp_coded

    def _decode_y(
        self,
        z_hat: Tensor,
        hyper: Tensor,
        y_string: bytes,
        minmax: int,
        range_backend: str,
        use_tca_cache: bool,
    ) -> tuple[Tensor, Tensor]:
        if range_backend == "author":
            return self._decode_y_author(z_hat, hyper, y_string, minmax, use_tca_cache)
        if range_backend == "batch":
            return self._decode_y_batch(z_hat, hyper, y_string, minmax, use_tca_cache)
        raise ValueError(f"Unsupported FLIC range backend: {range_backend!r}.")

    def decompress(
        self, strings: Sequence[object], shape: Mapping[str, object]
    ) -> dict[str, Tensor]:
        if len(strings) != 2:
            raise ValueError("FLIC bitstream must contain y and z stream groups.")
        y_streams, z_strings = strings
        if not isinstance(y_streams, Sequence) or len(y_streams) != 1:
            raise ValueError("FLIC bitstream must contain exactly one y stream.")
        if not isinstance(y_streams[0], bytes):
            raise TypeError("FLIC y stream must be bytes.")
        if not isinstance(z_strings, Sequence) or not all(
            isinstance(value, bytes) for value in z_strings
        ):
            raise TypeError("FLIC z stream group must contain bytes.")
        z_shape = shape.get("z")
        minmax = shape.get("minmax")
        range_backend = shape.get("range_backend")
        use_tca_cache = shape.get("tca_cache", False)
        if not isinstance(z_shape, Sequence) or len(z_shape) != 2:
            raise ValueError("FLIC shape.z must be a two-element sequence.")
        if not isinstance(minmax, int) or minmax < 1:
            raise ValueError("FLIC shape.minmax must be a positive integer.")
        if range_backend not in {"batch", "author"}:
            raise ValueError("FLIC shape.range_backend must be 'batch' or 'author'.")
        if not isinstance(use_tca_cache, bool):
            raise ValueError("FLIC shape.tca_cache must be a boolean.")
        z_hat = self.entropy_bottleneck.decompress(
            list(z_strings), (int(z_shape[0]), int(z_shape[1]))
        )
        hyper = torch.cat((self.h_mean_s(z_hat), self.h_scale_s(z_hat)), 1)
        y_hat_coded, lrp = self._decode_y(
            z_hat, hyper, y_streams[0], minmax, range_backend, use_tca_cache
        )
        return {"x_hat": self.g_s(y_hat_coded + 0.5 * torch.tanh(lrp)).clamp_(0, 1)}
