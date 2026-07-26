"""Entroformer unidirectional image-compression compatibility model.

The public Entroformer checkpoints store seven serialized author modules rather
than a tensor-only state dictionary. A one-time, isolated exporter flattens
those module states into this model's matching parameter layout; normal
runtime only accepts the resulting standard artifact.

The neural transform, quantization rule, Gaussian likelihood and raster
autoregressive schedule follow the released unidirectional MSE configuration.
The author ``torchac``/JIT ``.bin`` transport is deliberately not a runtime
dependency. This model regenerates finite 16-bit CDFs and uses CompressAI's
buffered rANS API through the ordinary ``strings`` interface. Image and latent
shapes remain interface syntax, so they are not payload-accounted by the
research evaluator.
"""

from __future__ import annotations

import math

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch import Tensor

from compressai.ans import BufferedRansEncoder, RansDecoder
from compressai.registry import register_model

from .base import CompressionModel

__all__ = ["Entroformer"]


_SYMBOL_MIN = -128
_SYMBOL_MAX = 127
_SYMBOL_COUNT = _SYMBOL_MAX - _SYMBOL_MIN + 1
_CDF_PRECISION = 16
# Keep the released full-matrix arithmetic for ordinary source diagnostics.
# Larger real benchmark images use the equivalent query-chunked evaluation so
# the contextual-position tensor never scales as O((HW)^2 * dim_head).
_FULL_ATTENTION_TOKEN_LIMIT = 2048
_ATTENTION_QUERY_CHUNK = 128


@dataclass(frozen=True)
class _ChunkedPositionBias:
    """Lazy contextual-position provider shared by one Transformer stage."""

    attention: "_Attention"
    shape_2d: tuple[int, int]


@dataclass
class _CausalKVCache:
    """Preallocated per-layer state for raster causal Entroformer coding."""

    height: int
    width: int
    keys: list[Tensor]
    values: list[Tensor]
    position: int
    prediction: Tensor


def _to_tokens(value: Tensor) -> Tensor:
    """Convert an NCHW feature map into the author's row-major token order."""

    batch, channels, height, width = value.shape
    return value.permute(0, 2, 3, 1).reshape(batch, height * width, channels)


def _from_tokens(value: Tensor, height: int, width: int) -> Tensor:
    """Restore an NCHW feature map from the author's row-major token order."""

    batch, _, channels = value.shape
    return value.reshape(batch, height, width, channels).permute(0, 3, 1, 2)


class _LowerBound(torch.autograd.Function):
    """Checkpoint-compatible lower bound used by the released GDN layers."""

    @staticmethod
    def forward(ctx: Any, value: Tensor, bound: Tensor) -> Tensor:
        expanded_bound = torch.ones_like(value) * bound.to(
            device=value.device, dtype=value.dtype
        )
        ctx.save_for_backward(value, expanded_bound)
        return torch.maximum(value, expanded_bound)

    @staticmethod
    def backward(ctx: Any, grad_output: Tensor) -> tuple[Tensor, None]:
        value, bound = ctx.saved_tensors
        pass_through = (value >= bound) | (grad_output < 0)
        return pass_through.to(grad_output.dtype) * grad_output, None


class _GDN(nn.Module):
    """The released GDN parameterization, retaining its state-dict names."""

    def __init__(
        self,
        channels: int,
        *,
        inverse: bool = False,
        beta_min: float = 1e-6,
        gamma_init: float = 0.1,
        reparam_offset: float = 2**-18,
    ) -> None:
        super().__init__()
        self.inverse = bool(inverse)
        self.pedestal = reparam_offset**2
        # These source attributes intentionally stay ordinary tensors rather
        # than state buffers, matching the released serialized modules.
        self.beta_bound = torch.tensor([(beta_min + self.pedestal) ** 0.5])
        self.gamma_bound = torch.tensor([reparam_offset])
        self.beta = nn.Parameter(torch.sqrt(torch.ones(channels) + self.pedestal))
        gamma = gamma_init * torch.eye(channels) + self.pedestal
        self.gamma = nn.Parameter(torch.sqrt(gamma))

    def forward(self, value: Tensor) -> Tensor:
        unfolded = value.ndim == 5
        if unfolded:
            batch, channels, depth, width, height = value.shape
            value = value.reshape(batch, channels, depth * width, height)
        else:
            channels = value.shape[1]

        beta = _LowerBound.apply(self.beta, self.beta_bound)
        beta = beta.square() - self.pedestal
        gamma = _LowerBound.apply(self.gamma, self.gamma_bound)
        gamma = (gamma.square() - self.pedestal).reshape(channels, channels, 1, 1)
        norm = torch.sqrt(F.conv2d(value.square(), gamma, beta))
        result = value * norm if self.inverse else value / norm
        if unfolded:
            result = result.reshape(batch, channels, depth, width, height)
        return result


class _Upsample(nn.Module):
    """Named transposed-convolution wrapper used by the released decoder."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
        output_padding: int = 0,
    ) -> None:
        super().__init__()
        self.transpose = nn.ConvTranspose2d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            output_padding=output_padding,
            padding_mode="zeros",
        )

    def forward(self, value: Tensor) -> Tensor:
        return self.transpose(value)


class _PixelShuffleUpsample(nn.Module):
    """Released hyper-synthesis upsample with checkpoint-compatible names."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        kernel_size: int = 3,
        scale: int = 2,
    ) -> None:
        super().__init__()
        self.conv2d = nn.Conv2d(
            in_channels,
            out_channels * scale**2,
            kernel_size,
            padding=kernel_size // 2,
            padding_mode="zeros",
        )
        self.up = nn.PixelShuffle(scale)

    def forward(self, value: Tensor) -> Tensor:
        return self.up(self.conv2d(value))


class _Balle2Encoder(nn.Module):
    """Four-stride analysis transform used by the released checkpoint."""

    def __init__(
        self, channels: int, latent_channels: int, *, norm: str = "GDN"
    ) -> None:
        super().__init__()
        if norm != "GDN":
            raise ValueError("The released Entroformer MSE checkpoint requires GDN.")
        self.channel = int(channels)
        self.last_channel = int(latent_channels)
        self.norm = _GDN
        self.encoder = nn.Sequential(
            nn.Conv2d(3, channels, 5, stride=2, padding=2, padding_mode="zeros"),
            self.norm(channels),
            nn.Conv2d(channels, channels, 5, stride=2, padding=2, padding_mode="zeros"),
            self.norm(channels),
            nn.Conv2d(channels, channels, 5, stride=2, padding=2, padding_mode="zeros"),
            self.norm(channels),
            nn.Conv2d(
                channels,
                latent_channels,
                5,
                stride=2,
                padding=2,
                padding_mode="zeros",
            ),
        )

    def forward(self, value: Tensor) -> Tensor:
        return self.encoder(value)


class _Balle2Decoder(nn.Module):
    """Four-stride synthesis transform used by the released checkpoint."""

    def __init__(
        self, channels: int, latent_channels: int, *, norm: str = "GDN"
    ) -> None:
        super().__init__()
        if norm != "GDN":
            raise ValueError("The released Entroformer MSE checkpoint requires GDN.")
        self.channel = int(channels)
        self.last_channel = int(latent_channels)
        self.norm = _GDN
        self.decoder = nn.Sequential(
            _Upsample(
                latent_channels,
                channels,
                kernel_size=5,
                stride=2,
                padding=2,
                output_padding=1,
            ),
            self.norm(channels, inverse=True),
            _Upsample(
                channels, channels, kernel_size=5, stride=2, padding=2, output_padding=1
            ),
            self.norm(channels, inverse=True),
            _Upsample(
                channels, channels, kernel_size=5, stride=2, padding=2, output_padding=1
            ),
            self.norm(channels, inverse=True),
            _Upsample(
                channels, 3, kernel_size=5, stride=2, padding=2, output_padding=1
            ),
        )

    def forward(self, value: Tensor) -> Tensor:
        return self.decoder(value)


class _Entropy(nn.Module):
    """The channel-wise hyperprior density from the released model."""

    def __init__(self, channels: int, *, bin_size: float = 1.0) -> None:
        super().__init__()
        self.bin_size = float(bin_size)
        self.mu = nn.Parameter(torch.zeros((1, channels, 1, 1)))
        self.log_sigma = nn.Parameter(torch.zeros((1, channels, 1, 1)))

    @staticmethod
    def _normal_cdf(value: Tensor) -> Tensor:
        return 0.5 * torch.erfc(value * -(2**-0.5))

    def forward(self, value: Tensor) -> Tensor:
        centered = (value - self.mu).abs()
        inverse_std = torch.exp(-self.log_sigma)
        plus = inverse_std * (-centered + self.bin_size / 2)
        minus = inverse_std * (-centered - self.bin_size / 2)
        return (self._normal_cdf(plus) - self._normal_cdf(minus)).clamp_min(1e-12)


class _TransformerConfig:
    """Lightweight structural settings shared by Entroformer transformer blocks."""

    def __init__(
        self,
        *,
        dim: int,
        num_layers: int,
        num_heads: int,
        dim_head: int,
        relative_attention_num_buckets: int,
        dropout_rate: float,
        scale: bool,
        mlp_ratio: int,
        mask_ratio: float,
        rpe_mode: str,
        attn_topk: int,
    ) -> None:
        self.dim = int(dim)
        self.num_layers = int(num_layers)
        self.num_heads = int(num_heads)
        self.dim_head = int(dim_head)
        self.relative_attention_num_buckets = int(relative_attention_num_buckets)
        self.dropout_rate = float(dropout_rate)
        self.scale = bool(scale)
        self.mlp_ratio = int(mlp_ratio)
        self.mask_ratio = float(mask_ratio)
        self.rpe_mode = str(rpe_mode)
        self.attn_topk = int(attn_topk)


class _FeedForward(nn.Module):
    def __init__(self, dim: int, mlp_ratio: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim * mlp_ratio),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(dim * mlp_ratio, dim),
            nn.Dropout(dropout),
        )

    def forward(self, value: Tensor) -> Tensor:
        return self.net(value)


class _PreNorm(nn.Module):
    def __init__(self, dim: int, function: nn.Module) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fn = function

    def forward(self, value: Tensor) -> Tensor:
        return self.fn(self.norm(value))


class _Attention(nn.Module):
    """Contextual relative-position self-attention from the released model."""

    def __init__(
        self, config: _TransformerConfig, *, has_relative_attention_bias: bool
    ) -> None:
        super().__init__()
        if config.relative_attention_num_buckets % 2 != 1:
            raise ValueError("Entroformer relative-position bucket count must be odd.")
        self.is_decoder = True
        self.has_relative_attention_bias = bool(has_relative_attention_bias)
        self.relative_attention_num_buckets = config.relative_attention_num_buckets
        self.dim = config.dim
        self.key_value_proj_dim = config.dim_head
        self.n_heads = config.num_heads
        self.n_heads_rpe = config.num_heads
        self.dropout = config.dropout_rate
        self.inner_dim = self.n_heads * self.key_value_proj_dim
        self.scale = self.dim**-0.5 if config.scale else 1.0
        self.qkv = nn.Linear(self.dim, self.inner_dim * 3, bias=False)
        self.o = nn.Linear(self.inner_dim, self.dim, bias=False)
        if self.has_relative_attention_bias:
            bucket_count = self.relative_attention_num_buckets**2
            self.relative_attention_bias = nn.Embedding(
                bucket_count, self.key_value_proj_dim
            )

    def _compute_bias(self, height: int, width: int) -> Tensor:
        buckets = self.relative_attention_num_buckets
        half = buckets // 2
        device = self.qkv.weight.device
        vertical = torch.arange(height, dtype=torch.long, device=device)
        vertical = vertical[None, :] - vertical[:, None]
        horizontal = torch.arange(width, dtype=torch.long, device=device)
        horizontal = horizontal[None, :] - horizontal[:, None]
        # Keep the source's H/W flattening order: token i is (row, column)
        # with the column coordinate changing fastest.
        vertical = (
            vertical.repeat(width, width)
            .reshape(width, height, width, height)
            .permute(1, 0, 3, 2)
            .contiguous()
            .reshape(height * width, -1)
        )
        horizontal = horizontal.repeat(height, height).reshape(height * width, -1)
        nearby = vertical.abs() + horizontal.abs() <= half
        relative = (vertical + half) * buckets + horizontal + half
        relative = torch.where(nearby, relative, torch.zeros_like(relative))
        return self.relative_attention_bias(relative)

    def _compute_bias_rows(
        self,
        height: int,
        width: int,
        *,
        query_start: int,
        query_stop: int,
        key_length: int,
    ) -> Tensor:
        """Build a query-row chunk of the released contextual position bias."""

        if not self.has_relative_attention_bias:
            raise RuntimeError("Only the shared relative-bias layer may provide rows.")
        device = self.qkv.weight.device
        query = torch.arange(query_start, query_stop, device=device)
        key = torch.arange(key_length, device=device)
        vertical = key[None, :] // width - query[:, None] // width
        horizontal = key[None, :] % width - query[:, None] % width
        buckets = self.relative_attention_num_buckets
        half = buckets // 2
        nearby = vertical.abs() + horizontal.abs() <= half
        relative = (vertical + half) * buckets + horizontal + half
        relative = torch.where(nearby, relative, torch.zeros_like(relative))
        return self.relative_attention_bias(relative)

    def _reshape_heads(self, value: Tensor, batch: int) -> Tensor:
        return value.reshape(
            batch, -1, self.n_heads, self.key_value_proj_dim
        ).transpose(1, 2)

    def forward(
        self,
        hidden_states: Tensor,
        *,
        shape_2d: tuple[int, int],
        attention_mask: Tensor | None,
        position_bias: Tensor | None,
        topk: int,
    ) -> tuple[Tensor, Tensor]:
        batch, sequence_length, _ = hidden_states.shape
        qkv = self.qkv(hidden_states).reshape(batch, -1, 3)

        query, key, values = (
            self._reshape_heads(qkv[..., index], batch) for index in range(3)
        )
        scores = torch.matmul(query, key.transpose(3, 2))
        if position_bias is None:
            position_bias = self._compute_bias(*shape_2d)
        contextual_query = query.permute(2, 0, 1, 3).reshape(
            sequence_length, batch * self.n_heads, self.key_value_proj_dim
        )
        contextual = torch.matmul(contextual_query, position_bias.transpose(1, 2))
        contextual = contextual.reshape(
            sequence_length, batch, self.n_heads, sequence_length
        ).permute(1, 2, 0, 3)
        scores = (scores + contextual) * self.scale

        if attention_mask is not None:
            if attention_mask.shape[-1] != scores.shape[-1]:
                raise ValueError("Entroformer attention mask has incorrect dimensions.")
            scores = scores.masked_fill(
                ~attention_mask[:, None, :, :], -torch.finfo(scores.dtype).max
            )
        if topk != -1:
            values_topk = scores.topk(
                min(int(topk), sequence_length), dim=-1, largest=True, sorted=True
            ).values
            threshold = values_topk[..., -1:].expand_as(scores)
            scores = scores.masked_fill(
                scores < threshold, -torch.finfo(scores.dtype).max
            )

        weights = F.softmax(scores.float(), dim=-1).to(dtype=scores.dtype)
        weights = F.dropout(weights, p=self.dropout, training=self.training)
        output = torch.matmul(weights, values)
        output = output.transpose(1, 2).reshape(batch, sequence_length, self.inner_dim)
        return self.o(output), position_bias

    def forward_chunked(
        self,
        hidden_states: Tensor,
        *,
        shape_2d: tuple[int, int],
        position_bias: Tensor | _ChunkedPositionBias | None,
        topk: int,
        causal: bool,
        query_chunk_size: int = _ATTENTION_QUERY_CHUNK,
    ) -> tuple[Tensor, _ChunkedPositionBias]:
        """Evaluate long attention in query chunks without an HW×HW×D tensor."""

        batch, sequence_length, _ = hidden_states.shape
        height, width = shape_2d
        if sequence_length != height * width:
            raise ValueError("Entroformer attention shape does not match token count.")
        if position_bias is None:
            provider = _ChunkedPositionBias(self, shape_2d)
        elif isinstance(position_bias, _ChunkedPositionBias):
            provider = position_bias
        else:
            raise TypeError("Chunked attention cannot consume a dense position bias.")

        qkv = self.qkv(hidden_states).reshape(batch, -1, 3)
        query, key, values = (
            self._reshape_heads(qkv[..., index], batch) for index in range(3)
        )
        outputs: list[Tensor] = []
        maximum = -torch.finfo(query.dtype).max
        key_positions = torch.arange(sequence_length, device=query.device)
        for start in range(0, sequence_length, query_chunk_size):
            stop = min(start + query_chunk_size, sequence_length)
            current_query = query[:, :, start:stop]
            scores = torch.matmul(current_query, key.transpose(3, 2))
            row_bias = provider.attention._compute_bias_rows(
                height,
                width,
                query_start=start,
                query_stop=stop,
                key_length=sequence_length,
            )
            contextual_query = current_query.permute(2, 0, 1, 3).reshape(
                stop - start, batch * self.n_heads, self.key_value_proj_dim
            )
            contextual = torch.matmul(
                contextual_query, row_bias.transpose(1, 2)
            ).reshape(stop - start, batch, self.n_heads, sequence_length)
            scores = (scores + contextual.permute(1, 2, 0, 3)) * self.scale
            if causal:
                query_positions = torch.arange(start, stop, device=query.device)
                allowed = key_positions[None, :] <= query_positions[:, None]
                scores = scores.masked_fill(~allowed[None, None], maximum)
            if topk != -1:
                values_topk = scores.topk(
                    min(int(topk), sequence_length),
                    dim=-1,
                    largest=True,
                    sorted=True,
                ).values
                threshold = values_topk[..., -1:].expand_as(scores)
                scores = scores.masked_fill(scores < threshold, maximum)
            weights = F.softmax(scores.float(), dim=-1).to(dtype=scores.dtype)
            weights = F.dropout(weights, p=self.dropout, training=self.training)
            output = torch.matmul(weights, values)
            outputs.append(
                output.transpose(1, 2).reshape(batch, stop - start, self.inner_dim)
            )
        return self.o(torch.cat(outputs, dim=1)), provider

    def forward_step(
        self,
        hidden_state: Tensor,
        *,
        key_cache: Tensor,
        value_cache: Tensor,
        position: int,
        position_bias: Tensor,
        topk: int,
    ) -> Tensor:
        """Run one causal token against preallocated K/V cache state."""

        batch = hidden_state.shape[0]
        qkv = self.qkv(hidden_state).reshape(batch, -1, 3)
        query, key, values = (
            self._reshape_heads(qkv[..., index], batch) for index in range(3)
        )
        key_cache[:, :, position : position + 1].copy_(key)
        value_cache[:, :, position : position + 1].copy_(values)
        keys = key_cache[:, :, : position + 1]
        values = value_cache[:, :, : position + 1]
        scores = torch.matmul(query, keys.transpose(3, 2))
        contextual_query = query.permute(2, 0, 1, 3).reshape(
            1, batch * self.n_heads, self.key_value_proj_dim
        )
        contextual = torch.matmul(
            contextual_query, position_bias.transpose(1, 2)
        ).reshape(1, batch, self.n_heads, position + 1)
        scores = (scores + contextual.permute(1, 2, 0, 3)) * self.scale
        if topk != -1:
            values_topk = scores.topk(
                min(int(topk), position + 1), dim=-1, largest=True, sorted=True
            ).values
            threshold = values_topk[..., -1:].expand_as(scores)
            scores = scores.masked_fill(
                scores < threshold, -torch.finfo(scores.dtype).max
            )
        weights = F.softmax(scores.float(), dim=-1).to(dtype=scores.dtype)
        weights = F.dropout(weights, p=self.dropout, training=self.training)
        output = torch.matmul(weights, values)
        output = output.transpose(1, 2).reshape(batch, 1, self.inner_dim)
        return self.o(output)


class _AttentionBlock(nn.Module):
    def __init__(
        self, config: _TransformerConfig, *, has_relative_attention_bias: bool
    ) -> None:
        super().__init__()
        self.SelfAttention = _Attention(
            config, has_relative_attention_bias=has_relative_attention_bias
        )
        self.layer_norm = nn.LayerNorm(config.dim)
        self.dropout = nn.Dropout(config.dropout_rate)

    def forward(
        self,
        hidden_states: Tensor,
        *,
        shape_2d: tuple[int, int],
        attention_mask: Tensor | None,
        position_bias: Tensor | _ChunkedPositionBias | None,
        topk: int,
        chunked: bool = False,
        causal: bool = False,
    ) -> tuple[Tensor, Tensor | _ChunkedPositionBias]:
        normalized = self.layer_norm(hidden_states)
        if chunked:
            attention, position_bias = self.SelfAttention.forward_chunked(
                normalized,
                shape_2d=shape_2d,
                position_bias=position_bias,
                topk=topk,
                causal=causal,
            )
        else:
            if isinstance(position_bias, _ChunkedPositionBias):
                raise TypeError(
                    "Dense attention cannot consume a chunked position bias."
                )
            attention, position_bias = self.SelfAttention(
                normalized,
                shape_2d=shape_2d,
                attention_mask=attention_mask,
                position_bias=position_bias,
                topk=topk,
            )
        return hidden_states + self.dropout(attention), position_bias


class _TransformerBlock(nn.Module):
    def __init__(
        self, config: _TransformerConfig, *, has_relative_attention_bias: bool
    ) -> None:
        super().__init__()
        self.is_decoder = True
        self.has_cross = False
        self.layer = nn.ModuleList(
            (
                _AttentionBlock(
                    config, has_relative_attention_bias=has_relative_attention_bias
                ),
                _PreNorm(
                    config.dim,
                    _FeedForward(config.dim, config.mlp_ratio, config.dropout_rate),
                ),
            )
        )

    def forward(
        self,
        hidden_states: Tensor,
        *,
        shape_2d: tuple[int, int],
        attention_mask: Tensor | None,
        position_bias: Tensor | _ChunkedPositionBias | None,
        topk: int,
        chunked: bool = False,
        causal: bool = False,
    ) -> tuple[Tensor, Tensor | _ChunkedPositionBias]:
        hidden_states, position_bias = self.layer[0](
            hidden_states,
            shape_2d=shape_2d,
            attention_mask=attention_mask,
            position_bias=position_bias,
            topk=topk,
            chunked=chunked,
            causal=causal,
        )
        return hidden_states + self.layer[-1](hidden_states), position_bias

    def forward_step(
        self,
        hidden_state: Tensor,
        *,
        key_cache: Tensor,
        value_cache: Tensor,
        position: int,
        position_bias: Tensor,
        topk: int,
    ) -> Tensor:
        """Advance one causal token while retaining this block's K/V state."""

        attention_block = self.layer[0]
        attention = attention_block.SelfAttention.forward_step(
            attention_block.layer_norm(hidden_state),
            key_cache=key_cache,
            value_cache=value_cache,
            position=position,
            position_bias=position_bias,
            topk=topk,
        )
        hidden_state = hidden_state + attention_block.dropout(attention)
        return hidden_state + self.layer[-1](hidden_state)


class _TransDecoder(nn.Module):
    """Causal Transformer context model with released parameter names."""

    def __init__(
        self,
        cin: int,
        cout: int,
        *,
        dim: int,
        depth: int,
        heads: int,
        dim_head: int,
        mlp_ratio: int,
        dropout: float,
        position_num: int,
        attn_topk: int,
        rpe_shared: bool = True,
        mask_ratio: float = 0.0,
        att_scale: bool = True,
    ) -> None:
        super().__init__()
        self.cin = int(cin)
        self.cout = int(cout)
        self.rpe_shared = bool(rpe_shared)
        self.mask_ratio = float(mask_ratio)
        self.dim = int(dim)
        self.num_layers = int(depth)
        self.num_heads = int(heads)
        self.dim_head = int(dim_head)
        self.mlp_ratio = int(mlp_ratio)
        self.dropout = float(dropout)
        self.position_num = int(position_num)
        self.attn_topk = int(attn_topk)
        self.att_scale = bool(att_scale)
        self.config = _TransformerConfig(
            dim=dim,
            num_layers=depth,
            num_heads=heads,
            dim_head=dim_head,
            relative_attention_num_buckets=position_num,
            dropout_rate=dropout,
            scale=att_scale,
            mlp_ratio=mlp_ratio,
            mask_ratio=mask_ratio,
            rpe_mode="contextualproduct",
            attn_topk=attn_topk,
        )
        self._build()

    def _build(self) -> None:
        self.to_patch_embedding = (
            nn.Linear(self.cin, self.config.dim) if self.cin else nn.Identity()
        )
        if self.cout:
            self.mlp_head = nn.Sequential(
                nn.LayerNorm(self.config.dim), nn.Linear(self.config.dim, self.cout)
            )
            prediction_channels = self.cout
        else:
            self.mlp_head = nn.Identity()
            prediction_channels = self.config.dim
        self.sos_pred_token = nn.Parameter(torch.randn(1, 1, prediction_channels))
        self.blocks = nn.ModuleList(
            _TransformerBlock(
                self.config,
                has_relative_attention_bias=(index == 0) if self.rpe_shared else True,
            )
            for index in range(self.config.num_layers)
        )

    def get_mask(
        self, batch: int, height: int, width: int
    ) -> tuple[Tensor, None, Tensor, Tensor]:
        sequence_length = height * width
        mask = torch.tril(
            torch.ones((sequence_length, sequence_length), dtype=torch.bool)
        )
        input_mask = torch.ones((height, width), dtype=torch.bool)
        output_mask = torch.ones((height, width), dtype=torch.bool)
        mask = mask.unsqueeze(0).expand(batch, -1, -1)
        input_mask = input_mask[None, None].expand(batch, self.cin, -1, -1)
        output_channels = self.dim if self.cout == 0 else self.cout
        output_mask = output_mask[None, None].expand(batch, output_channels, -1, -1)
        return mask, None, input_mask, output_mask

    def init_coding_cache(
        self,
        height: int,
        width: int,
        *,
        batch: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> _CausalKVCache:
        """Allocate causal K/V state for one raster entropy-coding pass.

        The released decoder is causal, so a prediction for the next raster
        symbol only depends on the already appended prefix.  Keeping those
        per-layer projections turns the original repeated full-prefix
        evaluation into one Transformer step per symbol without changing the
        learned parameter layout or the standard ``compress`` interface.
        """

        if height <= 0 or width <= 0 or batch <= 0:
            raise ValueError("Entroformer coding-cache dimensions must be positive.")
        sequence_length = height * width
        keys: list[Tensor] = []
        values: list[Tensor] = []
        for block in self.blocks:
            attention = block.layer[0].SelfAttention
            shape = (
                batch,
                attention.n_heads,
                sequence_length,
                attention.key_value_proj_dim,
            )
            keys.append(torch.empty(shape, dtype=dtype, device=device))
            values.append(torch.empty(shape, dtype=dtype, device=device))
        prediction = self.sos_pred_token.to(device=device, dtype=dtype).expand(
            batch, -1, -1
        )
        return _CausalKVCache(
            height=height,
            width=width,
            keys=keys,
            values=values,
            position=0,
            prediction=prediction,
        )

    @staticmethod
    def coding_prediction(cache: _CausalKVCache) -> Tensor:
        """Return the current ``(B, 1, D)`` prediction before the next symbol."""

        return cache.prediction

    def append_coding_symbol(self, cache: _CausalKVCache, value: Tensor) -> None:
        """Append one known latent symbol and advance the causal prediction."""

        if not cache.keys:
            raise ValueError("Entroformer coding cache must contain Transformer state.")
        batch = cache.keys[0].shape[0]
        if value.shape != (batch, self.cin, 1, 1):
            raise ValueError(
                "Entroformer coding cache expects one N×C×1×1 latent symbol."
            )
        if cache.position >= cache.height * cache.width:
            raise ValueError("Entroformer coding cache is already full.")
        if len(cache.keys) != len(self.blocks) or len(cache.values) != len(self.blocks):
            raise ValueError(
                "Entroformer coding cache does not match Transformer depth."
            )

        hidden_state = self.to_patch_embedding(_to_tokens(value))
        shared_position_bias: Tensor | None = None
        for index, block in enumerate(self.blocks):
            attention = block.layer[0].SelfAttention
            if attention.has_relative_attention_bias:
                position_bias = attention._compute_bias_rows(
                    cache.height,
                    cache.width,
                    query_start=cache.position,
                    query_stop=cache.position + 1,
                    key_length=cache.position + 1,
                )
                if shared_position_bias is None:
                    shared_position_bias = position_bias
            else:
                if shared_position_bias is None:
                    raise RuntimeError(
                        "Entroformer relative-position sharing lacks a source bias layer."
                    )
                position_bias = shared_position_bias
            hidden_state = block.forward_step(
                hidden_state,
                key_cache=cache.keys[index],
                value_cache=cache.values[index],
                position=cache.position,
                position_bias=position_bias,
                topk=self.attn_topk,
            )
        cache.prediction = self.mlp_head(hidden_state)
        cache.position += 1

    def forward(self, value: Tensor) -> Tensor:
        value = value.clone()
        batch, _, height, width = value.shape
        if height * width > _FULL_ATTENTION_TOKEN_LIMIT:
            # All input/output masks are true for the released inference
            # protocol.  Avoid materializing the all-true matrix and let each
            # attention block obtain only the relative-position rows it uses.
            hidden_states = self.to_patch_embedding(_to_tokens(value))
            position_bias: Tensor | _ChunkedPositionBias | None = None
            for block in self.blocks:
                hidden_states, position_bias = block(
                    hidden_states,
                    shape_2d=(height, width),
                    attention_mask=None,
                    position_bias=position_bias,
                    topk=self.attn_topk,
                    chunked=True,
                    causal=True,
                )
            output = self.mlp_head(hidden_states)
            sos = self.sos_pred_token.expand(batch, -1, -1)
            output = torch.cat((sos, output[:, :-1, :]), dim=1)
            return _from_tokens(output, height, width)

        mask, _, input_mask, output_mask = self.get_mask(batch, height, width)
        mask = mask.to(value.device)
        value.masked_fill_(~input_mask.to(value.device), 0.0)
        hidden_states = self.to_patch_embedding(_to_tokens(value))
        position_bias: Tensor | None = None
        topk = self.attn_topk
        for block in self.blocks:
            hidden_states, position_bias = block(
                hidden_states,
                shape_2d=(height, width),
                attention_mask=mask,
                position_bias=position_bias,
                topk=topk,
            )
        output = self.mlp_head(hidden_states)
        sos = self.sos_pred_token.expand(batch, -1, -1)
        output = torch.cat((sos, output[:, :-1, :]), dim=1)
        output = _from_tokens(output, height, width)
        return output.masked_fill(~output_mask.to(value.device), 0.0)


class _TransHyperScale(_TransDecoder):
    """Entroformer hyper-analysis or hyper-synthesis Transformer stack."""

    def __init__(
        self,
        cin: int,
        cout: int,
        *,
        scale: int,
        down: bool,
        dim: int,
        depth: int,
        heads: int,
        dim_head: int,
        mlp_ratio: int,
        dropout: float,
        position_num: int,
        attn_topk: int,
        rpe_shared: bool = True,
    ) -> None:
        self.scale = int(scale)
        self.down = bool(down)
        super().__init__(
            cin,
            cout,
            dim=dim,
            depth=depth,
            heads=heads,
            dim_head=dim_head,
            mlp_ratio=mlp_ratio,
            dropout=dropout,
            position_num=position_num,
            attn_topk=attn_topk,
            rpe_shared=rpe_shared,
        )

    def _build(self) -> None:
        self.to_patch_embedding = (
            nn.Linear(self.cin, self.config.dim) if self.cin else nn.Identity()
        )
        self.mlp_head = (
            nn.Sequential(
                nn.LayerNorm(self.config.dim), nn.Linear(self.config.dim, self.cout)
            )
            if self.cout
            else nn.Identity()
        )
        if self.down:
            self.scale_blocks = nn.ModuleList(
                nn.Conv2d(self.config.dim, self.config.dim, 3, stride=2, padding=1)
                for _ in range(self.scale)
            )
        else:
            self.scale_blocks = nn.ModuleList(
                _PixelShuffleUpsample(
                    self.config.dim, self.config.dim, kernel_size=3, scale=2
                )
                for _ in range(self.scale)
            )

        stages: list[nn.ModuleList] = []
        blocks_per_stage = self.config.num_layers // 2 // (self.scale + 1)
        for _ in range(self.scale + 1):
            stages.append(
                nn.ModuleList(
                    _TransformerBlock(
                        self.config,
                        has_relative_attention_bias=(
                            (index == 0) if self.rpe_shared else True
                        ),
                    )
                    for index in range(blocks_per_stage)
                )
            )
            next_bucket_count = self.config.relative_attention_num_buckets // 2
            if next_bucket_count % 2 == 0:
                next_bucket_count += 1
            self.config.relative_attention_num_buckets = max(next_bucket_count, 5)
        if not self.down:
            stages.reverse()
        self.trans_blocks = nn.ModuleList(stages)

    def get_mask(
        self, batch: int, height: int, width: int
    ) -> tuple[list[Tensor], None, Tensor, Tensor]:
        mask_list: list[Tensor] = []
        sequence_length, current_height, current_width = height * width, height, width
        for _ in range(self.scale + 1):
            mask = torch.ones(
                (current_height, current_width, current_height, current_width),
                dtype=torch.bool,
            ).reshape(sequence_length, sequence_length)
            mask_list.append(mask.unsqueeze(0).expand(batch, -1, -1))
            if self.down:
                sequence_length //= 4
                current_height //= 2
                current_width //= 2
            else:
                sequence_length *= 4
                current_height *= 2
                current_width *= 2
        input_mask = torch.ones((height, width), dtype=torch.bool)
        output_mask = torch.ones((height, width), dtype=torch.bool)
        input_mask = input_mask[None, None].expand(batch, self.cin, -1, -1)
        output_channels = self.dim if self.cout == 0 else self.cout
        output_mask = output_mask[None, None].expand(batch, output_channels, -1, -1)
        return mask_list, None, input_mask, output_mask

    def forward(self, value: Tensor) -> Tensor:
        batch, _, height, width = value.shape
        stage_height, stage_width = height, width
        stage_sizes: list[int] = []
        for _ in range(self.scale + 1):
            stage_sizes.append(stage_height * stage_width)
            if self.down:
                stage_height //= 2
                stage_width //= 2
            else:
                stage_height *= 2
                stage_width *= 2
        if max(stage_sizes) <= _FULL_ATTENTION_TOKEN_LIMIT:
            mask_list: list[Tensor | None] = [
                mask.to(value.device) for mask in self.get_mask(batch, height, width)[0]
            ]
        else:
            # Hyper-transform masks are all true in released inference.  Do
            # not allocate them when any stage needs chunked attention.
            mask_list = [None] * (self.scale + 1)
        hidden_states = self.to_patch_embedding(_to_tokens(value))
        if self.attn_topk == -1:
            topk_list = [-1] * (self.scale + 1)
        else:
            topk_list = [
                max(2, self.attn_topk // (2**index)) for index in range(self.scale + 1)
            ]
            if not self.down:
                topk_list.reverse()

        for index, scale_block in enumerate(self.scale_blocks):
            position_bias: Tensor | _ChunkedPositionBias | None = None
            chunked = height * width > _FULL_ATTENTION_TOKEN_LIMIT
            for block in self.trans_blocks[index]:
                hidden_states, position_bias = block(
                    hidden_states,
                    shape_2d=(height, width),
                    attention_mask=mask_list[index],
                    position_bias=position_bias,
                    topk=topk_list[index],
                    chunked=chunked,
                    causal=False,
                )
            hidden_states = _from_tokens(hidden_states, height, width)
            hidden_states = scale_block(hidden_states)
            if self.down:
                height //= 2
                width //= 2
            else:
                height *= 2
                width *= 2
            hidden_states = _to_tokens(hidden_states)

        position_bias = None
        chunked = height * width > _FULL_ATTENTION_TOKEN_LIMIT
        for block in self.trans_blocks[-1]:
            hidden_states, position_bias = block(
                hidden_states,
                shape_2d=(height, width),
                attention_mask=mask_list[-1],
                position_bias=position_bias,
                topk=topk_list[-1],
                chunked=chunked,
                causal=False,
            )
        return _from_tokens(self.mlp_head(hidden_states), height, width)


class _GaussianConditionalNLL(nn.Module):
    """The released one-component Gaussian mixture likelihood formula."""

    def __init__(self, *, table_range: int) -> None:
        super().__init__()
        self.table_range = int(table_range)

    @staticmethod
    def _normal_cdf(value: Tensor) -> Tensor:
        return 0.5 * torch.erfc(value * -(2**-0.5))

    def forward(self, symbols: Tensor, parameters: Tensor) -> Tensor:
        batch, channels, height, width = symbols.shape
        if parameters.shape != (batch, channels * 2, height, width):
            raise ValueError(
                "Entroformer conditional parameters must have exactly two values per channel."
            )
        parameters = parameters.reshape(batch, 2, channels, 1, height, width)
        log_scales = parameters[:, 0].clamp_min(-7.0)
        means = parameters[:, 1]
        centered = (symbols.reshape(batch, channels, 1, height, width) - means).abs()
        inverse_std = torch.exp(-log_scales)
        plus = inverse_std * (-centered + 0.5)
        minus = inverse_std * (-centered - 0.5)
        probability = (self._normal_cdf(plus) - self._normal_cdf(minus)).clamp_min(
            1e-12
        )
        return -torch.log(probability).squeeze(2)


def _round_symbols(value: Tensor) -> Tensor:
    """Match the author's eval-mode ``floor(x + 0.5)`` quantizer."""

    return torch.floor(value + 0.5).clamp(_SYMBOL_MIN, _SYMBOL_MAX)


def _finite_cdf_from_pmf(probabilities: Tensor) -> Tensor:
    """Build strictly increasing 16-bit CDF rows without per-symbol Python loops.

    The construction mirrors the finite-CDF normalization used by float-CDF
    arithmetic coders: normalize the finite support, reserve one count for
    every symbol, then round the remaining mass. It is deliberately a target
    rANS transport, not a claim of byte identity with the author's ``.bin``.
    """

    if probabilities.shape[-1] != _SYMBOL_COUNT:
        raise ValueError("Entroformer PMF rows must span exactly 256 symbols.")
    probabilities = probabilities.float().clamp_min(1e-12)
    probabilities = probabilities / probabilities.sum(dim=-1, keepdim=True)
    cumulative = F.pad(probabilities.cumsum(dim=-1), (1, 0))
    total = 1 << _CDF_PRECISION
    reserved = total - _SYMBOL_COUNT
    offsets = torch.arange(
        _SYMBOL_COUNT + 1, dtype=cumulative.dtype, device=cumulative.device
    )
    cdf = torch.round(cumulative * reserved) + offsets
    cdf[..., 0] = 0
    cdf[..., -1] = total
    return cdf.to(dtype=torch.int32)


@register_model("entroformer")
@register_model("entroformer-unidirectional")
class Entroformer(CompressionModel):
    """Released Entroformer unidirectional MSE architecture.

    The public MSE curve fixes all architecture parameters. Each quality point
    has its own standard artifact; the class therefore exposes no hidden
    quality switch or cross-point state sharing.
    """

    input_multiple = 64

    def __init__(
        self,
        channels: int = 192,
        latent_channels: int = 384,
        hyper_channels: int = 192,
        dim: int = 384,
        depth: int = 6,
        heads: int = 6,
        dim_head: int = 64,
        mlp_ratio: int = 4,
        hyper_scale: int = 2,
        position_num: int = 7,
        attn_topk: int = 32,
        table_range: int = 128,
        **_: object,
    ) -> None:
        super().__init__()
        expected = (192, 384, 192, 384, 6, 6, 64, 4, 2, 7, 32, 128)
        received = (
            channels,
            latent_channels,
            hyper_channels,
            dim,
            depth,
            heads,
            dim_head,
            mlp_ratio,
            hyper_scale,
            position_num,
            attn_topk,
            table_range,
        )
        if tuple(int(value) for value in received) != expected:
            raise ValueError(
                "The released unidirectional Entroformer checkpoint requires "
                "C=192, S=384, Z=192, dim=384, depth=6, heads=6, dim_head=64, "
                "mlp_ratio=4, hyper_scale=2, position_num=7, attn_topk=32, "
                "and table_range=128."
            )
        self.channels = int(channels)
        self.latent_channels = int(latent_channels)
        self.hyper_channels = int(hyper_channels)
        self.table_range = int(table_range)
        self.encode = _Balle2Encoder(self.channels, self.latent_channels)
        self.decode = _Balle2Decoder(self.channels, self.latent_channels)
        transformer = {
            "dim": int(dim),
            "depth": int(depth),
            "heads": int(heads),
            "dim_head": int(dim_head),
            "mlp_ratio": int(mlp_ratio),
            "dropout": 0.0,
            "position_num": int(position_num),
            "attn_topk": int(attn_topk),
        }
        self.cit_he = _TransHyperScale(
            self.latent_channels,
            self.hyper_channels,
            scale=int(hyper_scale),
            down=True,
            **transformer,
        )
        self.cit_hd = _TransHyperScale(
            self.hyper_channels,
            0,
            scale=int(hyper_scale),
            down=False,
            **transformer,
        )
        self.prob = _Entropy(self.hyper_channels)
        self.cit_ar = _TransDecoder(self.latent_channels, 0, **transformer)
        self.cit_pn = nn.Sequential(
            nn.Conv2d(dim * 2, dim * mlp_ratio, 1, 1, 0),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(dim * mlp_ratio, self.latent_channels * 2, 1, 1, 0),
        )
        self.conditional_nll = _GaussianConditionalNLL(table_range=self.table_range)
        self.register_buffer(
            "_symbol_table",
            torch.arange(_SYMBOL_MIN, _SYMBOL_MAX + 1, dtype=torch.float32),
            persistent=False,
        )

    def update(self, *args: object, **kwargs: object) -> bool:
        """The rANS CDFs are input-conditional and rebuilt during coding."""

        del args, kwargs
        return False

    def _analysis_latents(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Return the released analysis and hyper-analysis latent tensors."""

        y = self.encode(x * 2.0 - 1.0)
        y_hat = _round_symbols(y)
        z = self.cit_he(y)
        z_hat = _round_symbols(z)
        return y, y_hat, z, z_hat

    def _analysis(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Return released analysis latents plus full conditional parameters."""

        y, y_hat, z, z_hat = self._analysis_latents(x)
        features = torch.cat((self.cit_hd(z_hat), self.cit_ar(y_hat)), dim=1)
        return y, y_hat, z, z_hat, self.cit_pn(features)

    def _reconstruct(self, y_hat: Tensor) -> Tensor:
        return (self.decode(y_hat) / 2.0 + 0.5).clamp(0.0, 1.0)

    def forward(self, x: Tensor) -> dict[str, Tensor | dict[str, Tensor]]:
        _, y_hat, _, z_hat, parameters = self._analysis(x)
        y_nll = self.conditional_nll(y_hat, parameters)
        z_likelihood = self.prob(z_hat)
        y_likelihood = torch.exp(-y_nll)
        estimated_bits = y_nll.sum() / math.log(2.0) - torch.log2(z_likelihood).sum()
        return {
            "x_hat": self._reconstruct(y_hat),
            "likelihoods": {"y": y_likelihood, "z": z_likelihood},
            "estimated_bits": estimated_bits,
        }

    @staticmethod
    def _symbols(value: Tensor) -> list[int]:
        return value.to(dtype=torch.int32).reshape(-1).detach().cpu().tolist()

    @staticmethod
    def _symbols_to_tensor(
        symbols: Sequence[int],
        *,
        shape: Sequence[int],
        dtype: torch.dtype,
        device: torch.device,
    ) -> Tensor:
        """Materialize CPU rANS symbols exactly as the decoder does."""

        return torch.tensor(symbols, dtype=dtype, device=device).reshape(tuple(shape))

    @staticmethod
    def _cdf_lists(cdf: Tensor) -> list[list[int]]:
        return cdf.detach().to(dtype=torch.int32, device="cpu").tolist()

    @staticmethod
    def _cdf_array(cdf: Tensor) -> Any:
        """Return a contiguous CPU CDF array for the optional native rANS fast path."""

        return cdf.detach().to(dtype=torch.int32, device="cpu").contiguous().numpy()

    @classmethod
    def _encode_dynamic_cdf(
        cls,
        encoder: BufferedRansEncoder,
        symbols: list[int],
        indexes: list[int],
        cdf: Tensor,
        lengths: list[int],
        offsets: list[int],
    ) -> None:
        """Encode dynamic CDF rows without a Python nested-list expansion.

        Current source builds expose the array entry point.  The compatibility
        fallback keeps standard artifacts runnable with an older locally
        compiled rANS extension until the package is rebuilt.
        """

        array_encoder = getattr(encoder, "encode_with_indexes_array", None)
        if callable(array_encoder):
            array_encoder(symbols, indexes, cls._cdf_array(cdf), lengths, offsets)
        else:
            encoder.encode_with_indexes(
                symbols, indexes, cls._cdf_lists(cdf), lengths, offsets
            )

    @classmethod
    def _decode_dynamic_cdf(
        cls,
        decoder: RansDecoder,
        indexes: list[int],
        cdf: Tensor,
        lengths: list[int],
        offsets: list[int],
    ) -> list[int]:
        """Decode dynamic CDF rows through the matching native rANS fast path."""

        array_decoder = getattr(decoder, "decode_stream_array", None)
        if callable(array_decoder):
            return array_decoder(indexes, cls._cdf_array(cdf), lengths, offsets)
        return decoder.decode_stream(indexes, cls._cdf_lists(cdf), lengths, offsets)

    def _z_cdf(self) -> Tensor:
        values = self._symbol_table.to(
            device=self.prob.mu.device, dtype=self.prob.mu.dtype
        )
        samples = values.reshape(1, 1, 1, -1)
        probabilities = self.prob(samples)[0, :, 0, :]
        return _finite_cdf_from_pmf(probabilities)

    def _conditional_cdf(self, parameters: Tensor) -> Tensor:
        if parameters.shape != (1, self.latent_channels * 2, 1, 1):
            raise ValueError(
                "Entroformer coding expects one raster location of conditional parameters."
            )
        # The released encoder builds its float CDFs from half-precision
        # parameter-network values. Preserve that numerical protocol on CUDA;
        # the rANS quantization below is a separate transport decision.
        dtype = torch.float16 if parameters.is_cuda else parameters.dtype
        values = self._symbol_table.to(device=parameters.device, dtype=dtype)
        symbols = values.reshape(_SYMBOL_COUNT, 1, 1, 1).expand(
            -1, self.latent_channels, -1, -1
        )
        repeated_parameters = parameters.to(dtype=dtype).expand(
            _SYMBOL_COUNT, -1, -1, -1
        )
        nll = self.conditional_nll(symbols, repeated_parameters)
        probabilities = torch.exp(-nll.float()).squeeze(-1).squeeze(-1).transpose(0, 1)
        if not torch.isfinite(probabilities).all():
            raise RuntimeError(
                "Entroformer conditional PMF contains non-finite values."
            )
        return _finite_cdf_from_pmf(probabilities)

    def _validate_input(self, x: Tensor) -> None:
        if x.ndim != 4 or x.shape[0] != 1 or x.shape[1] != 3:
            raise ValueError("Entroformer standard coding expects one N=1 RGB image.")
        height, width = x.shape[-2:]
        if height % self.input_multiple or width % self.input_multiple:
            raise ValueError(
                "Entroformer standard coding requires image dimensions divisible by 64."
            )

    @torch.no_grad()
    def compress(self, x: Tensor) -> dict[str, object]:
        """Encode the z prior then raster-autoregressive y symbols with rANS."""

        self._validate_input(x)
        _, source_y_hat, _, source_z_hat = self._analysis_latents(x)
        z_cdf = self._cdf_lists(self._z_cdf())
        z_lengths = [_SYMBOL_COUNT + 1] * self.hyper_channels
        z_offsets = [_SYMBOL_MIN] * self.hyper_channels
        z_indexes = (
            torch.arange(
                self.hyper_channels, device=source_z_hat.device, dtype=torch.int32
            )
            .reshape(1, self.hyper_channels, 1, 1)
            .expand_as(source_z_hat)
            .reshape(-1)
            .cpu()
            .tolist()
        )
        encoder = BufferedRansEncoder()
        z_symbols = self._symbols(source_z_hat)
        encoder.encode_with_indexes(z_symbols, z_indexes, z_cdf, z_lengths, z_offsets)

        # The target rANS decoder reconstructs z from a CPU integer stream.
        # The released contextual Transformer has tiny CUDA arithmetic changes
        # when fed an otherwise value-identical direct CUDA tensor (the first
        # conditional parameter can move by ~4.6e-4).  Those changes are large
        # enough to alter a finite CDF.  Rebuild z and the progressively known
        # y context exactly as ``decompress`` does, then derive each CDF from
        # that shared numerical schedule.  This is a coding-correctness step,
        # not a cuDNN constraint or a change to the neural transform.
        z_hat = self._symbols_to_tensor(
            z_symbols,
            shape=source_z_hat.shape,
            dtype=source_z_hat.dtype,
            device=source_z_hat.device,
        )
        hyper_features = self.cit_hd(z_hat)
        cache = self.cit_ar.init_coding_cache(
            *source_y_hat.shape[-2:],
            batch=1,
            dtype=source_y_hat.dtype,
            device=source_y_hat.device,
        )
        y_lengths = [_SYMBOL_COUNT + 1] * self.latent_channels
        y_offsets = [_SYMBOL_MIN] * self.latent_channels
        y_indexes = list(range(self.latent_channels))
        for row in range(source_y_hat.shape[-2]):
            for column in range(source_y_hat.shape[-1]):
                context = self.cit_ar.coding_prediction(cache).transpose(1, 2)
                context = context.reshape(1, self.latent_channels, 1, 1)
                hyper = hyper_features[:, :, row : row + 1, column : column + 1]
                parameters = self.cit_pn(torch.cat((hyper, context), dim=1))
                cdf = self._conditional_cdf(parameters)
                symbols = self._symbols(
                    source_y_hat[:, :, row : row + 1, column : column + 1]
                )
                self._encode_dynamic_cdf(
                    encoder, symbols, y_indexes, cdf, y_lengths, y_offsets
                )
                coded_symbol = self._symbols_to_tensor(
                    symbols,
                    shape=(1, self.latent_channels, 1, 1),
                    dtype=source_y_hat.dtype,
                    device=source_y_hat.device,
                )
                self.cit_ar.append_coding_symbol(cache, coded_symbol)
        return {
            "strings": [encoder.flush()],
            "shape": {
                "image": [int(x.shape[-2]), int(x.shape[-1])],
                "y": [int(source_y_hat.shape[-2]), int(source_y_hat.shape[-1])],
                "z": [int(z_hat.shape[-2]), int(z_hat.shape[-1])],
            },
        }

    @staticmethod
    def _payload_shape(
        shape: object,
    ) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int]]:
        if not isinstance(shape, Mapping):
            raise TypeError("Entroformer payload shape must be a mapping.")

        def read_pair(name: str) -> tuple[int, int]:
            values = shape.get(name)
            if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
                raise TypeError(
                    f"Entroformer payload shape[{name!r}] must be a two-item sequence."
                )
            if len(values) != 2:
                raise ValueError(
                    f"Entroformer payload shape[{name!r}] must have length two."
                )
            result = tuple(int(value) for value in values)
            if min(result) <= 0:
                raise ValueError(
                    f"Entroformer payload shape[{name!r}] must be positive."
                )
            return result

        return read_pair("image"), read_pair("y"), read_pair("z")

    @torch.no_grad()
    def decompress(self, strings: object, shape: object) -> dict[str, Tensor]:
        """Decode a standard rANS stream using the same raster context schedule."""

        if not isinstance(strings, Sequence) or isinstance(strings, (str, bytes)):
            raise TypeError("Entroformer payload strings must be a one-item sequence.")
        if len(strings) != 1 or not isinstance(strings[0], bytes):
            raise TypeError("Entroformer payload requires exactly one bytes stream.")
        image_shape, y_shape, z_shape = self._payload_shape(shape)
        if (
            image_shape[0] % self.input_multiple
            or image_shape[1] % self.input_multiple
            or y_shape != (image_shape[0] // 16, image_shape[1] // 16)
            or z_shape != (y_shape[0] // 4, y_shape[1] // 4)
        ):
            raise ValueError(
                "Entroformer payload shapes violate the fixed transform geometry."
            )

        device = self.prob.mu.device
        dtype = self.prob.mu.dtype
        decoder = RansDecoder()
        decoder.set_stream(strings[0])
        z_cdf = self._cdf_lists(self._z_cdf())
        z_lengths = [_SYMBOL_COUNT + 1] * self.hyper_channels
        z_offsets = [_SYMBOL_MIN] * self.hyper_channels
        z_indexes = (
            torch.arange(self.hyper_channels, dtype=torch.int32)
            .reshape(1, self.hyper_channels, 1, 1)
            .expand(1, self.hyper_channels, *z_shape)
            .reshape(-1)
            .tolist()
        )
        z_symbols = decoder.decode_stream(z_indexes, z_cdf, z_lengths, z_offsets)
        z_hat = self._symbols_to_tensor(
            z_symbols,
            shape=(1, self.hyper_channels, *z_shape),
            dtype=dtype,
            device=device,
        )

        hyper_features = self.cit_hd(z_hat)
        y_hat = torch.zeros(
            (1, self.latent_channels, *y_shape), dtype=dtype, device=device
        )
        cache = self.cit_ar.init_coding_cache(
            *y_shape,
            batch=1,
            dtype=dtype,
            device=device,
        )
        y_lengths = [_SYMBOL_COUNT + 1] * self.latent_channels
        y_offsets = [_SYMBOL_MIN] * self.latent_channels
        y_indexes = list(range(self.latent_channels))
        for row in range(y_shape[0]):
            for column in range(y_shape[1]):
                context = self.cit_ar.coding_prediction(cache).transpose(1, 2)
                context = context.reshape(1, self.latent_channels, 1, 1)
                hyper = hyper_features[:, :, row : row + 1, column : column + 1]
                parameters = self.cit_pn(torch.cat((hyper, context), dim=1))
                cdf = self._conditional_cdf(parameters)
                symbols = self._decode_dynamic_cdf(
                    decoder, y_indexes, cdf, y_lengths, y_offsets
                )
                coded_symbol = self._symbols_to_tensor(
                    symbols,
                    shape=(1, self.latent_channels, 1, 1),
                    dtype=dtype,
                    device=device,
                )
                y_hat[:, :, row : row + 1, column : column + 1] = coded_symbol
                self.cit_ar.append_coding_symbol(cache, coded_symbol)
        return {"x_hat": self._reconstruct(y_hat)}
