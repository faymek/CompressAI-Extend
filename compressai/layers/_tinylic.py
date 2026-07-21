"""TinyLIC-private layers and the lazy author-compatible NATTEN backend.

This module is deliberately not re-exported by :mod:`compressai.layers`.
TinyLIC is the sole consumer, and its NATTEN CUDA operators must remain an
opt-in dependency rather than becoming part of the base CompressAI import
surface.  Parameter and module names match the authors' released checkpoints.
"""

from __future__ import annotations

from threading import Lock

import torch
import torch.nn as nn
import torch.nn.functional as functional

from torch.autograd import Function
from torch.utils.cpp_extension import load

from compressai.ops._tinylic_natten import source_paths as _natten_source_paths

__all__ = [
    "BasicViTLayer",
    "DropPath",
    "Mlp",
    "MultistageMaskedConv2d",
    "NSABlock",
    "NeighborhoodAttention",
    "ResViTBlock",
]


_NATTEN_AV_EXTENSION_NAME = "caext_tinylic_nattenav_cuda"
_NATTEN_QKRPB_EXTENSION_NAME = "caext_tinylic_nattenqkrpb_cuda"
_NATTEN_LOAD_LOCK = Lock()
_natten_extensions: tuple[object, object] | None = None


def _load_natten_extensions() -> tuple[object, object]:
    """Build/load the patched author NATTEN CUDA modules once per process."""
    global _natten_extensions
    if _natten_extensions is not None:
        return _natten_extensions

    with _NATTEN_LOAD_LOCK:
        if _natten_extensions is None:
            av_cpp, av_cuda, qkrpb_cpp, qkrpb_cuda = _natten_source_paths()
            av_module = load(
                name=_NATTEN_AV_EXTENSION_NAME,
                sources=[str(av_cpp), str(av_cuda)],
                verbose=False,
            )
            qkrpb_module = load(
                name=_NATTEN_QKRPB_EXTENSION_NAME,
                sources=[str(qkrpb_cpp), str(qkrpb_cuda)],
                verbose=False,
            )
            _natten_extensions = (av_module, qkrpb_module)
    return _natten_extensions


class _NATTENAVFunction(Function):
    """Autograd wrapper around the author AV kernel.

    Inference is the reproduction target, but retaining the published backward
    bridge makes ordinary PyTorch forward probes behave naturally as well.
    """

    @staticmethod
    def forward(ctx, attention: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
        av_module, _ = _load_natten_extensions()
        attention = attention.contiguous()
        value = value.contiguous()
        ctx.save_for_backward(attention, value)
        return av_module.forward(attention, value)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        av_module, _ = _load_natten_extensions()
        attention, value = ctx.saved_tensors
        return tuple(av_module.backward(grad_output.contiguous(), attention, value))


class _NATTENQKRPBFunction(Function):
    """Autograd wrapper around the author QK + relative-bias kernel."""

    @staticmethod
    def forward(
        ctx, query: torch.Tensor, key: torch.Tensor, relative_bias: torch.Tensor
    ) -> torch.Tensor:
        _, qkrpb_module = _load_natten_extensions()
        query = query.contiguous()
        key = key.contiguous()
        ctx.save_for_backward(query, key)
        return qkrpb_module.forward(query, key, relative_bias)

    @staticmethod
    def backward(
        ctx, grad_output: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        _, qkrpb_module = _load_natten_extensions()
        query, key = ctx.saved_tensors
        return tuple(qkrpb_module.backward(grad_output.contiguous(), query, key))


class DropPath(nn.Module):
    """Stochastic depth with timm-compatible state-free inference behavior."""

    def __init__(self, drop_prob: float = 0.0) -> None:
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return value
        keep_prob = 1.0 - self.drop_prob
        shape = (value.shape[0],) + (1,) * (value.ndim - 1)
        random_tensor = keep_prob + torch.rand(
            shape, dtype=value.dtype, device=value.device
        )
        return value.div(keep_prob) * random_tensor.floor_()


class MultistageMaskedConv2d(nn.Conv2d):
    """Source multistage checkerboard mask without mutating stored weights."""

    def __init__(self, *args, mask_type: str = "A", **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.register_buffer("mask", torch.zeros_like(self.weight))
        if mask_type == "A":
            self.mask[:, :, 0::2, 0::2] = 1
        elif mask_type == "B":
            self.mask[:, :, 0::2, 1::2] = 1
            self.mask[:, :, 1::2, 0::2] = 1
        elif mask_type == "C":
            self.mask[:, :, 0::2, 1::2] = 1
            self.mask[:, :, 1::2, :] = 1
        else:
            raise ValueError(f"Invalid mask_type {mask_type!r}.")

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


class Mlp(nn.Module):
    """The source TinyLIC feed-forward block and its checkpoint layout."""

    def __init__(
        self,
        in_features: int,
        hidden_features: int | None = None,
        out_features: int | None = None,
        act_layer: type[nn.Module] = nn.GELU,
        drop: float = 0.0,
    ) -> None:
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        value = self.fc1(value)
        value = self.act(value)
        value = self.drop(value)
        value = self.fc2(value)
        return self.drop(value)


class NeighborhoodAttention(nn.Module):
    """Author NATTEN 0.12 neighborhood attention for CUDA inference."""

    def __init__(
        self,
        dim: int,
        kernel_size: int,
        num_heads: int,
        qkv_bias: bool = True,
        qk_scale: float | None = None,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ) -> None:
        super().__init__()
        if dim % num_heads:
            raise ValueError("NeighborhoodAttention dim must divide num_heads.")
        if kernel_size not in {3, 5, 7, 9, 11, 13}:
            raise ValueError(f"Unsupported NATTEN kernel size {kernel_size}.")
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = qk_scale or self.head_dim**-0.5
        self.kernel_size = kernel_size
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.rpb = nn.Parameter(
            torch.zeros(num_heads, 2 * kernel_size - 1, 2 * kernel_size - 1)
        )
        nn.init.trunc_normal_(self.rpb, std=0.02, mean=0.0, a=-2.0, b=2.0)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        if not value.is_cuda:
            raise RuntimeError("TinyLIC neighborhood attention requires CUDA tensors.")

        batch, original_height, original_width, channels = value.shape
        pad_height = max(0, self.kernel_size - original_height)
        pad_width = max(0, self.kernel_size - original_width)
        if pad_height or pad_width:
            value = functional.pad(value, (0, 0, 0, pad_width, 0, pad_height))

        _, height, width, _ = value.shape
        qkv = self.qkv(value).reshape(
            batch, height, width, 3, self.num_heads, self.head_dim
        )
        qkv = qkv.permute(3, 0, 4, 1, 2, 5)
        query, key, attended_value = qkv[0], qkv[1], qkv[2]
        attention = _NATTENQKRPBFunction.apply(query * self.scale, key, self.rpb)
        attention = self.attn_drop(attention.softmax(dim=-1))
        output = _NATTENAVFunction.apply(attention, attended_value)
        output = output.permute(0, 2, 3, 1, 4).reshape(batch, height, width, channels)
        output = output[:, :original_height, :original_width]
        return self.proj_drop(self.proj(output))


class NSABlock(nn.Module):
    """One source neighborhood self-attention block."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        kernel_size: int = 7,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        qk_scale: float | None = None,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        drop_path: float = 0.0,
        act_layer: type[nn.Module] = nn.GELU,
        norm_layer: type[nn.Module] = nn.LayerNorm,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.mlp_ratio = mlp_ratio
        self.norm1 = norm_layer(dim)
        self.attn = NeighborhoodAttention(
            dim,
            kernel_size=kernel_size,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            attn_drop=attn_drop,
            proj_drop=drop,
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = norm_layer(dim)
        self.mlp = Mlp(
            in_features=dim,
            hidden_features=int(dim * mlp_ratio),
            act_layer=act_layer,
            drop=drop,
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        value = value + self.drop_path(self.attn(self.norm1(value)))
        return value + self.drop_path(self.mlp(self.norm2(value)))


class BasicViTLayer(nn.Module):
    """Source list of neighborhood attention blocks."""

    def __init__(
        self,
        dim: int,
        depth: int,
        num_heads: int,
        kernel_size: int,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        qk_scale: float | None = None,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        drop_path: float | list[float] = 0.0,
        norm_layer: type[nn.Module] = nn.LayerNorm,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.depth = depth
        self.blocks = nn.ModuleList(
            NSABlock(
                dim=dim,
                num_heads=num_heads,
                kernel_size=kernel_size,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                qk_scale=qk_scale,
                drop=drop,
                attn_drop=attn_drop,
                drop_path=(
                    drop_path[index] if isinstance(drop_path, list) else drop_path
                ),
                norm_layer=norm_layer,
            )
            for index in range(depth)
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            value = block(value)
        return value


class ResViTBlock(nn.Module):
    """Source residual wrapper around ``BasicViTLayer``."""

    def __init__(
        self,
        dim: int,
        depth: int,
        num_heads: int,
        kernel_size: int = 7,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        qk_scale: float | None = None,
        drop_rate: float = 0.0,
        attn_drop_rate: float = 0.0,
        drop_path_rate: float | list[float] = 0.2,
        norm_layer: type[nn.Module] = nn.LayerNorm,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.residual_group = BasicViTLayer(
            dim=dim,
            depth=depth,
            num_heads=num_heads,
            kernel_size=kernel_size,
            mlp_ratio=mlp_ratio,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            drop=drop_rate,
            attn_drop=attn_drop_rate,
            drop_path=drop_path_rate,
            norm_layer=norm_layer,
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return (
            self.residual_group(value.permute(0, 2, 3, 1)).permute(0, 3, 1, 2) + value
        )
