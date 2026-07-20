# Copyright (c) 2025 Donghui Feng and LALIC contributors
# Copyright (c) 2026 InterDigital Communications, Inc.
# SPDX-License-Identifier: MIT

"""LALIC compatibility model for the official CVPR 2025 MSE checkpoints.

The architecture and BiWKV4 arithmetic are derived from the authors' MIT
release.  The extension name is deliberately private to CompressAI-Extend so
that a one-time author-source verifier can import both implementations without
overwriting either ``torch.ops`` namespace.
"""

from __future__ import annotations

from pathlib import Path
from threading import Lock
from typing import Any, Dict, List, Mapping, Tuple

import torch
import torch.nn as nn

from einops import rearrange
from torch.nn import functional as F
from torch.utils.cpp_extension import load

from compressai.entropy_models import EntropyBottleneck
from compressai.latent_codecs import (
    ChannelGroupsLatentCodec,
    CheckerboardLatentCodec,
    GaussianConditionalLatentCodec,
)
from compressai.latent_codecs.base import LatentCodec
from compressai.layers import (
    CheckerboardMaskedConv2d,
    conv1x1,
    conv3x3,
    sequential_channel_ramp,
)
from compressai.models.sensetime import Elic2022Official
from compressai.ops import quantize_ste
from compressai.registry import register_model

__all__ = ["LALIC"]


_BIWKV_EXTENSION_NAME = "caext_lalic_biwkv4"
_BIWKV_LOAD_LOCK = Lock()
_biwkv_loaded = False


def load_biwkv4() -> None:
    """Compile/load the isolated official BiWKV4 CUDA kernel once per process."""
    global _biwkv_loaded
    if _biwkv_loaded:
        return

    with _BIWKV_LOAD_LOCK:
        if _biwkv_loaded:
            return
        source_dir = Path(__file__).with_name("_lalic_legacy") / "cuda"
        load(
            name=_BIWKV_EXTENSION_NAME,
            sources=[
                str(source_dir / "biwkv4_op.cpp"),
                str(source_dir / "biwkv4_cuda.cu"),
            ],
            verbose=False,
            # Keep the author's math-affecting compilation flags and released
            # sm_86 binary target. RTX 4090 (sm_89) can execute this same-major
            # compatibility binary; the card records that hardware boundary.
            extra_cuda_cflags=[
                "-res-usage",
                "--maxrregcount 60",
                "--use_fast_math",
                "-O3",
                "-Xptxas -O3",
                "-gencode arch=compute_86,code=sm_86",
            ],
        )
        _biwkv_loaded = True


class BiWKV4(torch.autograd.Function):
    """Author Bi-RWKV4 operator with the Extend-private operator namespace."""

    @staticmethod
    def forward(ctx, w, u, k, v):
        half_mode = w.dtype == torch.half
        bf_mode = w.dtype == torch.bfloat16
        ctx.save_for_backward(w, u, k, v)
        y = torch.ops.caext_lalic_biwkv4.forward(
            w.float().contiguous(),
            u.float().contiguous(),
            k.float().contiguous(),
            v.float().contiguous(),
        )
        if half_mode:
            return y.half()
        if bf_mode:
            return y.bfloat16()
        return y

    @staticmethod
    def backward(ctx, gy):
        raise RuntimeError(
            "LALIC's isolated compatibility kernel is inference-only; "
            "training/backward is outside this checkpoint-reproduction card."
        )


def run_biwkv4(w, u, k, v):
    """Run BiWKV on the model's existing CUDA device.

    The release called ``.cuda()`` unconditionally, which silently moved every
    tensor to device zero. Keeping the already-selected CUDA device is the
    minimal compatibility fix required for the standard evaluator's GPU
    selection and does not change q4's device-zero arithmetic.
    """
    if not all(tensor.is_cuda for tensor in (w, u, k, v)):
        raise RuntimeError("LALIC BiWKV4 requires CUDA tensors.")
    # Loading only when an actual CUDA invocation is requested keeps model
    # construction and standard-artifact strict loading free of compiler and
    # CUDA-toolkit side effects.
    load_biwkv4()
    return BiWKV4.apply(w, u, k, v)


class OmniShift(nn.Module):
    """Reparameterized 5x5 depth-wise convolution from the author release."""

    def __init__(self, dim: int):
        super().__init__()
        self.conv1x1 = nn.Conv2d(dim, dim, 1, groups=dim, bias=False)
        self.conv3x3 = nn.Conv2d(dim, dim, 3, padding=1, groups=dim, bias=False)
        self.conv5x5 = nn.Conv2d(dim, dim, 5, padding=2, groups=dim, bias=False)
        self.alpha = nn.Parameter(torch.randn(4), requires_grad=True)
        self.conv5x5_reparam = nn.Conv2d(dim, dim, 5, padding=2, groups=dim, bias=False)
        self.repram_flag = True

    def forward_train(self, x):
        return (
            self.alpha[0] * x
            + self.alpha[1] * self.conv1x1(x)
            + self.alpha[2] * self.conv3x3(x)
            + self.alpha[3] * self.conv5x5(x)
        )

    def reparam_5x5(self) -> None:
        padded_weight_1x1 = F.pad(self.conv1x1.weight, (2, 2, 2, 2))
        padded_weight_3x3 = F.pad(self.conv3x3.weight, (1, 1, 1, 1))
        identity_weight = F.pad(torch.ones_like(self.conv1x1.weight), (2, 2, 2, 2))
        combined_weight = (
            self.alpha[0] * identity_weight
            + self.alpha[1] * padded_weight_1x1
            + self.alpha[2] * padded_weight_3x3
            + self.alpha[3] * self.conv5x5.weight
        )
        self.conv5x5_reparam.weight = nn.Parameter(
            combined_weight.to(self.conv5x5_reparam.weight.device)
        )

    def forward(self, x):
        if self.training:
            self.repram_flag = True
            return self.forward_train(x)
        if self.repram_flag:
            self.reparam_5x5()
            self.repram_flag = False
        return self.conv5x5_reparam(x)


class SpatialMixBiV4(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        self.omni_shift = OmniShift(dim)
        self.key = nn.Linear(dim, dim, bias=False)
        self.value = nn.Linear(dim, dim, bias=False)
        self.receptance = nn.Linear(dim, dim, bias=False)
        self.output = nn.Linear(dim, dim, bias=False)
        self.decay = nn.Parameter(torch.randn(dim))
        self.boost = nn.Parameter(torch.randn(dim))

    def forward(self, x, resolution):
        height, width = resolution
        _, tokens, _ = x.size()
        shifted = rearrange(x, "b (h w) c -> b c h w", h=height, w=width)
        shifted = self.omni_shift(shifted)
        shifted = rearrange(shifted, "b c h w -> b (h w) c")
        key = self.key(shifted)
        value = self.value(shifted)
        gate = torch.sigmoid(self.receptance(shifted))
        return self.output(
            gate * run_biwkv4(self.decay / tokens, self.boost / tokens, key, value)
        )


class ChannelMixV4(nn.Module):
    def __init__(self, dim: int, hidden_rate: int = 4):
        super().__init__()
        hidden_dim = int(hidden_rate * dim)
        self.omni_shift = OmniShift(dim)
        self.key = nn.Linear(dim, hidden_dim, bias=False)
        self.receptance = nn.Linear(dim, dim, bias=False)
        self.value = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x, resolution):
        height, width = resolution
        shifted = rearrange(x, "b (h w) c -> b c h w", h=height, w=width)
        shifted = self.omni_shift(shifted)
        shifted = rearrange(shifted, "b c h w -> b (h w) c")
        value = self.value(torch.square(torch.relu(self.key(shifted))))
        return torch.sigmoid(self.receptance(shifted)) * value


class RwkvBlockBiV4(nn.Module):
    def __init__(self, dim: int, hidden_rate: int = 4, with_ckpt: bool = False):
        super().__init__()
        self.with_ckpt = with_ckpt
        self.ln1 = nn.LayerNorm(dim)
        self.ln2 = nn.LayerNorm(dim)
        self.att = SpatialMixBiV4(dim)
        self.ffn = ChannelMixV4(dim, hidden_rate)
        self.gamma1 = nn.Parameter(torch.ones(dim), requires_grad=True)
        self.gamma2 = nn.Parameter(torch.ones(dim), requires_grad=True)

    def _forward(self, x):
        _, _, height, width = x.shape
        resolution = (height, width)
        sequence = rearrange(x, "b c h w -> b (h w) c")
        sequence = sequence + self.gamma1 * self.att(self.ln1(sequence), resolution)
        sequence = sequence + self.gamma2 * self.ffn(self.ln2(sequence), resolution)
        return rearrange(sequence, "b (h w) c -> b c h w", h=height, w=width)

    def forward(self, x):
        if self.with_ckpt and x.requires_grad:
            return torch.utils.checkpoint.checkpoint(
                self._forward, x, use_reentrant=False
            )
        return self._forward(x)


def conv(in_channels: int, out_channels: int, kernel_size: int = 5, stride: int = 2):
    return nn.Conv2d(
        in_channels,
        out_channels,
        kernel_size=kernel_size,
        stride=stride,
        padding=kernel_size // 2,
    )


def deconv(in_channels: int, out_channels: int, kernel_size: int = 5, stride: int = 2):
    return nn.ConvTranspose2d(
        in_channels,
        out_channels,
        kernel_size=kernel_size,
        stride=stride,
        output_padding=stride - 1,
        padding=kernel_size // 2,
    )


def form_modules(*modules):
    flattened = []
    for module in modules:
        flattened.extend(module if isinstance(module, list) else [module])
    return nn.Sequential(*flattened)


class EntropyParametersBlock(nn.Module):
    def __init__(self, dim: int, out_dim: int, expansion_factor: int = 2, **kwargs):
        super().__init__()
        hidden_dim = int(expansion_factor * out_dim)
        self.mix = nn.Conv2d(dim, out_dim, 1)
        self.norm = nn.LayerNorm(out_dim)
        self.key = nn.Linear(out_dim, hidden_dim, bias=False)
        self.value = nn.Linear(hidden_dim, out_dim, bias=False)
        self.receptance = nn.Linear(out_dim, out_dim, bias=False)

    def forward(self, x):
        height, width = x.shape[-2:]
        identity = self.mix(x)
        sequence = rearrange(identity, "b c h w -> b (h w) c")
        sequence = self.norm(sequence)
        value = self.value(torch.square(torch.relu(self.key(sequence))))
        sequence = torch.sigmoid(self.receptance(sequence)) * value
        return rearrange(sequence, "b (h w) c -> b c h w", h=height, w=width) + identity


class _LALICHyperLatentCodec(LatentCodec):
    """Legacy hyper branch with the released state-dict hierarchy.

    This is the small pre-2025 ``HyperLatentCodec`` behavior needed by the
    released checkpoint.  Keeping it local avoids depending on CompressAI's
    deprecated public compatibility class while retaining the exact
    ``hyper.entropy_bottleneck``, ``hyper.h_a``, and ``hyper.h_s`` keys.
    """

    def __init__(
        self,
        entropy_bottleneck: EntropyBottleneck,
        h_a: nn.Module,
        h_s: nn.Module,
        quantizer: str = "noise",
    ):
        super().__init__()
        self.entropy_bottleneck = entropy_bottleneck
        self.h_a = h_a
        self.h_s = h_s
        self.quantizer = quantizer

    def forward(self, y: torch.Tensor) -> Dict[str, Any]:
        z = self.h_a(y)
        z_hat, z_likelihoods = self.entropy_bottleneck(z)
        if self.quantizer == "ste":
            z_medians = self.entropy_bottleneck._get_medians()
            z_hat = quantize_ste(z - z_medians) + z_medians
        return {
            "likelihoods": {"z": z_likelihoods},
            "params": self.h_s(z_hat),
        }

    def compress(self, y: torch.Tensor) -> Dict[str, Any]:
        z = self.h_a(y)
        shape = z.shape[1:]
        z_strings = self.entropy_bottleneck.compress(z)
        z_hat = self.entropy_bottleneck.decompress(z_strings, shape[1:])
        return {
            "strings": [z_strings],
            "shape": shape,
            "params": self.h_s(z_hat),
        }

    def decompress(
        self, strings: List[List[bytes]], shape: Tuple[int, ...], **kwargs
    ) -> Dict[str, Any]:
        (z_strings,) = strings
        z_hat = self.entropy_bottleneck.decompress(z_strings, shape[1:])
        return {"params": self.h_s(z_hat)}


class _LALICHyperpriorLatentCodec(LatentCodec):
    """Preserve the author release's ``latent_codec.hyper`` state layout.

    LALIC was released against the pre-2025 ``HyperpriorLatentCodec`` API.
    Newer CompressAI maps the input name ``hyper`` to ``z`` and exposes its
    children directly, which changes every checkpoint key below this module.
    This small compatibility wrapper retains the old outer-codec protocol and
    state-dict hierarchy while reusing the current constituent latent codecs.
    """

    def __init__(self, latent_codec: Mapping[str, LatentCodec]):
        super().__init__()
        required = {"y", "hyper"}
        missing = required.difference(latent_codec)
        if missing:
            raise KeyError(f"Missing LALIC latent codec entries: {sorted(missing)}")
        # The released CompressAI version used ``save_direct=True`` here:
        # ``y`` and ``hyper`` are registered directly on this wrapper, while
        # the mapping is only a lookup convenience.  Using ``ModuleDict``
        # would introduce an extra ``latent_codec.`` segment in every key.
        self.y = latent_codec["y"]
        self.hyper = latent_codec["hyper"]
        self.latent_codec = dict(latent_codec)

    def __getitem__(self, key: str) -> LatentCodec:
        return self.latent_codec[key]

    def forward(self, y: torch.Tensor) -> Dict[str, Any]:
        hyper_out = self.latent_codec["hyper"](y)
        y_out = self.latent_codec["y"](y, hyper_out["params"])
        return {
            "likelihoods": {
                "y": y_out["likelihoods"]["y"],
                "z": hyper_out["likelihoods"]["z"],
            },
            "y_hat": y_out["y_hat"],
        }

    def compress(self, y: torch.Tensor) -> Dict[str, Any]:
        hyper_out = self.latent_codec["hyper"].compress(y)
        y_out = self.latent_codec["y"].compress(y, hyper_out["params"])
        [z_strings] = hyper_out["strings"]
        return {
            "strings": [*y_out["strings"], z_strings],
            "shape": {"y": y_out["shape"], "hyper": hyper_out["shape"]},
            "y_hat": y_out["y_hat"],
        }

    def decompress(
        self,
        strings: List[List[bytes]],
        shape: Dict[str, Tuple[int, ...]],
        **kwargs,
    ) -> Dict[str, Any]:
        *y_strings, z_strings = strings
        assert all(len(y_string) == len(z_strings) for y_string in y_strings)
        hyper_out = self.latent_codec["hyper"].decompress([z_strings], shape["hyper"])
        y_out = self.latent_codec["y"].decompress(
            y_strings, shape["y"], hyper_out["params"]
        )
        return {"y_hat": y_out["y_hat"]}


@register_model("lalic")
class LALIC(Elic2022Official):
    """Official LALIC BiWKV4 architecture for CUDA checkpoint inference.

    The isolated BiWKV4 extension implements only the released forward path;
    this compatibility class intentionally does not support training.
    """

    def __init__(
        self,
        N: int = 128,
        M: int = 320,
        dims=(96, 144, 256, 320, 256, 192),
        depths=(2, 4, 6, 6),
        groups=None,
        use_ckpt: bool = False,
        **kwargs,
    ):
        dims = tuple(int(value) for value in dims)
        depths = tuple(int(value) for value in depths)
        if len(dims) != 6:
            raise ValueError("dims must contain six analysis/hyper channel widths.")
        if len(depths) != 4:
            raise ValueError("depths must contain four Bi-RWKV block counts.")
        if any(value <= 0 for value in dims):
            raise ValueError("dims must contain only positive channel widths.")
        if any(value < 0 for value in depths):
            raise ValueError("depths must contain only non-negative block counts.")
        if M != dims[3]:
            raise ValueError("M must equal dims[3] for LALIC's latent channels.")
        if groups is not None:
            if not groups or any(int(value) <= 0 for value in groups):
                raise ValueError("groups must contain one or more positive widths.")
            if sum(groups) != M:
                raise ValueError("groups must sum to M for LALIC's latent channels.")

        super().__init__(N=N, M=M, groups=groups, **kwargs)
        n1, n2, n3, n4, n5, n6 = dims
        l1, l2, l3, l4 = depths
        latent_channels = n4

        self.g_a = form_modules(
            conv(3, n1, kernel_size=5),
            [RwkvBlockBiV4(n1, with_ckpt=use_ckpt) for _ in range(l1)],
            conv(n1, n2, kernel_size=3),
            [RwkvBlockBiV4(n2, with_ckpt=use_ckpt) for _ in range(l2)],
            conv(n2, n3, kernel_size=3),
            [RwkvBlockBiV4(n3, with_ckpt=use_ckpt) for _ in range(l3)],
            conv(n3, n4, kernel_size=3),
        )
        self.g_s = form_modules(
            deconv(n4, n3, kernel_size=3),
            [RwkvBlockBiV4(n3, with_ckpt=use_ckpt) for _ in range(l3)],
            deconv(n3, n2, kernel_size=3),
            [RwkvBlockBiV4(n2, with_ckpt=use_ckpt) for _ in range(l2)],
            deconv(n2, n1, kernel_size=3),
            [RwkvBlockBiV4(n1, with_ckpt=use_ckpt) for _ in range(l1)],
            deconv(n1, 3, kernel_size=5),
        )
        self.h_a = form_modules(
            conv(n4, n5, kernel_size=5),
            [RwkvBlockBiV4(n5, with_ckpt=use_ckpt) for _ in range(l4)],
            conv(n5, n6, kernel_size=5),
        )
        self.h_s = form_modules(
            deconv(n6, n5, kernel_size=5),
            [RwkvBlockBiV4(n5, with_ckpt=use_ckpt) for _ in range(l4)],
            deconv(n5, n4, kernel_size=5),
        )

        channel_context = {
            f"y{index}": nn.Sequential(
                conv3x3(sum(self.groups[:index]), latent_channels),
                RwkvBlockBiV4(latent_channels, hidden_rate=8, with_ckpt=use_ckpt),
                RwkvBlockBiV4(latent_channels, hidden_rate=8, with_ckpt=use_ckpt),
                conv1x1(latent_channels, self.groups[index] * 2),
            )
            for index in range(1, len(self.groups))
        }
        spatial_context = [
            CheckerboardMaskedConv2d(
                self.groups[index],
                self.groups[index] * 2,
                kernel_size=5,
                stride=1,
                padding=2,
            )
            for index in range(len(self.groups))
        ]
        param_aggregation = [
            sequential_channel_ramp(
                self.groups[index] * 2
                + (index > 0) * self.groups[index] * 2
                + latent_channels,
                self.groups[index] * 2,
                min_ch=N * 2,
                num_layers=3,
                make_layer=EntropyParametersBlock,
                make_act=nn.Identity,
                kernel_size=1,
                stride=1,
                padding=0,
            )
            for index in range(len(self.groups))
        ]
        scctx_latent_codec = {
            f"y{index}": CheckerboardLatentCodec(
                latent_codec={"y": GaussianConditionalLatentCodec(quantizer="ste")},
                context_prediction=spatial_context[index],
                entropy_parameters=param_aggregation[index],
            )
            for index in range(len(self.groups))
        }
        self.latent_codec = _LALICHyperpriorLatentCodec(
            latent_codec={
                "y": ChannelGroupsLatentCodec(
                    groups=self.groups,
                    channel_context=channel_context,
                    latent_codec=scctx_latent_codec,
                ),
                "hyper": _LALICHyperLatentCodec(
                    entropy_bottleneck=EntropyBottleneck(n6),
                    h_a=self.h_a,
                    h_s=self.h_s,
                    quantizer="ste",
                ),
            },
        )
        self.eval()

    def train(self, mode: bool = True):
        if mode:
            raise RuntimeError(
                "LALIC is an inference-only checkpoint compatibility model; "
                "its isolated BiWKV4 extension has no backward implementation."
            )
        return super().train(False)

    @classmethod
    def from_state_dict(cls, state_dict, strict: bool = True):
        net = cls()
        net.load_state_dict(state_dict, strict=strict)
        return net
