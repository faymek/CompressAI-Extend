# Copyright (c) 2026 InterDigital Communications, Inc.
# SPDX-License-Identifier: BSD-3-Clause-Clear

"""QARV compatibility model with the author ``qarv_base`` state layout.

This is a focused implementation of the QARV inference graph described in
`QARV: Quantization-Aware ResNet VAE for Lossy Image Compression`
(Duan et al., 2023).  The public author release uses ``timm.layers.Mlp`` only
for the two-linear-layer ConvNeXt MLP.  ``_QARVMlp`` keeps that parameter
layout locally, so importing this model does not require timm.

The author bitstream is a small file container, rather than a plain
``strings``/``shape`` CompressAI payload.  ``compress_file_container`` and
``decompress_file_container`` retain its exact nested-header convention;
the standard evaluator calls those methods only when the model card opts into
the ``file-container`` actual-coding protocol.
"""

from __future__ import annotations

import math
import struct

from collections import OrderedDict
from collections.abc import Mapping, Sequence
from typing import Any

import scipy.stats
import torch
import torch.distributions as distributions
import torch.nn as nn
import torch.nn.functional as F

from torch import Tensor

from compressai.entropy_models import EntropyModel, GaussianConditional
from compressai.models.utils import update_registered_buffers
from compressai.ops import LowerBound
from compressai.registry import register_model


__all__ = ["QARV"]


class _QARVMlp(nn.Module):
    """The parameter-compatible subset of ``timm.layers.mlp.Mlp``."""

    def __init__(self, in_features: int, hidden_features: int, out_features: int):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.drop1 = nn.Identity()
        self.norm = nn.Identity()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop2 = nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop1(x)
        x = self.norm(x)
        x = self.fc2(x)
        return self.drop2(x)


def _conv(
    in_channels: int,
    out_channels: int,
    kernel_size: int,
    stride: int = 1,
    padding: int = 0,
) -> nn.Conv2d:
    layer = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
    layer.bias.data.zero_()
    return layer


def _conv_k1s1(in_channels: int, out_channels: int) -> nn.Conv2d:
    return _conv(in_channels, out_channels, 1)


def _conv_k3s1(in_channels: int, out_channels: int) -> nn.Conv2d:
    return _conv(in_channels, out_channels, 3, padding=1)


def _patch_downsample(in_channels: int, out_channels: int, rate: int = 2) -> nn.Conv2d:
    return _conv(in_channels, out_channels, rate, stride=rate)


def _patch_upsample(
    in_channels: int, out_channels: int, rate: int = 2
) -> nn.Sequential:
    return nn.Sequential(
        _conv(in_channels, out_channels * rate**2, 1), nn.PixelShuffle(rate)
    )


class _SetKey(nn.Module):
    """Mark an encoder feature-map position without adding state."""

    def __init__(self, key: str):
        super().__init__()
        self.key = key

    def forward(self, x: Tensor) -> Tensor:
        return x


class _CompressionStopFlag(nn.Module):
    """Stop decoder synthesis after all posterior latents were encoded."""

    def forward(self, x: Tensor) -> Tensor:
        return x


class _FeatureExtractorWithEmbedding(nn.Module):
    def __init__(self, blocks: Sequence[nn.Module]):
        super().__init__()
        self.enc_blocks = nn.ModuleList(blocks)

    def forward(
        self, x: Tensor, embedding: Tensor
    ) -> tuple[Tensor, OrderedDict[str, Tensor]]:
        features: OrderedDict[str, Tensor] = OrderedDict()
        for block in self.enc_blocks:
            if isinstance(block, _SetKey):
                features[block.key] = x
            elif getattr(block, "requires_embedding", False):
                x = block(x, embedding)
            else:
                x = block(x)
        return x, features


def _sinusoidal_embedding(
    values: Tensor, dim: int = 256, max_period: int = 64
) -> Tensor:
    if values.ndim != 1 or dim % 2:
        raise ValueError(
            "QARV lambda embedding expects a one-dimensional even feature size."
        )
    # Preserve the author order exactly: generate float32 frequencies on CPU,
    # then transfer them.  Generating this short linspace directly on CUDA
    # changes conditional embeddings by a few ULPs, which a deep AdaLN stack
    # materially amplifies for the released variable-rate checkpoint.
    exponents = torch.linspace(0, 1, steps=dim // 2)
    frequencies = torch.pow(max_period, -1.0 * exponents).to(device=values.device)
    arguments = values[:, None] * frequencies[None, :]
    return torch.cat((torch.cos(arguments), torch.sin(arguments)), dim=-1)


class _ConvNeXtBlockAdaLN(nn.Module):
    default_embedding_dim = 256

    def __init__(
        self,
        dim: int,
        embedding_dim: int | None = None,
        out_dim: int | None = None,
        *,
        kernel_size: int = 7,
        mlp_ratio: float = 2,
        residual: bool = True,
        ls_init_value: float = 1e-6,
    ):
        super().__init__()
        out_dim = dim if out_dim is None else out_dim
        embedding_dim = (
            self.default_embedding_dim if embedding_dim is None else embedding_dim
        )
        self.conv_dw = nn.Conv2d(
            dim,
            dim,
            kernel_size=kernel_size,
            padding=(kernel_size - 1) // 2,
            groups=dim,
        )
        self.norm = nn.LayerNorm(dim, eps=1e-6, elementwise_affine=False)
        # The attribute is used by the author's FLOPs tooling and does not
        # affect the actual operator.
        self.norm.affine = False
        self.embedding_layer = nn.Sequential(
            nn.GELU(),
            nn.Linear(embedding_dim, 2 * dim),
            nn.Unflatten(1, (1, 1, 2 * dim)),
        )
        self.mlp = _QARVMlp(dim, int(mlp_ratio * dim), out_dim)
        self.gamma = (
            nn.Parameter(torch.full((1, out_dim, 1, 1), ls_init_value))
            if ls_init_value >= 0
            else None
        )
        self.residual = residual
        self.requires_embedding = True

    def forward(self, x: Tensor, embedding: Tensor) -> Tensor:
        shortcut = x
        x = self.conv_dw(x)
        x = x.permute(0, 2, 3, 1).contiguous()
        x = self.norm(x)
        shift, scale = self.embedding_layer(embedding).chunk(2, dim=-1)
        x = x * (1 + scale) + shift
        x = self.mlp(x)
        x = x.permute(0, 3, 1, 2).contiguous()
        if self.gamma is not None:
            x = x * self.gamma
        return x + shortcut if self.residual else x


class _QARVDiscretizedGaussian(GaussianConditional):
    """The author GaussianConditional initialization and CDF convention."""

    def __init__(self):
        # The author implementation deliberately invokes EntropyModel instead
        # of GaussianConditional.__init__.  This preserves its non-persistent
        # scale table and therefore the released raw-state layout.
        EntropyModel.__init__(self)
        scale_table = torch.exp(
            torch.linspace(math.log(0.11), math.log(20.0), steps=64)
        )
        self.register_buffer("scale_table", scale_table, persistent=False)
        self.tail_mass = float(1e-9)
        self.lower_bound_scale = LowerBound(scale_table[0])
        self.standard_gaussian = distributions.Normal(loc=0, scale=1)

    @staticmethod
    def _standardized_quantile(quantile: float) -> float:
        return float(scipy.stats.norm.ppf(quantile))

    def _standardized_cumulative(self, inputs: Tensor) -> Tensor:
        return self.standard_gaussian.cdf(inputs)


def _gaussian_log_prob_mass(
    mean: Tensor,
    scale: Tensor,
    x: Tensor,
    *,
    bin_size: float = 1.0,
    probability_clamp: float = 1e-6,
) -> Tensor:
    mean, scale, x = (value.float() for value in (mean, scale, x))
    distribution = distributions.Normal(mean, scale)
    probability = distribution.cdf(x + 0.5 * bin_size) - distribution.cdf(
        x - 0.5 * bin_size
    )
    return torch.where(
        probability > probability_clamp,
        torch.log(probability.clamp(min=1e-8)),
        distribution.log_prob(x) + math.log(bin_size),
    )


class _QARVLatentBlock(nn.Module):
    """One conditional latent variable block in the released QARV base graph."""

    def __init__(
        self,
        width: int,
        zdim: int,
        *,
        enc_key: str,
        enc_width: int,
        embedding_dim: int = 256,
        kernel_size: int = 7,
        mlp_ratio: float = 2,
    ):
        super().__init__()
        self.in_channels = width
        self.out_channels = width
        self.enc_key = enc_key
        block = _ConvNeXtBlockAdaLN
        self.resnet_front = block(
            width, embedding_dim, kernel_size=kernel_size, mlp_ratio=mlp_ratio
        )
        self.resnet_end = block(
            width, embedding_dim, kernel_size=kernel_size, mlp_ratio=mlp_ratio
        )
        self.posterior0 = block(enc_width, embedding_dim, kernel_size=kernel_size)
        self.posterior1 = block(width, embedding_dim, kernel_size=kernel_size)
        self.posterior2 = block(width, embedding_dim, kernel_size=kernel_size)
        self.post_merge = _conv_k1s1(width + enc_width, width)
        self.posterior = _conv_k3s1(width, zdim)
        self.z_proj = _conv_k1s1(zdim, width)
        self.prior = _conv_k1s1(width, zdim * 2)
        self.discrete_gaussian = _QARVDiscretizedGaussian()
        self.is_latent_block = True

    def transform_prior(
        self, feature: Tensor, embedding: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        feature = self.resnet_front(feature, embedding)
        mean, log_scale = self.prior(feature).chunk(2, dim=1)
        log_scale = F.softplus(log_scale + 2.3) - 2.3
        return feature, mean, torch.exp(log_scale)

    def transform_posterior(
        self, feature: Tensor, encoder_feature: Tensor, embedding: Tensor
    ) -> Tensor:
        if feature.shape[-2:] != encoder_feature.shape[-2:]:
            raise RuntimeError("QARV encoder and decoder feature maps must align.")
        encoder_feature = self.posterior0(encoder_feature, embedding)
        feature = self.posterior1(feature, embedding)
        feature = self.post_merge(torch.cat((feature, encoder_feature), dim=1))
        feature = self.posterior2(feature, embedding)
        return self.posterior(feature)

    def forward(
        self,
        feature: Tensor,
        embedding: Tensor,
        *,
        encoder_feature: Tensor | None = None,
        mode: str = "trainval",
        strings: list[bytes] | None = None,
    ) -> tuple[Tensor, dict[str, Tensor | list[bytes]]]:
        feature, mean, scale = self.transform_prior(feature, embedding)
        extra: dict[str, Tensor | list[bytes]] = {}
        if mode == "trainval":
            if encoder_feature is None:
                raise ValueError(
                    "QARV train/eval requires the matching encoder feature."
                )
            posterior_mean = self.transform_posterior(
                feature, encoder_feature, embedding
            )
            if self.training:
                z = posterior_mean + torch.empty_like(posterior_mean).uniform_(
                    -0.5, 0.5
                )
                log_probability = _gaussian_log_prob_mass(mean, scale, z)
                extra["kl"] = -log_probability
            else:
                z, likelihood = self.discrete_gaussian(posterior_mean, scale, mean)
                extra["kl"] = -torch.log(likelihood)
        elif mode == "compress":
            if encoder_feature is None:
                raise ValueError(
                    "QARV compression requires the matching encoder feature."
                )
            posterior_mean = self.transform_posterior(
                feature, encoder_feature, embedding
            )
            indexes = self.discrete_gaussian.build_indexes(scale)
            encoded = self.discrete_gaussian.compress(posterior_mean, indexes, mean)
            z = self.discrete_gaussian.quantize(posterior_mean, "dequantize", mean)
            extra["strings"] = encoded
        elif mode == "decompress":
            if strings is None:
                raise ValueError("QARV decompression requires one entropy string.")
            indexes = self.discrete_gaussian.build_indexes(scale)
            z = self.discrete_gaussian.decompress(strings, indexes, means=mean)
        else:
            raise ValueError(f"Unsupported QARV latent mode: {mode!r}.")

        feature = feature + self.z_proj(z)
        return self.resnet_end(feature, embedding), extra


def _pack_byte_strings(strings: Sequence[bytes]) -> bytes:
    lengths = [len(value) for value in strings]
    return (
        struct.pack(f"{len(lengths)}I", *lengths) + b"".join(strings)
        if lengths
        else b""
    )


def _pack_latent_strings(strings: Sequence[bytes]) -> bytes:
    return struct.pack("B", len(strings)) + _pack_byte_strings(strings)


def _unpack_latent_strings(payload: bytes) -> list[bytes]:
    if len(payload) < 1:
        raise ValueError("QARV entropy payload is missing its latent-count header.")
    count = struct.unpack("B", payload[:1])[0]
    payload = payload[1:]
    length_size = 4 * count
    if len(payload) < length_size:
        raise ValueError("QARV entropy payload is missing latent lengths.")
    lengths = struct.unpack(f"{count}I", payload[:length_size])
    body = payload[length_size:]
    if sum(lengths) != len(body):
        raise ValueError("QARV entropy payload length header is inconsistent.")
    result: list[bytes] = []
    offset = 0
    for length in lengths:
        result.append(body[offset : offset + length])
        offset += length
    return result


@register_model("qarv")
class QARV(nn.Module):
    """The released variable-rate ``qarv_base`` inference architecture."""

    log2_e = math.log2(math.e)
    max_lambda = 8192.0

    def __init__(self, lmb_range: tuple[float, float] = (16.0, 2048.0)):
        super().__init__()
        self.encoder = _FeatureExtractorWithEmbedding(self._make_encoder())
        self.dec_blocks = nn.ModuleList(self._make_decoder())
        self.bias = nn.Parameter(torch.zeros(1, self.dec_blocks[0].in_channels, 1, 1))
        self.num_latents = sum(
            bool(getattr(block, "is_latent_block", False)) for block in self.dec_blocks
        )
        self.lmb_range = (float(lmb_range[0]), float(lmb_range[1]))
        self.default_lmb = self.lmb_range[1]
        self.lmb_embed_dim = (256, 256)
        self.lmb_embedding = nn.Sequential(
            nn.Linear(256, 256), nn.GELU(), nn.Linear(256, 256)
        )
        self._sin_period = 64
        self.im_shift = -0.4546259594901961
        self.im_scale = 3.67572653978347
        self.max_stride = 64
        self._lmb = self.default_lmb
        self.register_buffer("_dummy", torch.zeros(1), persistent=False)

    @staticmethod
    def _make_encoder() -> list[nn.Module]:
        width = 128
        dimensions = [192, width * 3, width * 4, width * 4, width * 4]
        block = _ConvNeXtBlockAdaLN
        return [
            _patch_downsample(3, dimensions[0], rate=4),
            *(block(dimensions[0], kernel_size=7) for _ in range(6)),
            block(dimensions[0]),
            _patch_downsample(dimensions[0], dimensions[1]),
            *(block(dimensions[1], kernel_size=7) for _ in range(6)),
            _SetKey("enc_s8"),
            block(dimensions[1]),
            _patch_downsample(dimensions[1], dimensions[2]),
            *(block(dimensions[2], kernel_size=5) for _ in range(6)),
            _SetKey("enc_s16"),
            block(dimensions[2]),
            _patch_downsample(dimensions[2], dimensions[3]),
            *(block(dimensions[3], kernel_size=3) for _ in range(4)),
            _SetKey("enc_s32"),
            block(dimensions[3]),
            _patch_downsample(dimensions[3], dimensions[4]),
            *(block(dimensions[4], kernel_size=1) for _ in range(4)),
            _SetKey("enc_s64"),
        ]

    @staticmethod
    def _make_decoder() -> list[nn.Module]:
        width = 128
        dimensions = [width * 4, width * 4, width * 3, width * 2, width]
        z_dimensions = [32, 32, 96, 8]
        block = _ConvNeXtBlockAdaLN
        latent = _QARVLatentBlock
        return [
            latent(
                dimensions[0],
                z_dimensions[0],
                enc_key="enc_s64",
                enc_width=width * 4,
                kernel_size=1,
                mlp_ratio=4,
            ),
            block(dimensions[0], kernel_size=1, mlp_ratio=4),
            _patch_upsample(dimensions[0], dimensions[1]),
            block(dimensions[1], kernel_size=3, mlp_ratio=3),
            *(
                latent(
                    dimensions[1],
                    z_dimensions[1],
                    enc_key="enc_s32",
                    enc_width=width * 4,
                    kernel_size=3,
                    mlp_ratio=3,
                )
                for _ in range(2)
            ),
            block(dimensions[1], kernel_size=3, mlp_ratio=3),
            _patch_upsample(dimensions[1], dimensions[2]),
            block(dimensions[2], kernel_size=5, mlp_ratio=2),
            *(
                latent(
                    dimensions[2],
                    z_dimensions[2],
                    enc_key="enc_s16",
                    enc_width=width * 4,
                    kernel_size=5,
                    mlp_ratio=2,
                )
                for _ in range(3)
            ),
            block(dimensions[2], kernel_size=5, mlp_ratio=2),
            _patch_upsample(dimensions[2], dimensions[3]),
            block(dimensions[3], kernel_size=7, mlp_ratio=1.75),
            *(
                latent(
                    dimensions[3],
                    z_dimensions[3],
                    enc_key="enc_s8",
                    enc_width=width * 3,
                    kernel_size=7,
                    mlp_ratio=1.75,
                )
                for _ in range(3)
            ),
            _CompressionStopFlag(),
            block(dimensions[3], kernel_size=7, mlp_ratio=1.75),
            _patch_upsample(dimensions[3], dimensions[4]),
            *(block(dimensions[4], kernel_size=7, mlp_ratio=1.5) for _ in range(8)),
            _patch_upsample(dimensions[4], 3, rate=4),
        ]

    def configure_runtime(self, runtime: Mapping[str, Any]) -> None:
        if set(runtime) != {"lmb"}:
            raise ValueError("QARV runtime configuration must contain only 'lmb'.")
        self.set_lmb(float(runtime["lmb"]))

    def set_lmb(self, lmb: float) -> None:
        if not math.isfinite(lmb) or lmb <= 0:
            raise ValueError("QARV lambda must be finite and positive.")
        self._lmb = float(lmb)

    def _expand_lmb(self, lmb: Tensor | float | int, batch_size: int) -> Tensor:
        if isinstance(lmb, Tensor):
            if lmb.numel() == 1:
                lmb = float(lmb.item())
            elif tuple(lmb.shape) != (batch_size,):
                raise ValueError("QARV lambda tensor must have one value per image.")
            else:
                return lmb
        return torch.full((batch_size,), float(lmb), device=self._dummy.device)

    def _get_lmb_embedding(self, lmb: Tensor | float | int, batch_size: int) -> Tensor:
        lmb_tensor = self._expand_lmb(lmb, batch_size)
        scaled = torch.log(lmb_tensor) * self._sin_period / math.log(self.max_lambda)
        return self.lmb_embedding(
            _sinusoidal_embedding(
                scaled, dim=self.lmb_embed_dim[0], max_period=self._sin_period
            )
        )

    def _preprocess_input(self, image: Tensor) -> Tensor:
        if (
            image.ndim != 4
            or image.shape[-2] % self.max_stride
            or image.shape[-1] % self.max_stride
        ):
            raise ValueError("QARV input height and width must be divisible by 64.")
        if image.requires_grad:
            raise ValueError("QARV inference input must not require gradients.")
        return image.clone().add_(self.im_shift).mul_(self.im_scale)

    @staticmethod
    def _process_output(x: Tensor) -> Tensor:
        return x.clone().clamp_(min=-1.0, max=1.0).mul_(0.5).add_(0.5)

    def forward_end2end(
        self, image: Tensor, *, lmb: Tensor | float | int, mode: str = "trainval"
    ) -> tuple[Tensor, list[dict[str, Tensor | list[bytes]]]]:
        x = self._preprocess_input(image)
        embedding = self._get_lmb_embedding(lmb, image.shape[0])
        _, encoder_features = self.encoder(x, embedding)
        feature = self.bias.expand(
            image.shape[0], -1, x.shape[-2] // 64, x.shape[-1] // 64
        )
        latent_results: list[dict[str, Tensor | list[bytes]]] = []
        for block in self.dec_blocks:
            if getattr(block, "is_latent_block", False):
                feature, result = block(
                    feature,
                    embedding,
                    encoder_feature=encoder_features[block.enc_key],
                    mode=mode,
                )
                latent_results.append(result)
            elif isinstance(block, _CompressionStopFlag) and mode == "compress":
                return feature, latent_results
            elif getattr(block, "requires_embedding", False):
                feature = block(feature, embedding)
            else:
                feature = block(feature)
        return feature, latent_results

    def forward(self, image: Tensor) -> dict[str, Tensor | dict[str, Tensor]]:
        reconstruction, latent_results = self.forward_end2end(image, lmb=self._lmb)
        likelihoods = {
            f"z{index}": torch.exp(-result["kl"])
            for index, result in enumerate(latent_results)
        }
        return {
            "x_hat": self._process_output(reconstruction),
            "likelihoods": likelihoods,
        }

    def update(self, force: bool = False) -> bool:
        changed = False
        for block in self.dec_blocks:
            if not getattr(block, "is_latent_block", False):
                continue
            entropy_model = block.discrete_gaussian
            if force or entropy_model.offset.numel() == 0:
                entropy_model.update()
                changed = True
        return changed

    def load_state_dict(self, state_dict: Mapping[str, Tensor], strict: bool = True):
        """Resize updated entropy buffers before a fresh strict load.

        Raw author checkpoints intentionally contain empty CDF buffers; a
        standard artifact contains populated 64-row tables after ``update``.
        This follows ``CompressionModel.load_state_dict`` without requiring
        QARV to inherit an unrelated base VAE API.
        """
        for name, module in self.named_modules():
            if not isinstance(module, _QARVDiscretizedGaussian):
                continue
            if not any(key.startswith(name) for key in state_dict):
                continue
            update_registered_buffers(
                module,
                name,
                ["_quantized_cdf", "_offset", "_cdf_length"],
                state_dict,
            )
        return super().load_state_dict(state_dict, strict=strict)

    def _compress_body(self, image: Tensor) -> bytes:
        _, latent_results = self.forward_end2end(image, lmb=self._lmb, mode="compress")
        if len(latent_results) != self.num_latents or image.shape[0] != 1:
            raise RuntimeError("QARV coding requires exactly one complete image.")
        strings = [result["strings"][0] for result in latent_results]
        header = struct.pack("f", self._lmb) + struct.pack(
            "3H", image.shape[0], image.shape[-2] // 64, image.shape[-1] // 64
        )
        return header + _pack_latent_strings(strings)

    def _decompress_body(self, payload: bytes) -> Tensor:
        if len(payload) < 10:
            raise ValueError("QARV payload is shorter than its lambda/shape header.")
        lmb = struct.unpack("f", payload[:4])[0]
        batch_size, height, width = struct.unpack("3H", payload[4:10])
        strings = _unpack_latent_strings(payload[10:])
        if len(strings) != self.num_latents:
            raise ValueError(
                "QARV payload latent count does not match this architecture."
            )
        embedding = self._get_lmb_embedding(lmb, batch_size)
        feature = self.bias.expand(batch_size, -1, height, width)
        string_index = 0
        for block in self.dec_blocks:
            if getattr(block, "is_latent_block", False):
                feature, _ = block(
                    feature,
                    embedding,
                    mode="decompress",
                    strings=[strings[string_index]],
                )
                string_index += 1
            elif getattr(block, "requires_embedding", False):
                feature = block(feature, embedding)
            else:
                feature = block(feature)
        return self._process_output(feature)

    def compress(self, image: Tensor) -> dict[str, Any]:
        """Return the author body stream through CompressAI's standard shape."""
        return {
            "strings": [[self._compress_body(image)]],
            "shape": tuple(image.shape[-2:]),
        }

    def decompress(
        self, strings: Sequence[Any], shape: Any = None
    ) -> dict[str, Tensor]:
        del shape
        try:
            payload = strings[0][0]
        except (IndexError, TypeError) as error:
            raise ValueError(
                "QARV standard body stream must contain one byte string."
            ) from error
        if not isinstance(payload, bytes):
            raise TypeError("QARV standard body stream must be bytes.")
        return {"x_hat": self._decompress_body(payload)}

    def compress_file_container(
        self, image: Tensor, original_size: tuple[int, int]
    ) -> bytes:
        """Encode the exact author file container, including original H/W."""
        height, width = (int(value) for value in original_size)
        return struct.pack("2H", height, width) + self._compress_body(image)

    def decompress_file_container(self, payload: bytes) -> Tensor:
        """Decode an author file container and crop back to original H/W."""
        if len(payload) < 4:
            raise ValueError(
                "QARV file container is shorter than its image-size header."
            )
        height, width = struct.unpack("2H", payload[:4])
        return self._decompress_body(payload[4:])[:, :, :height, :width]
