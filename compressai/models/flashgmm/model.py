"""FlashGMM-compatible Cheng2020 checkerboard model."""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Tuple

import torch
import torch.nn as nn

from torch import Tensor

from compressai.entropy_models import EntropyBottleneck
from compressai.latent_codecs import CheckerboardLatentCodec
from compressai.latent_codecs.base import LatentCodec
from compressai.layers import (
    CheckerboardMaskedConv2d,
    ResidualBlock,
    ResidualBlockUpsample,
    ResidualBlockWithStride,
    conv3x3,
    subpel_conv3x3,
)
from compressai.models.base import SimpleVAECompressionModel
from compressai.ops import quantize_ste
from compressai.registry import register_model

from .entropy import FlashGMMConditionalLatentCodec


class _FlashGMMHyperLatentCodec(LatentCodec):
    """Released hyper branch with the original ``hyper`` state hierarchy."""

    def __init__(
        self,
        entropy_bottleneck: EntropyBottleneck,
        h_a: nn.Module,
        h_s: nn.Module,
        quantizer: str = "noise",
    ) -> None:
        super().__init__()
        self.entropy_bottleneck = entropy_bottleneck
        self.h_a = h_a
        self.h_s = h_s
        self.quantizer = quantizer

    def forward(self, y: Tensor) -> Dict[str, Any]:
        z = self.h_a(y)
        z_hat, likelihoods = self.entropy_bottleneck(z)
        if self.quantizer == "ste":
            medians = self.entropy_bottleneck._get_medians()
            z_hat = quantize_ste(z - medians) + medians
        return {"likelihoods": {"z": likelihoods}, "params": self.h_s(z_hat)}

    def compress(self, y: Tensor) -> Dict[str, Any]:
        z = self.h_a(y)
        shape = z.shape[1:]
        strings = self.entropy_bottleneck.compress(z)
        z_hat = self.entropy_bottleneck.decompress(strings, shape[1:])
        return {"strings": [strings], "shape": shape, "params": self.h_s(z_hat)}

    def decompress(
        self, strings: List[List[bytes]], shape: Tuple[int, ...], **kwargs: Any
    ) -> Dict[str, Any]:
        (z_strings,) = strings
        z_hat = self.entropy_bottleneck.decompress(z_strings, shape[1:])
        return {"params": self.h_s(z_hat)}


class _FlashGMMHyperpriorLatentCodec(LatentCodec):
    """Retain the pre-2025 ``latent_codec.hyper`` release protocol."""

    def __init__(self, latent_codec: Mapping[str, LatentCodec]) -> None:
        super().__init__()
        required = {"y", "hyper"}
        missing = required.difference(latent_codec)
        if missing:
            raise KeyError(f"Missing FlashGMM latent codec entries: {sorted(missing)}")
        self.y = latent_codec["y"]
        self.hyper = latent_codec["hyper"]
        self.latent_codec = dict(latent_codec)

    def forward(self, y: Tensor) -> Dict[str, Any]:
        hyper_out = self.hyper(y)
        y_out = self.y(y, hyper_out["params"])
        return {
            "likelihoods": {
                "y": y_out["likelihoods"]["y"],
                "z": hyper_out["likelihoods"]["z"],
            },
            "y_hat": y_out["y_hat"],
        }

    def compress(self, y: Tensor) -> Dict[str, Any]:
        hyper_out = self.hyper.compress(y)
        y_out = self.y.compress(y, hyper_out["params"])
        [z_strings] = hyper_out["strings"]
        return {
            "strings": [*y_out["strings"], z_strings],
            "shape": {"y": y_out["shape"], "hyper": hyper_out["shape"]},
            "y_hat": y_out["y_hat"],
        }

    def decompress(
        self,
        strings: List[List[bytes]],
        shape: Mapping[str, Tuple[int, ...]],
        **kwargs: Any,
    ) -> Dict[str, Any]:
        *y_strings, z_strings = strings
        hyper_out = self.hyper.decompress([z_strings], tuple(shape["hyper"]))
        y_out = self.y.decompress(y_strings, tuple(shape["y"]), hyper_out["params"])
        return {"y_hat": y_out["y_hat"]}


class _FlashGMMCheckerboardLatentCodec(CheckerboardLatentCodec):
    """Checkerboard decoder compatible with GMM stream metadata.

    The release carries a tuple ``(bitstream, max_abs, nonzero_channels)``
    for each checkerboard pass.  Current generic checkerboard decompression
    infers batch size from ``len(stream)``, which is correct for a list of
    byte strings but incorrectly treats that metadata tuple as a three-image
    batch.  This state-free override preserves the release's batch-one coding
    protocol without changing the shared codec.
    """

    def decompress(
        self,
        strings: List[Any],
        shape: Tuple[int, ...],
        side_params: Tensor,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        if len(strings) != 2:
            raise ValueError("FlashGMM checkerboard coding requires two streams.")
        channels, height, width = shape
        y_shape = (channels, height, width // 2)
        y_hat_parts = side_params.new_zeros((2, 1, channels, height, width // 2))
        side_parts = self.unembed(side_params)

        for index in range(2):
            context = self.unembed(self.context_prediction(self.embed(y_hat_parts)))[
                index
            ]
            if index == 0:
                context = self._mask_all(context)
            params = self.entropy_parameters(self.merge(context, side_parts[index]))
            y_out = self.latent_codec["y"].decompress([strings[index]], y_shape, params)
            y_hat_parts[index] = y_out["y_hat"]

        return {"y_hat": self.embed(y_hat_parts)}


@register_model("flashgmm-cheng2020-anchor-checkerboard-gmmv2")
class FlashGMMCheng2020AnchorCheckerboardGMMv2(SimpleVAECompressionModel):
    """Public FlashGMM `Cheng2020AnchorCheckerboardGMMv2` MSE model.

    The transform and raw namespace follow the released model.  Dynamic GMM
    coding is isolated to :class:`FlashGMMConditionalLatentCodec`, so neither
    the global CompressAI ANS binding nor unrelated checkerboard models change.
    """

    def __init__(
        self,
        N: int = 192,
        K: int = 4,
        quantizer: str = "noise",
        approximation: str = "polya",
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        if K != 4:
            raise ValueError("The released FlashGMM checkpoints use K=4.")
        self.N = int(N)
        self.K = int(K)

        self.g_a = nn.Sequential(
            ResidualBlockWithStride(3, N, stride=2),
            ResidualBlock(N, N),
            ResidualBlockWithStride(N, N, stride=2),
            ResidualBlock(N, N),
            ResidualBlockWithStride(N, N, stride=2),
            ResidualBlock(N, N),
            conv3x3(N, N, stride=2),
        )
        self.g_s = nn.Sequential(
            ResidualBlock(N, N),
            ResidualBlockUpsample(N, N, 2),
            ResidualBlock(N, N),
            ResidualBlockUpsample(N, N, 2),
            ResidualBlock(N, N),
            ResidualBlockUpsample(N, N, 2),
            ResidualBlock(N, N),
            subpel_conv3x3(N, 3, 2),
        )
        h_a = nn.Sequential(
            conv3x3(N, N),
            nn.LeakyReLU(inplace=True),
            conv3x3(N, N),
            nn.LeakyReLU(inplace=True),
            conv3x3(N, N, stride=2),
            nn.LeakyReLU(inplace=True),
            conv3x3(N, N),
            nn.LeakyReLU(inplace=True),
            conv3x3(N, N, stride=2),
        )
        h_s = nn.Sequential(
            conv3x3(N, N),
            nn.LeakyReLU(inplace=True),
            subpel_conv3x3(N, N, 2),
            nn.LeakyReLU(inplace=True),
            conv3x3(N, N * 3 // 2),
            nn.LeakyReLU(inplace=True),
            subpel_conv3x3(N * 3 // 2, N * 3 // 2, 2),
            nn.LeakyReLU(inplace=True),
            conv3x3(N * 3 // 2, N * 2),
        )
        self.latent_codec = _FlashGMMHyperpriorLatentCodec(
            {
                "y": _FlashGMMCheckerboardLatentCodec(
                    latent_codec={
                        "y": FlashGMMConditionalLatentCodec(
                            K=K,
                            quantizer=quantizer,
                            approximation=approximation,
                        )
                    },
                    entropy_parameters=nn.Sequential(
                        nn.Conv2d(N * 12 // 3, N * 10 // 3, 1),
                        nn.LeakyReLU(inplace=True),
                        nn.Conv2d(N * 10 // 3, N * 10 // 3, 1),
                        nn.LeakyReLU(inplace=True),
                        nn.Conv2d(N * 10 // 3, 3 * K * N, 1),
                    ),
                    context_prediction=CheckerboardMaskedConv2d(
                        N, 2 * N, kernel_size=5, stride=1, padding=2
                    ),
                    forward_method="onepass",
                ),
                "hyper": _FlashGMMHyperLatentCodec(
                    entropy_bottleneck=EntropyBottleneck(N),
                    h_a=h_a,
                    h_s=h_s,
                    quantizer="ste",
                ),
            }
        )

    @classmethod
    def from_state_dict(
        cls, state_dict: Mapping[str, Tensor]
    ) -> "FlashGMMCheng2020AnchorCheckerboardGMMv2":
        N = state_dict["g_a.0.conv1.weight"].size(0)
        output_channels = state_dict["latent_codec.y.entropy_parameters.4.weight"].size(
            0
        )
        K = output_channels // (3 * N)
        model = cls(N=N, K=K)
        model.load_state_dict(state_dict)
        return model
