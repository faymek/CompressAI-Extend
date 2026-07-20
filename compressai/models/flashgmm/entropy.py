"""Checkpoint-compatible GMM latent codec for the public FlashGMM release."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn

from torch import Tensor

from compressai.entropy_models import GaussianMixtureConditional
from compressai.latent_codecs.base import LatentCodec
from compressai.ops import quantize_ste

from . import coder


class FlashGMMConditionalLatentCodec(LatentCodec):
    """GMM latent codec with the release's state layout and scalar coder.

    This class owns the FlashGMM-specific actual-coding path.  Its only
    registered entropy-model child is deliberately named
    ``gaussian_mixture_conditional`` so public raw checkpoints strict-load
    directly.  The likelihood estimator reuses CompressAI's existing GMM
    conditional; only dynamic actual coding is model-local.
    """

    gaussian_mixture_conditional: GaussianMixtureConditional
    entropy_parameters: nn.Module

    def __init__(
        self,
        K: int = 4,
        scale_table: Optional[Union[List, Tuple]] = None,
        gaussian_mixture_conditional: Optional[GaussianMixtureConditional] = None,
        entropy_parameters: Optional[nn.Module] = None,
        quantizer: str = "noise",
        chunks: Tuple[str, str, str] = ("scales", "means", "weights"),
        approximation: str = "polya",
        **kwargs: Any,
    ) -> None:
        super().__init__()
        if K != 4:
            raise ValueError("The public FlashGMM checkpoints require K=4.")
        if quantizer not in {"noise", "weighted_mean_ste"}:
            raise ValueError(f"Unsupported FlashGMM quantizer: {quantizer!r}")
        if tuple(chunks) != ("scales", "means", "weights"):
            raise ValueError(
                "FlashGMM requires (scales, means, weights) entropy chunks."
            )
        coder.approximation_mode(approximation)
        self.K = int(K)
        self.quantizer = quantizer
        self.approximation = approximation
        self.gaussian_mixture_conditional = (
            gaussian_mixture_conditional
            if gaussian_mixture_conditional is not None
            else GaussianMixtureConditional(K=self.K, scale_table=scale_table, **kwargs)
        )
        self.entropy_parameters = entropy_parameters or nn.Identity()
        self.chunks = tuple(chunks)

    def _chunk(self, params: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        scales, means, weights = params.chunk(3, dim=1)
        return scales, means, weights

    def _weights(self, weights: Tensor) -> Tensor:
        batch, channels, height, width = weights.shape
        if channels % self.K:
            raise ValueError("FlashGMM weight channels must be divisible by K.")
        weights = weights.reshape(batch, self.K, channels // self.K, height, width)
        return torch.softmax(weights, dim=1).reshape(batch, channels, height, width)

    def _gmm_parameters(self, ctx_params: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        scales, means, weights = self._chunk(self.entropy_parameters(ctx_params))
        return scales, means, self._weights(weights)

    def _weighted_mean_parameters(
        self, means: Tensor, weights: Tensor
    ) -> tuple[Tensor, Tensor]:
        batch, _, height, width = means.shape
        means_components = means.reshape(batch, self.K, -1, height, width)
        weights_components = weights.reshape(batch, self.K, -1, height, width)
        weighted_mean = torch.sum(means_components * weights_components, dim=1)
        centered_means = (means_components - weighted_mean.unsqueeze(1)).reshape_as(
            means
        )
        return weighted_mean, centered_means

    def forward(self, y: Tensor, ctx_params: Tensor) -> Dict[str, Any]:
        scales, means, weights = self._gmm_parameters(ctx_params)
        if self.quantizer == "noise":
            y_hat, likelihoods = self.gaussian_mixture_conditional(
                y, scales, means, weights
            )
        else:
            weighted_mean, means = self._weighted_mean_parameters(means, weights)
            y_hat = quantize_ste(y - weighted_mean) + weighted_mean
            y_hat, likelihoods = self.gaussian_mixture_conditional(
                y_hat, scales, means, weights
            )
        return {"likelihoods": {"y": likelihoods}, "y_hat": y_hat}

    @staticmethod
    def _maximum_abs_value(y: Tensor) -> int:
        maximum = max(torch.abs(y.max()).int().item(), torch.abs(y.min()).int().item())
        return max(1, int(maximum) + 1)

    def _flatten_parameters(
        self, scales: Tensor, means: Tensor, weights: Tensor, nonzero: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        shape = (scales.size(0), self.K, scales.size(1) // self.K, -1)

        def flatten(value: Tensor) -> Tensor:
            return (
                value.reshape(*shape)[:, :, nonzero]
                .permute(1, 0, 2, 3)
                .reshape(self.K, -1)
                .permute(1, 0)
                .contiguous()
            )

        return flatten(scales).clamp(0.11, 256), flatten(means), flatten(weights)

    @staticmethod
    def _nonzero_channels(y_quantized: Tensor) -> Tensor:
        if y_quantized.size(0) != 1:
            raise ValueError("FlashGMM actual coding currently supports batch size 1.")
        nonzero = torch.sum(torch.abs(y_quantized), dim=(2, 3)).squeeze(0) != 0
        return torch.nonzero(nonzero, as_tuple=False).flatten()

    def compress(self, y: Tensor, ctx_params: Tensor) -> Dict[str, Any]:
        scales, means, weights = self._gmm_parameters(ctx_params)
        if self.quantizer == "weighted_mean_ste":
            weighted_mean, means = self._weighted_mean_parameters(means, weights)
            y_quantized = quantize_ste(y - weighted_mean)
        else:
            weighted_mean = None
            y_quantized = torch.round(y)

        maximum_abs_value = self._maximum_abs_value(y_quantized)
        nonzero = self._nonzero_channels(y_quantized)
        symbols = y_quantized[:, nonzero].reshape(-1).to(torch.int32)
        flat_scales, flat_means, flat_weights = self._flatten_parameters(
            scales, means, weights, nonzero
        )
        bitstream = coder.encode(
            symbols,
            flat_scales,
            flat_means,
            flat_weights,
            approximation=self.approximation,
        )
        metadata = (bitstream, maximum_abs_value, nonzero.cpu())
        return {
            "strings": [metadata],
            "shape": y.shape[1:],
            "y_hat": y_quantized
            if weighted_mean is None
            else y_quantized + weighted_mean,
        }

    def decompress(
        self,
        strings: List[Tuple[bytes, int, Tensor]],
        shape: Tuple[int, ...],
        ctx_params: Tensor,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        (metadata,) = strings
        bitstream, maximum_abs_value, stored_nonzero = metadata
        scales, means, weights = self._gmm_parameters(ctx_params)
        if self.quantizer == "weighted_mean_ste":
            weighted_mean, means = self._weighted_mean_parameters(means, weights)
        else:
            weighted_mean = None

        nonzero = stored_nonzero.to(device=scales.device, dtype=torch.long)
        flat_scales, flat_means, flat_weights = self._flatten_parameters(
            scales, means, weights, nonzero
        )
        symbols = coder.decode(
            bitstream,
            flat_scales,
            flat_means,
            flat_weights,
            maximum_abs_value=maximum_abs_value,
            approximation=self.approximation,
        )
        batch, channels, height, width = (
            scales.shape[0],
            scales.shape[1] // self.K,
            scales.shape[2],
            scales.shape[3],
        )
        y_hat = scales.new_zeros((batch, channels, height, width))
        y_hat[:, nonzero] = symbols.reshape(batch, -1, height, width).to(y_hat.dtype)
        if weighted_mean is not None:
            y_hat = y_hat + weighted_mean
        if len(shape) == 3 and tuple(y_hat.shape[1:]) != tuple(shape):
            raise RuntimeError(
                "FlashGMM decoder shape does not match the checkerboard codec."
            )
        if len(shape) == 2 and tuple(y_hat.shape[2:]) != tuple(shape):
            raise RuntimeError("FlashGMM decoder spatial shape is inconsistent.")
        return {"y_hat": y_hat}
