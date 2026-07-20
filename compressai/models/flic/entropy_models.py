"""Entropy-model compatibility components for the public FLIC checkpoints.

The FLIC release uses a Gaussian conditional indexed jointly by fractional
mean and scale. It is intentionally model-local: this is not a general
replacement for CompressAI's public entropy-model API.
"""

from __future__ import annotations

import math

from typing import Any

import scipy.stats as sps
import torch
import torch.nn as nn

from torch import Tensor

from compressai.entropy_models import EntropyModel
from compressai.ops import LowerBound


class Scaler:
    """Logarithmic quantizer used by FLIC's scale-indexed prior."""

    def __init__(
        self,
        scales_min: float = 0.01,
        scales_max: float = 256.0,
        num_bins: int = 256,
        verify_valid_scales: bool = True,
    ) -> None:
        self.scales_min = float(scales_min)
        self.scales_max = float(scales_max)
        self.num_bins = int(num_bins)
        self.verify_valid_scales = bool(verify_valid_scales)

    def to_scale_idx(self, scales: Tensor, training: bool = True) -> Tensor:
        if self.verify_valid_scales:
            assert (scales > 0.0).all(), "FLIC scales must be positive."
        scales = scales + self.scales_min
        index = torch.log(scales) - math.log(self.scales_min)
        normalizer = self.scales_max / self.scales_min + 1.0
        index = index / math.log(normalizer)
        index = index * (self.num_bins - 1)
        return index if training else torch.round(index)

    def from_scale_idx(self, index: Tensor) -> Tensor:
        index = index / (self.num_bins - 1)
        normalizer = self.scales_max / self.scales_min + 1.0
        return torch.exp(index * math.log(normalizer) + math.log(self.scales_min))


class ContinuousIndexedGaussianConditional(EntropyModel):
    """FLIC's continuous Gaussian conditional over mean/scale indices."""

    def __init__(
        self,
        index_ranges: tuple[int, int],
        *args: Any,
        scale_bound: float = 0.01,
        tail_mass: float = 2**-8,
        precision: int = 12,
        scaler: Scaler | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.precision = int(precision)
        self._index_ranges = tuple(int(value) for value in index_ranges)
        self._num_means, self._num_scales = self._index_ranges
        self._not_one_mean = self._num_means != 1
        self._scaler = scaler or Scaler(
            num_bins=self._num_scales, scales_min=scale_bound
        )
        if self._scaler.num_bins != self._num_scales:
            raise ValueError("Scaler bins must match the number of FLIC scales.")
        if scale_bound <= 0:
            raise ValueError("scale_bound must be positive.")
        self.tail_mass = float(tail_mass)
        self.lower_bound_scale = LowerBound(scale_bound)
        self.lower_bound_zero = LowerBound(0.0)
        self.upper_bound_mean = LowerBound(-float(self._num_means - 1))
        self.upper_bound_scale = LowerBound(-float(self._num_scales - 1))

        self.register_buffer("scale_bound", torch.tensor([float(scale_bound)]))
        self.register_buffer("_indexes_table", torch.Tensor())
        self.register_buffer("_prior_mean", torch.Tensor())
        self.register_buffer("_prior_scale", torch.Tensor())
        self._prior_dtype = torch.float32

    def _get_prior_params(
        self, means_index: Tensor, scales_index: Tensor
    ) -> tuple[Tensor, Tensor]:
        scales = self._scaler.from_scale_idx(scales_index)
        means = means_index / self._num_means - 0.5 * self._not_one_mean
        return means, scales

    @staticmethod
    def _prepare_table(table: Tensor) -> Tensor:
        return table.to(torch.float32)

    @staticmethod
    def _standardized_cumulative(inputs: Tensor) -> Tensor:
        return 0.5 * torch.erfc(float(-(2**-0.5)) * inputs)

    def update_tables(self, force: bool = True) -> bool:
        if self._offset.numel() > 0 and not force:
            return False
        device = self.scale_bound.device
        indexes = torch.meshgrid(
            *[
                torch.arange(0, value, dtype=torch.int32, device=device)
                for value in self._index_ranges
            ],
            indexing="ij",
        )
        indexes_tensor = torch.stack(indexes, dim=-1)
        self._indexes_table = self._prepare_table(indexes_tensor)
        self._prior_mean, self._prior_scale = self._get_prior_params(
            indexes_tensor[..., 0], indexes_tensor[..., 1]
        )
        self._build_tables()
        return True

    def _build_tables(self) -> None:
        device = self.scale_bound.device
        prior_mean = self._prior_mean.detach().cpu().numpy()
        prior_scale = self._prior_scale.detach().cpu().numpy()
        normal = sps.norm(prior_mean, prior_scale)
        tail_lower = torch.tensor(normal.ppf(self.tail_mass / 2), device=device)
        tail_upper = torch.tensor(normal.ppf(1.0 - self.tail_mass / 2), device=device)
        minimas = torch.floor(tail_lower).to(torch.int32)
        maximas = torch.ceil(tail_upper).to(torch.int32)
        pmf_start = minimas.to(self._prior_dtype)
        pmf_length = maximas - minimas + 1
        max_length = int(pmf_length.max().item())

        samples = torch.arange(max_length, device=device, dtype=self._prior_dtype)
        samples = samples[:, None, None] + pmf_start[None]
        prior_mean_tensor = self._prior_mean.to(device)
        prior_scale_tensor = self._prior_scale.to(device)
        upper = self._standardized_cumulative(
            (0.5 - (samples - prior_mean_tensor).abs()) / prior_scale_tensor
        )
        lower = self._standardized_cumulative(
            (-0.5 - (samples - prior_mean_tensor).abs()) / prior_scale_tensor
        )
        num_pmfs = self._num_means * self._num_scales
        flat_lengths = pmf_length.reshape(num_pmfs)
        pmf = (upper - lower).reshape(max_length, num_pmfs).T
        tail_mass = 2 * lower.reshape(max_length, num_pmfs).T[:, :1]
        self._quantized_cdf = self._pmf_to_cdf(pmf, tail_mass, flat_lengths, max_length)
        self._offset = minimas.reshape(num_pmfs)
        self._cdf_length = flat_lengths + 2

    def _likelihood(self, inputs: Tensor, scales: Tensor, means: Tensor) -> Tensor:
        scales = self.lower_bound_scale(scales)
        values = torch.abs(inputs - means)
        upper = self._standardized_cumulative((0.5 - values) / scales)
        lower = self._standardized_cumulative((-0.5 - values) / scales)
        return upper - lower

    def _normalize_indexes(self, indexes: Tensor) -> Tensor:
        indexes = self.lower_bound_zero(indexes)
        means_index = -self.upper_bound_mean(-indexes[..., 0])
        scales_index = -self.upper_bound_scale(-indexes[..., 1])
        return torch.stack([means_index, scales_index], dim=-1)

    def forward(
        self,
        inputs: Tensor,
        scales: Tensor,
        means: Tensor,
        training: bool | None = None,
    ) -> tuple[Tensor, Tensor]:
        training = self.training if training is None else training
        outputs = self.quantize(inputs, "noise" if training else "dequantize")
        likelihood = self._likelihood(outputs, scales, means)
        if self.use_likelihood_bound:
            likelihood = self.likelihood_lower_bound(likelihood)
        return outputs, likelihood


class GsnConditionalLocScaleShift(nn.Module):
    """FLIC's likelihood estimator and CDF-table owner for y latents."""

    def __init__(
        self,
        num_scales: int = 256,
        min_scale: float = 0.01,
        num_means: int = 100,
        tail_mass: float = 2**-8,
        round_idx: bool = True,
    ) -> None:
        super().__init__()
        self._scaler = Scaler(num_bins=num_scales, scales_min=min_scale)
        self._num_means = int(num_means)
        self._round_idx = bool(round_idx)
        self._num_scales = int(num_scales)
        self._min_scale = float(min_scale)
        self._one_mean_flag = self._num_means == 1
        self._entropy_model = ContinuousIndexedGaussianConditional(
            index_ranges=(self._num_means, self._num_scales),
            tail_mass=tail_mass,
            scale_bound=min_scale,
            scaler=self._scaler,
            entropy_coder_precision=16,
        )

    @staticmethod
    def _round_st(inputs: Tensor) -> Tensor:
        return (torch.round(inputs) - inputs).detach() + inputs

    @staticmethod
    def verysoftplus(inputs: Tensor) -> Tensor:
        positive = torch.maximum(inputs, torch.zeros_like(inputs))
        negative = torch.minimum(inputs, torch.zeros_like(inputs))
        return torch.where(inputs > 0, positive + 1.0, 1.0 / (1.0 - negative))

    def _get_indexes(
        self, means: Tensor, scales: Tensor, training: bool = True
    ) -> Tensor:
        scales_index = self._scaler.to_scale_idx(
            self.verysoftplus(scales), training=training
        )
        means_index = (means - self._round_st(means) + 0.5) * self._num_means
        return torch.stack([means_index, scales_index], dim=-1)

    def forward(
        self,
        inputs: Tensor,
        scales: Tensor,
        means: Tensor,
        training: bool | None = None,
    ) -> tuple[Tensor, Tensor]:
        training = self.training if training is None else training
        quantized, likelihood = self._entropy_model(
            inputs, scales, means, training=training
        )
        if training:
            quantized = self._round_st(inputs)
        return quantized, likelihood

    def update(self, force: bool = True) -> bool:
        return self._entropy_model.update_tables(force=force)
