# Copyright (c) 2026 UnoC-727
# SPDX-License-Identifier: MIT

"""PyWavelets-backed single-level DWT / IDWT primitives.

Unlike :mod:`compressai.layers.wave.wavelet`, which adapts
``pytorch_wavelets``, these layers use :mod:`pywt` only to materialize fixed
analysis and synthesis filters. The transform itself runs as PyTorch grouped
convolutions, so it remains on the caller's CUDA device after construction.

The channel order is low-low, low-high, high-low, high-high. It matches the
single-level convention used by :class:`DWT2D` / :class:`IDWT2D`, while the
separate class names make the optional backend explicit.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch import Tensor

try:
    import pywt
except ModuleNotFoundError as error:
    pywt = None  # type: ignore[assignment]
    _PYWAVELETS_IMPORT_ERROR = error
else:
    _PYWAVELETS_IMPORT_ERROR = None

__all__ = [
    "PyWaveletsDWT2D",
    "PyWaveletsIDWT2D",
    "is_pywavelets_available",
]


def is_pywavelets_available() -> bool:
    """Return ``True`` when the optional :mod:`pywt` package is importable."""
    return pywt is not None


def _require_pywavelets() -> None:
    if is_pywavelets_available():
        return
    raise ModuleNotFoundError(
        "PyWavelets-backed wavelet layers require the optional dependency "
        "`PyWavelets`. Install the card-specific `lic-*` UV group that "
        "declares it."
    ) from _PYWAVELETS_IMPORT_ERROR


class _PyWaveletsDWTFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: Tensor, w_ll: Tensor, w_lh: Tensor, w_hl: Tensor, w_hh: Tensor):
        x = x.contiguous()
        ctx.save_for_backward(w_ll, w_lh, w_hl, w_hh)
        ctx.shape = x.shape
        channels = x.shape[1]
        padding = w_ll.shape[-1] // 4
        bands = [
            F.conv2d(
                x,
                weight.expand(channels, -1, -1, -1),
                stride=2,
                groups=channels,
                padding=padding,
            )
            for weight in (w_ll, w_lh, w_hl, w_hh)
        ]
        return torch.cat(bands, dim=1)

    @staticmethod
    def backward(ctx, grad_output: Tensor):
        grad_input = None
        if ctx.needs_input_grad[0]:
            w_ll, w_lh, w_hl, w_hh = ctx.saved_tensors
            batch, channels, height, width = ctx.shape
            grad_output = grad_output.view(batch, 4, -1, height // 2, width // 2)
            grad_output = grad_output.transpose(1, 2).reshape(
                batch, -1, height // 2, width // 2
            )
            filters = torch.cat([w_ll, w_lh, w_hl, w_hh], dim=0).repeat(
                channels, 1, 1, 1
            )
            grad_input = F.conv_transpose2d(
                grad_output,
                filters,
                stride=2,
                groups=channels,
                padding=w_ll.shape[-1] // 4,
            )
        return grad_input, None, None, None, None


class _PyWaveletsIDWTFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: Tensor, filters: Tensor) -> Tensor:
        ctx.save_for_backward(filters)
        ctx.shape = x.shape
        batch, _, height, width = x.shape
        x = x.view(batch, 4, -1, height, width).transpose(1, 2)
        channels = x.shape[1]
        x = x.reshape(batch, -1, height, width)
        return F.conv_transpose2d(
            x, filters.repeat(channels, 1, 1, 1), stride=2, groups=channels
        )

    @staticmethod
    def backward(ctx, grad_output: Tensor):
        grad_input = None
        if ctx.needs_input_grad[0]:
            (filters,) = ctx.saved_tensors
            batch, channels, height, width = ctx.shape
            channels //= 4
            grad_output = grad_output.contiguous()
            w_ll, w_lh, w_hl, w_hh = torch.unbind(filters, dim=0)
            bands = [
                F.conv2d(
                    grad_output,
                    weight.unsqueeze(1).expand(channels, -1, -1, -1),
                    stride=2,
                    groups=channels,
                )
                for weight in (w_ll, w_lh, w_hl, w_hh)
            ]
            grad_input = torch.cat(bands, dim=1)
        return grad_input, None


class PyWaveletsDWT2D(nn.Module):
    """Single-level grouped-convolution DWT using filters from :mod:`pywt`."""

    def __init__(self, wave: str = "haar") -> None:
        super().__init__()
        _require_pywavelets()
        assert pywt is not None
        wavelet = pywt.Wavelet(wave)
        dec_hi = torch.tensor(wavelet.dec_hi[::-1])
        dec_lo = torch.tensor(wavelet.dec_lo[::-1])
        for name, first, second in (
            ("w_ll", dec_lo, dec_lo),
            ("w_lh", dec_lo, dec_hi),
            ("w_hl", dec_hi, dec_lo),
            ("w_hh", dec_hi, dec_hi),
        ):
            self.register_buffer(
                name,
                (first.unsqueeze(0) * second.unsqueeze(1))
                .unsqueeze(0)
                .unsqueeze(0)
                .to(torch.float32),
            )

    def forward(self, input_tensor: Tensor) -> Tensor:
        return _PyWaveletsDWTFunction.apply(
            input_tensor, self.w_ll, self.w_lh, self.w_hl, self.w_hh
        )


class PyWaveletsIDWT2D(nn.Module):
    """Inverse counterpart of :class:`PyWaveletsDWT2D`."""

    def __init__(self, wave: str = "haar") -> None:
        super().__init__()
        _require_pywavelets()
        assert pywt is not None
        wavelet = pywt.Wavelet(wave)
        rec_hi = torch.tensor(wavelet.rec_hi)
        rec_lo = torch.tensor(wavelet.rec_lo)
        filters = torch.cat(
            [
                (first.unsqueeze(0) * second.unsqueeze(1)).unsqueeze(0).unsqueeze(1)
                for first, second in (
                    (rec_lo, rec_lo),
                    (rec_lo, rec_hi),
                    (rec_hi, rec_lo),
                    (rec_hi, rec_hi),
                )
            ],
            dim=0,
        )
        self.register_buffer("filters", filters.to(torch.float32))

    def forward(self, input_tensor: Tensor) -> Tensor:
        return _PyWaveletsIDWTFunction.apply(input_tensor, self.filters)
