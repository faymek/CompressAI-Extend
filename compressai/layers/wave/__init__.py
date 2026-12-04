"""Optional-backend 2D DWT / IDWT primitives.

The :class:`DWT2D` / :class:`IDWT2D` pair wraps ``pytorch_wavelets``;
:class:`PyWaveletsDWT2D` / :class:`PyWaveletsIDWT2D` instead use ``pywt`` to
materialize fixed filters and execute the transform with PyTorch grouped
convolutions. Both backends use a channel-concatenated interface suitable for
stride-2 convolutional chains. Their optional dependencies are loaded lazily,
so base imports remain free of either wavelet stack.

The AuxT-specific :class:`compressai.models._helpers.auxt.WLS` /
:class:`~compressai.models._helpers.auxt.iWLS` blocks (Li et al., ICLR
2025) are built on top of these wrappers but live alongside their
model-integration helpers in :mod:`compressai.models._helpers.auxt`.
Install the optional extras with ``uv sync --locked --extra wavelet``.
"""

from __future__ import annotations

from .pywavelets import (
    PyWaveletsDWT2D,
    PyWaveletsIDWT2D,
    is_pywavelets_available,
)
from .wavelet import (
    DWT2D,
    DWT_2D,
    IDWT2D,
    IDWT_2D,
    is_pytorch_wavelets_available,
)

__all__ = [
    "DWT2D",
    "DWT_2D",
    "IDWT2D",
    "IDWT_2D",
    "PyWaveletsDWT2D",
    "PyWaveletsIDWT2D",
    "is_pywavelets_available",
    "is_pytorch_wavelets_available",
]
