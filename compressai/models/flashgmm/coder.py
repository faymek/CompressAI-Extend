"""Model-local bindings for FlashGMM's scalar dynamic GMM rANS codec."""

from __future__ import annotations

from typing import Final

import numpy as np
import torch


APPROXIMATION_MODES: Final = {
    "polya": 0,
    "a-and-s": 1,
    "logistic": 2,
}


def approximation_mode(name: str) -> int:
    """Return the explicit CDF approximation code used by the extension."""
    try:
        return APPROXIMATION_MODES[name]
    except KeyError as error:
        options = ", ".join(APPROXIMATION_MODES)
        raise ValueError(
            f"Unknown FlashGMM approximation {name!r}; choose {options}."
        ) from error


def _extension():
    try:
        from compressai import _flashgmm
    except ImportError as error:
        raise ImportError(
            "FlashGMM actual coding requires the bundled compressai._flashgmm "
            "extension. Reinstall CompressAI-Extend with native extensions enabled."
        ) from error
    return _flashgmm


def _cpu_float_array(value: torch.Tensor) -> np.ndarray:
    return value.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy()


def encode(
    symbols: torch.Tensor,
    scales: torch.Tensor,
    means: torch.Tensor,
    weights: torch.Tensor,
    *,
    approximation: str,
) -> bytes:
    """Encode one flattened K=4 GMM symbol sequence on the CPU boundary."""
    symbols_array = (
        symbols.detach().to(device="cpu", dtype=torch.int32).contiguous().numpy()
    )
    return _extension().encode(
        symbols_array.reshape(-1),
        _cpu_float_array(scales),
        _cpu_float_array(means),
        _cpu_float_array(weights),
        approximation_mode(approximation),
    )


def decode(
    bitstream: bytes,
    scales: torch.Tensor,
    means: torch.Tensor,
    weights: torch.Tensor,
    *,
    maximum_abs_value: int,
    approximation: str,
) -> torch.Tensor:
    """Decode a flattened K=4 GMM symbol sequence on the CPU boundary."""
    symbols = _extension().decode(
        bitstream,
        _cpu_float_array(scales),
        _cpu_float_array(means),
        _cpu_float_array(weights),
        int(maximum_abs_value),
        approximation_mode(approximation),
    )
    return torch.from_numpy(np.asarray(symbols, dtype=np.int32)).to(
        device=scales.device
    )
