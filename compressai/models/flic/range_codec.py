"""Native batch range codec for FLIC's dynamic per-symbol CDF rows."""

from __future__ import annotations

import numpy as np


def _extension():
    try:
        from compressai import _flic_range
    except ImportError as error:
        raise ImportError(
            "FLIC batch actual coding requires the bundled compressai._flic_range "
            "extension. Reinstall the project with its normal native extensions enabled."
        ) from error
    return _flic_range


def encode_sequence(symbols: np.ndarray, cdf: np.ndarray) -> bytes:
    symbols = np.ascontiguousarray(symbols, dtype=np.int32).reshape(-1)
    cdf = np.ascontiguousarray(cdf, dtype=np.int32)
    return _extension().encode_sequence(symbols, cdf, 16)


def open_decoder(bitstream: bytes):
    return _extension().DecoderSession(bitstream)
