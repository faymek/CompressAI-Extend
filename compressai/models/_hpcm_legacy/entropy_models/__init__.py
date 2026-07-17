"""HPCM entropy helpers backed by CompressAI's byte-compatible native ANS."""

from __future__ import annotations

import numpy as np

from compressai.ans import BufferedRansEncoder, RansDecoder


def _ints(value):
    return np.asarray(value, dtype=np.int32).tolist()


class ubransEncoder:
    def __init__(self) -> None:
        self._encoder = BufferedRansEncoder()

    def encode_with_indexes(self, symbols, indexes, cdfs, lengths, offsets) -> None:
        self._encoder.encode_with_indexes(
            _ints(symbols),
            _ints(indexes),
            _ints(cdfs),
            _ints(lengths),
            _ints(offsets),
        )

    def flush(self) -> bytes:
        return self._encoder.flush()


class ubransDecoder:
    def __init__(self) -> None:
        self._decoder = RansDecoder()

    def set_stream(self, stream: bytes) -> None:
        self._decoder.set_stream(stream)

    def decode_stream(self, indexes, cdfs, lengths, offsets):
        return self._decoder.decode_stream(
            _ints(indexes),
            _ints(cdfs),
            _ints(lengths),
            _ints(offsets),
        )
