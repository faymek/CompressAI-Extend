# Copyright (c) 2018 Project Nayuki
# SPDX-License-Identifier: MIT
# Complete source notice: licenses/Nayuki-LICENSE.

"""Small in-memory adaptation of iWave's embedded Nayuki arithmetic coder.

The iWave reference software attributes its arithmetic coder to Project Nayuki
under the MIT license. This module keeps the same 32-bit range state, frequency
table rules, bit order, and end-of-stream convention while exposing a bytes
interface suitable for a model-local compatibility container.
"""

from __future__ import annotations

from collections.abc import Sequence


class SimpleFrequencyTable:
    """Immutable-at-use frequency table with lazy cumulative frequencies."""

    def __init__(self, frequencies: Sequence[int]) -> None:
        self.frequencies = [int(value) for value in frequencies]
        if not self.frequencies or any(value < 0 for value in self.frequencies):
            raise ValueError(
                "Arithmetic frequencies must be a nonempty nonnegative list."
            )
        self.total = sum(self.frequencies)
        if self.total <= 0:
            raise ValueError("Arithmetic frequencies must have a positive total.")
        self._cumulative: list[int] | None = None

    def get_symbol_limit(self) -> int:
        return len(self.frequencies)

    def get_total(self) -> int:
        return self.total

    def get_low(self, symbol: int) -> int:
        self._ensure_cumulative()
        assert self._cumulative is not None
        return self._cumulative[symbol]

    def get_high(self, symbol: int) -> int:
        self._ensure_cumulative()
        assert self._cumulative is not None
        return self._cumulative[symbol + 1]

    def get(self, symbol: int) -> int:
        return self.frequencies[symbol]

    def _ensure_cumulative(self) -> None:
        if self._cumulative is not None:
            return
        cumulative = [0]
        for frequency in self.frequencies:
            cumulative.append(cumulative[-1] + frequency)
        self._cumulative = cumulative


class _BitWriter:
    def __init__(self) -> None:
        self._output = bytearray()
        self._current_byte = 0
        self._bits_filled = 0

    def write(self, bit: int) -> None:
        if bit not in (0, 1):
            raise ValueError(f"Arithmetic output bit must be 0 or 1, got {bit}.")
        self._current_byte = (self._current_byte << 1) | bit
        self._bits_filled += 1
        if self._bits_filled == 8:
            self._output.append(self._current_byte)
            self._current_byte = 0
            self._bits_filled = 0

    def finish(self) -> bytes:
        while self._bits_filled:
            self.write(0)
        return bytes(self._output)


class _BitReader:
    def __init__(self, payload: bytes) -> None:
        self._payload = payload
        self._byte_index = 0
        self._current_byte = 0
        self._bits_remaining = 0
        self._eof = False

    def read(self) -> int:
        if self._eof:
            return -1
        if self._bits_remaining == 0:
            if self._byte_index == len(self._payload):
                self._eof = True
                return -1
            self._current_byte = self._payload[self._byte_index]
            self._byte_index += 1
            self._bits_remaining = 8
        self._bits_remaining -= 1
        return (self._current_byte >> self._bits_remaining) & 1


class _ArithmeticCoder:
    _STATE_SIZE = 32
    _MAX_RANGE = 1 << _STATE_SIZE
    _MIN_RANGE = (_MAX_RANGE >> 2) + 2
    _MAX_TOTAL = _MIN_RANGE
    _MASK = _MAX_RANGE - 1
    _TOP_MASK = _MAX_RANGE >> 1
    _SECOND_MASK = _TOP_MASK >> 1

    def __init__(self) -> None:
        self.low = 0
        self.high = self._MASK

    def _update(self, frequencies: SimpleFrequencyTable, symbol: int) -> None:
        total = frequencies.get_total()
        if total > self._MAX_TOTAL:
            raise ValueError("Arithmetic frequency total exceeds reference limit.")
        symbol_low = frequencies.get_low(symbol)
        symbol_high = frequencies.get_high(symbol)
        if symbol_low == symbol_high:
            raise ValueError("Cannot code a zero-frequency arithmetic symbol.")
        old_low = self.low
        value_range = self.high - old_low + 1
        self.low = old_low + symbol_low * value_range // total
        self.high = old_low + symbol_high * value_range // total - 1
        while ((self.low ^ self.high) & self._TOP_MASK) == 0:
            self._shift()
            self.low = (self.low << 1) & self._MASK
            self.high = ((self.high << 1) & self._MASK) | 1
        while (self.low & ~self.high & self._SECOND_MASK) != 0:
            self._underflow()
            self.low = (self.low << 1) & (self._MASK >> 1)
            self.high = ((self.high << 1) & (self._MASK >> 1)) | self._TOP_MASK | 1

    def _shift(self) -> None:
        raise NotImplementedError

    def _underflow(self) -> None:
        raise NotImplementedError


class ArithmeticEncoder(_ArithmeticCoder):
    def __init__(self) -> None:
        super().__init__()
        self._output = _BitWriter()
        self._underflow_bits = 0

    def write(self, frequencies: SimpleFrequencyTable, symbol: int) -> None:
        self._update(frequencies, symbol)

    def finish(self) -> bytes:
        self._output.write(1)
        return self._output.finish()

    def _shift(self) -> None:
        bit = self.low >> (self._STATE_SIZE - 1)
        self._output.write(bit)
        for _ in range(self._underflow_bits):
            self._output.write(bit ^ 1)
        self._underflow_bits = 0

    def _underflow(self) -> None:
        self._underflow_bits += 1


class ArithmeticDecoder(_ArithmeticCoder):
    def __init__(self, payload: bytes) -> None:
        super().__init__()
        self._input = _BitReader(payload)
        self.code = 0
        for _ in range(self._STATE_SIZE):
            self.code = (self.code << 1) | self._read_code_bit()

    def read(self, frequencies: SimpleFrequencyTable) -> int:
        total = frequencies.get_total()
        if total > self._MAX_TOTAL:
            raise ValueError("Arithmetic frequency total exceeds reference limit.")
        value_range = self.high - self.low + 1
        offset = self.code - self.low
        value = ((offset + 1) * total - 1) // value_range
        start = 0
        end = frequencies.get_symbol_limit()
        while end - start > 1:
            middle = (start + end) >> 1
            if frequencies.get_low(middle) > value:
                end = middle
            else:
                start = middle
        self._update(frequencies, start)
        return start

    def _shift(self) -> None:
        self.code = ((self.code << 1) & self._MASK) | self._read_code_bit()

    def _underflow(self) -> None:
        self.code = (
            (self.code & self._TOP_MASK)
            | ((self.code << 1) & (self._MASK >> 1))
            | self._read_code_bit()
        )

    def _read_code_bit(self) -> int:
        bit = self._input.read()
        return 0 if bit == -1 else bit
