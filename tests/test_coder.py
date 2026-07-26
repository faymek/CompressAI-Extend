# Copyright (c) 2021-2025, InterDigital Communications, Inc
# All rights reserved.

# Redistribution and use in source and binary forms, with or without
# modification, are permitted (subject to the limitations in the disclaimer
# below) provided that the following conditions are met:

# * Redistributions of source code must retain the above copyright notice,
#   this list of conditions and the following disclaimer.
# * Redistributions in binary form must reproduce the above copyright notice,
#   this list of conditions and the following disclaimer in the documentation
#   and/or other materials provided with the distribution.
# * Neither the name of InterDigital Communications, Inc nor the names of its
#   contributors may be used to endorse or promote products derived from this
#   software without specific prior written permission.

# NO EXPRESS OR IMPLIED LICENSES TO ANY PARTY'S PATENT RIGHTS ARE GRANTED BY
# THIS LICENSE. THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND
# CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT
# NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A
# PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR
# CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
# EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
# PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS;
# OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY,
# WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR
# OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF
# ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

import numpy as np
import pytest

import compressai

from compressai.ans import BufferedRansEncoder, RansDecoder


def test_get_entropy_coder():
    assert compressai.get_entropy_coder() == "ans"


def test_available_entropy_coders():
    rv = compressai.available_entropy_coders()

    assert isinstance(rv, list)
    assert "ans" in rv


def test_set_entropy_coder():
    compressai.set_entropy_coder("ans")

    with pytest.raises(ValueError):
        compressai.set_entropy_coder("cabac")


@pytest.mark.skipif(
    not hasattr(BufferedRansEncoder, "encode_with_indexes_array"),
    reason="rANS extension has not been rebuilt with the dynamic-CDF array API",
)
def test_rans_dynamic_cdf_array_matches_list_api():
    cdf = np.array(
        [
            [0, 8192, 32768, 65535, 65536],
            [0, 4096, 32768, 61440, 65536],
            [0, 16384, 49152, 65535, 65536],
        ],
        dtype=np.int32,
    )
    symbols = [-2, -1, 0, 1, 2, -1, 1, 0, 9]
    indexes = [0, 1, 2, 0, 1, 2, 0, 1, 2]
    lengths = [cdf.shape[1]] * len(cdf)
    offsets = [-1] * len(cdf)

    list_encoder = BufferedRansEncoder()
    list_encoder.encode_with_indexes(symbols, indexes, cdf.tolist(), lengths, offsets)
    expected_stream = list_encoder.flush()

    array_encoder = BufferedRansEncoder()
    array_encoder.encode_with_indexes_array(symbols, indexes, cdf, lengths, offsets)
    actual_stream = array_encoder.flush()
    assert actual_stream == expected_stream

    decoder = RansDecoder()
    decoder.set_stream(actual_stream)
    assert decoder.decode_stream_array(indexes, cdf, lengths, offsets) == symbols
