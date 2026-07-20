"""Convert the released GLIC state layout to shared native AuxT blocks.

The author checkpoints name the projection module ``OLP`` and serialize their
custom PyWavelets convolution kernels. GLIC now uses CompressAI's shared
``WLS`` / ``iWLS`` blocks backed by ``pytorch_wavelets``. The projection
weights transfer byte-for-byte under the conventional lowercase ``olp`` name;
the native DWT/IDWT filter buffers are deterministic constructor state and are
materialized during checkpoint preparation.
"""

from __future__ import annotations

from typing import Dict

from torch import Tensor


_DWT_FILTER_NAMES = frozenset({"w_ll", "w_lh", "w_hl", "w_hh"})


def _is_replaced_wavelet_buffer(key: str) -> bool:
    leaf = key.rsplit(".", 1)[-1]
    return (
        key.startswith("g_a.AuxT_enc.") and ".dwt." in key and leaf in _DWT_FILTER_NAMES
    ) or (key.startswith("g_s.AuxT_dec.") and ".idwt." in key and leaf == "filters")


def convert_glic_state_dict(state_dict: Dict[str, Tensor]) -> Dict[str, Tensor]:
    """Map an author GLIC raw state dict onto native shared AuxT naming."""
    converted: Dict[str, Tensor] = {}
    for key, value in state_dict.items():
        if _is_replaced_wavelet_buffer(key):
            continue
        converted_key = key.replace(".OLP.", ".olp.")
        if converted_key in converted:
            raise KeyError(f"GLIC converter produced duplicate key: {converted_key}")
        converted[converted_key] = value
    return converted
