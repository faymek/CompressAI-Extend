"""Normalize official HPCM Base checkpoints for strict CompressAI loading."""

from __future__ import annotations

from typing import Dict

import torch

from torch import Tensor


def convert_upstream_hpcm_base_state_dict(
    state_dict: Dict[str, Tensor],
) -> Dict[str, Tensor]:
    """Register the release's ten constant progressive fusion scales.

    The Base checkpoint predates upstream commit ``bfd3514``: these tensors
    were plain Python-list Parameters fixed at one and therefore absent from
    the state dict. The later DataParallel fix registered the same values.
    Standard artifacts materialize them so runtime loading can remain strict.
    """

    converted = dict(state_dict)
    reference = next(iter(state_dict.values()))
    for index in range(10):
        converted.setdefault(
            f"adaptive_params_list.{index}",
            torch.ones((1, 960, 1, 1), dtype=reference.dtype),
        )
    return converted
