"""Convert released CompressAI Cheng2020-attention checkpoints."""

from __future__ import annotations

from collections.abc import Mapping

import torch


def _rename_key(key: str) -> str:
    if key.startswith("module."):
        key = key[7:]
    if ".downsample." in key:
        key = key.replace(".downsample.", ".skip.")

    prefix = "entropy_bottleneck."
    if key.startswith(prefix):
        for old, new in (
            ("_biases.", "_bias"),
            ("_matrices.", "_matrix"),
            ("_factors.", "_factor"),
        ):
            qualified = prefix + old
            if key.startswith(qualified):
                return prefix + new + key.removeprefix(qualified)
    return key


def convert_cheng2020_attn_state_dict(
    state_dict: Mapping[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Return a copy using the current Cheng2020-attention state layout."""
    return {_rename_key(key): value for key, value in state_dict.items()}
