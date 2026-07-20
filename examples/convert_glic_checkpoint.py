"""Normalize official GLIC checkpoints for strict CompressAI-Extend loading."""

from __future__ import annotations

from collections.abc import Mapping

from torch import Tensor


def normalize_glic_key(key: str) -> str:
    """Apply the explicit author-release compatibility renames."""
    if key.startswith("module."):
        key = key.removeprefix("module.")
    if "entropy_bottleneck" in key:
        key = key.replace("entropy_bottleneck.matrices.", "entropy_bottleneck._matrix")
        key = key.replace("entropy_bottleneck.biases.", "entropy_bottleneck._bias")
        key = key.replace("entropy_bottleneck.factors.", "entropy_bottleneck._factor")
    return key


def convert_glic_state_dict(state_dict: Mapping[str, Tensor]) -> dict[str, Tensor]:
    """Return a collision-free state dict in the current GLIC key layout."""
    converted: dict[str, Tensor] = {}
    for raw_key, value in state_dict.items():
        key = normalize_glic_key(raw_key)
        if key in converted:
            raise KeyError(f"GLIC conversion maps multiple tensors to {key!r}.")
        converted[key] = value
    return converted
