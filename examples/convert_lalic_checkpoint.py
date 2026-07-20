"""Normalize official LALIC checkpoints for strict CompressAI-Extend loading."""

from __future__ import annotations

from collections.abc import Mapping

from torch import Tensor


def normalize_lalic_key(key: str) -> str:
    """Apply the explicit compatibility renames used by the author evaluator."""
    if key.startswith("module."):
        key = key.removeprefix("module.")
    if ".downsample." in key:
        key = key.replace(".downsample.", ".skip.")
    if "entropy_bottleneck" in key:
        key = key.replace("entropy_bottleneck.matrices.", "entropy_bottleneck._matrix")
        key = key.replace("entropy_bottleneck.biases.", "entropy_bottleneck._bias")
        key = key.replace("entropy_bottleneck.factors.", "entropy_bottleneck._factor")
    return key


def convert_lalic_state_dict(state_dict: Mapping[str, Tensor]) -> dict[str, Tensor]:
    """Return a collision-free state dict in the current LALIC key layout."""
    converted: dict[str, Tensor] = {}
    for raw_key, value in state_dict.items():
        key = normalize_lalic_key(raw_key)
        if key in converted:
            raise KeyError(f"LALIC conversion maps multiple tensors to {key!r}.")
        converted[key] = value
    return converted
