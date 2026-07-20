"""Convert Vincent Chandelier's released ELIC checkpoints to current keys."""

from __future__ import annotations

from collections.abc import Mapping

import torch


_GAUSSIAN_PREFIX = "gaussian_conditional."


def _rename_key(key: str) -> str:
    if key.startswith("module."):
        key = key[7:]
    if key.startswith("entropy_bottleneck."):
        return "latent_codec.z." + key
    if key.startswith("h_a.") or key.startswith("h_s."):
        return "latent_codec." + key
    if key.startswith("cc_transforms."):
        _, index, suffix = key.split(".", 2)
        return f"latent_codec.y.channel_context.y{int(index) + 1}.{suffix}"
    if key.startswith("ParamAggregation."):
        _, index, suffix = key.split(".", 2)
        return f"latent_codec.y.latent_codec.y{index}.entropy_parameters.{suffix}"
    if key.startswith("context_prediction."):
        _, index, suffix = key.split(".", 2)
        return f"latent_codec.y.latent_codec.y{index}.context_prediction.{suffix}"
    return key


def convert_elic_chandelier_state_dict(
    state_dict: Mapping[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Map the six-point Chandelier release to ``Elic2022Chandelier``.

    The release uses one shared ``GaussianConditional``.  Current CompressAI
    represents the same tables inside each of the five checkerboard group
    codecs, so those deterministic buffers are copied to every group.
    """

    converted = {
        _rename_key(key): value
        for key, value in state_dict.items()
        if not key.removeprefix("module.").startswith(_GAUSSIAN_PREFIX)
    }
    for key, value in state_dict.items():
        normalized = key.removeprefix("module.")
        if not normalized.startswith(_GAUSSIAN_PREFIX):
            continue
        suffix = normalized.removeprefix(_GAUSSIAN_PREFIX)
        for index in range(5):
            converted[
                f"latent_codec.y.latent_codec.y{index}.y."
                f"gaussian_conditional.{suffix}"
            ] = value
    return converted
