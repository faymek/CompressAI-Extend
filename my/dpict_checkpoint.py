"""Assemble the three official DPICT snapshots into one runtime state dict."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping

import torch


def combine_dpict_state_dicts(
    main_state_dict: Mapping[str, torch.Tensor],
    additional_state_dicts: Mapping[str, Mapping[str, torch.Tensor]],
) -> OrderedDict[str, torch.Tensor]:
    """Prefix three independently released snapshots for :class:`DPICT`.

    DPICT's main codec and its two optional post-processing networks are
    published as separate checkpoints.  Their internal state-dict keys already
    match the compatible target modules, so this converter only establishes the
    top-level ownership boundary; it intentionally does not rename, reshape, or
    synthesize any parameter.
    """

    expected = {"post2", "post3"}
    received = set(additional_state_dicts)
    if received != expected:
        raise KeyError(
            "DPICT requires exactly the 'post2' and 'post3' additional sources; "
            f"received {sorted(received)}."
        )

    combined: OrderedDict[str, torch.Tensor] = OrderedDict()
    for prefix, state_dict in (
        ("main", main_state_dict),
        ("post2", additional_state_dicts["post2"]),
        ("post3", additional_state_dicts["post3"]),
    ):
        if not state_dict:
            raise ValueError(f"DPICT source state dict is empty: {prefix}")
        for key, value in state_dict.items():
            if not isinstance(key, str) or not isinstance(value, torch.Tensor):
                raise TypeError(f"Invalid DPICT {prefix} state-dict entry: {key!r}")
            combined[f"{prefix}.{key}"] = value
    return combined
