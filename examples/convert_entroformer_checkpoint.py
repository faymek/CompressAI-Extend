"""Flatten an explicitly authorized Entroformer author-module checkpoint.

The public MSE files are Python-pickle envelopes containing seven serialized
``nn.Module`` objects. They must only be loaded in the separately pinned
author-source environment after an explicit user authorization. This converter
does not load pickle data itself: it receives that already-restored mapping and
emits the tensor-only state layout consumed by :class:`Entroformer`.
"""

from __future__ import annotations

from collections.abc import Mapping

import torch


_MODULE_KEYS = ("encode", "decode", "cit_he", "cit_hd", "prob", "cit_ar", "cit_pn")


def convert_entroformer_author_modules(
    checkpoint: object,
) -> dict[str, torch.Tensor]:
    """Extract a strict, tensor-only Entroformer state dict from seven modules.

    ``checkpoint`` is intentionally typed as ``object`` because the pickled
    source uses author-defined module classes. The function validates the
    required mapping/module contract without importing those classes into the
    target runtime.
    """

    if not isinstance(checkpoint, Mapping):
        raise TypeError("Entroformer author checkpoint must be a mapping.")
    received = tuple(str(key) for key in checkpoint)
    if set(received) != set(_MODULE_KEYS):
        raise KeyError(
            "Unexpected Entroformer author checkpoint keys: "
            f"expected={list(_MODULE_KEYS)}, received={list(received)}."
        )

    converted: dict[str, torch.Tensor] = {}
    for module_name in _MODULE_KEYS:
        module = checkpoint[module_name]
        if not isinstance(module, torch.nn.Module):
            raise TypeError(
                f"Entroformer checkpoint entry {module_name!r} is not an nn.Module."
            )
        for key, value in module.state_dict().items():
            if not isinstance(value, torch.Tensor):
                raise TypeError(
                    f"Entroformer module state {module_name}.{key} is not a tensor."
                )
            target_key = f"{module_name}.{key}"
            if target_key in converted:
                raise KeyError(f"Duplicate Entroformer target state key: {target_key}")
            converted[target_key] = value.detach().cpu()
    return converted


def validate_entroformer_tensor_export(
    state_dict: Mapping[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Validate the safe tensor-only export consumed by normal preparation.

    The ordinary model-card path deliberately receives this already-sanitized
    mapping with ``weights_only=True``. It must never accept the original
    author-module pickle as a normal preparation input.
    """

    if not state_dict:
        raise ValueError("Entroformer tensor export may not be empty.")
    if not all(
        isinstance(key, str) and isinstance(value, torch.Tensor)
        for key, value in state_dict.items()
    ):
        raise TypeError(
            "Entroformer tensor export must contain only string tensor entries."
        )
    prefixes = {key.split(".", 1)[0] for key in state_dict}
    if prefixes != set(_MODULE_KEYS):
        raise KeyError(
            "Entroformer tensor export has unexpected module prefixes: "
            f"expected={list(_MODULE_KEYS)}, received={sorted(prefixes)}."
        )
    if len(state_dict) != 180:
        raise ValueError(
            "Entroformer tensor export must contain the released 180 tensor keys, "
            f"received {len(state_dict)}."
        )
    return dict(state_dict)
