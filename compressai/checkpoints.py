"""Strict loading of local standard checkpoints and tensor state dictionaries."""

from __future__ import annotations

import hashlib

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch

from compressai.model_config import (
    configure_model_runtime,
    instantiate_model,
    model_definition,
    require_executable_plan,
    resolve_project_path,
)

STANDARD_CHECKPOINT_FORMAT = "compressai-extend/v1"


def extract_state_dict(
    checkpoint: Any,
    state_dict_key: str | None = "state_dict",
) -> dict[str, torch.Tensor]:
    candidate = checkpoint
    if (
        state_dict_key
        and isinstance(checkpoint, Mapping)
        and state_dict_key in checkpoint
    ):
        candidate = checkpoint[state_dict_key]
    if not isinstance(candidate, Mapping):
        raise TypeError(
            "Checkpoint does not contain a mapping state dict "
            f"(requested key: {state_dict_key!r})."
        )
    if not all(isinstance(key, str) for key in candidate):
        raise TypeError("State-dict keys must be strings.")
    if not all(isinstance(value, torch.Tensor) for value in candidate.values()):
        raise TypeError("State dict must contain tensors only.")
    return candidate


def load_model_state_dict(
    model: torch.nn.Module,
    state_dict: Mapping[str, torch.Tensor],
    *,
    strict: bool,
    allowed_missing_suffixes: tuple[str, ...] = (),
) -> None:
    """Load a state dict with explicit, auditable strictness.

    A conversion step may omit deterministic buffers that a constructor
    regenerates, such as relative_position_index. Those are the only
    allowable exceptions, declared by suffix in the preparation YAML. Runtime
    standard checkpoints use an empty allowance and are fully strict.
    """
    incompatible = model.load_state_dict(state_dict, strict=False)
    missing = list(incompatible.missing_keys)
    unexpected = list(incompatible.unexpected_keys)
    allowed_missing = [
        key
        for key in missing
        if any(key.endswith(suffix) for suffix in allowed_missing_suffixes)
    ]
    disallowed_missing = sorted(set(missing) - set(allowed_missing))
    if unexpected or (strict and disallowed_missing):
        raise RuntimeError(
            "Checkpoint is incompatible with the YAML-defined model: "
            f"missing={disallowed_missing}, unexpected={sorted(unexpected)}."
        )


def validate_standard_checkpoint(
    checkpoint: Any,
    config: Mapping[str, Any],
) -> None:
    if not isinstance(checkpoint, Mapping):
        raise TypeError("Standard checkpoint must be a mapping.")
    if checkpoint.get("format") != STANDARD_CHECKPOINT_FORMAT:
        raise RuntimeError(
            "Checkpoint is not a supported CompressAI-Extend standard artifact: "
            f"expected format={STANDARD_CHECKPOINT_FORMAT!r}, "
            f"received={checkpoint.get('format')!r}."
        )

    metadata = checkpoint.get("meta")
    if not isinstance(metadata, Mapping):
        raise RuntimeError("Standard checkpoint is missing its 'meta' mapping.")
    for field in ("id", "run_id"):
        expected = config.get(field)
        if expected is None:
            continue
        actual = metadata.get("model_id" if field == "id" else field)
        if actual != expected:
            raise RuntimeError(
                "Standard checkpoint identity does not match the model YAML: "
                f"{field} expected={expected!r}, received={actual!r}."
            )
    expected_model = model_definition(config)
    if metadata.get("model") != expected_model:
        raise RuntimeError(
            "Standard checkpoint model definition does not match the YAML: "
            f"expected={expected_model!r}, received={metadata.get('model')!r}."
        )


def load_standard_model(
    config: Mapping[str, Any],
    *,
    map_location: str | torch.device = "cpu",
) -> torch.nn.Module:
    require_executable_plan(config)
    load_cfg = config.get("load")
    if not isinstance(load_cfg, Mapping):
        raise KeyError("Model YAML requires top-level 'model' and 'load' mappings.")

    checkpoint_path = resolve_project_path(str(load_cfg["path"]))
    if not checkpoint_path.is_file() and bool(
        load_cfg.get("prepare_pretrained", False)
    ):
        if not isinstance(config.get("prepare"), Mapping):
            raise FileNotFoundError(
                "Standard checkpoint is missing and this multi-run label has no "
                f"prepare recipe: {checkpoint_path}"
            )
        from argparse import Namespace

        from tools.checkpoints.prepare import prepare_config

        prepare_config(
            dict(config),
            Namespace(
                device=str(load_cfg.get("prepare_device", "auto")),
                skip_smoke=bool(load_cfg.get("skip_prepare_smoke", False)),
                force=False,
                multi_run=False,
            ),
        )
    checkpoint = torch.load(
        checkpoint_path,
        map_location=map_location,
        weights_only=bool(load_cfg.get("weights_only", True)),
    )
    validate_standard_checkpoint(checkpoint, config)
    state_dict = extract_state_dict(checkpoint, load_cfg.get("state_dict_key"))

    model = instantiate_model(config)
    load_model_state_dict(
        model,
        state_dict,
        strict=bool(load_cfg.get("strict", True)),
    )
    configure_model_runtime(model, config)
    return model.eval()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_release_model(
    checkpoint_path: str | Path,
    entry: Mapping[str, Any],
    *,
    operating_point: str | None = None,
    device: str | torch.device = "cpu",
) -> torch.nn.Module:
    """Load a published tensor-only checkpoint using its manifest entry."""
    from compressai.model_config import resolve_symbol
    from compressai.registry import MODELS

    recipes = entry.get("loading", [])
    if not recipes:
        raise ValueError("This checkpoint has no published loading recipe")
    candidates = [
        r for r in recipes if operating_point is None or r["label"] == operating_point
    ]
    if not candidates:
        raise ValueError(
            f"Unknown operating point {operating_point!r}; choose from {[r['label'] for r in recipes]}"
        )
    recipe = candidates[0]
    model_type = recipe.get("model", {}).get("type", "")
    if not isinstance(model_type, str) or not model_type.startswith(
        "compressai.models."
    ):
        raise ValueError("Hub recipes must reference an installed CompressAI model")
    legacy_types = {
        "compressai.models.efficient_pic.EfficientPICLegacy",
        "compressai.models.iwave.IWaveMSE",
    }
    if (
        resolve_symbol(model_type) not in MODELS.values()
        and model_type not in legacy_types
    ):
        raise ValueError("Hub recipe references an unregistered model")
    checkpoint_path = Path(checkpoint_path)
    if checkpoint_path.stat().st_size != entry["bytes"]:
        raise ValueError("Downloaded checkpoint size does not match its manifest")
    state = extract_state_dict(
        torch.load(checkpoint_path, map_location="cpu", weights_only=True), None
    )
    model = instantiate_model({"model": recipe["model"]})
    load_model_state_dict(model, state, strict=True)
    if recipe.get("runtime"):
        configure_model_runtime(model, {"point": {"runtime": recipe["runtime"]}})
    return model.to(device).eval()


def load_evaluation_model(
    config: Mapping[str, Any],
    *,
    source: str | None = None,
    revision: str | None = None,
    cache_dir: str | Path | None = None,
    local_files_only: bool = False,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Resolve a card's published weights, or explicitly select local preparation artifacts."""
    require_executable_plan(config)
    load = config.get("load", {})
    hub = load.get("hub")
    if source == "local" or (source is None and hub is None):
        model = load_standard_model(config)
        path = resolve_project_path(load["path"])
        return model, {
            "source": "local",
            "path": str(path.resolve()),
        }
    if (
        not isinstance(hub, Mapping)
        or not hub.get("repo_id")
        or not hub.get("filename")
    ):
        raise ValueError("This model-card point has no published Hub checkpoint")
    from compressai.hub import _load_pretrained

    label = hub.get(
        "operating_point",
        (config.get("point") or {}).get("label", config.get("run_id", "default")),
    )
    return _load_pretrained(
        hub["repo_id"],
        hub["filename"],
        operating_point=label,
        revision=revision or hub.get("revision"),
        cache_dir=cache_dir,
        local_files_only=local_files_only,
        snapshot_dir=source if source not in (None, "hub") else None,
        expected_config=config,
    )


def add_weight_arguments(parser) -> None:
    """Shared weight-resolution options for both evaluation commands."""
    parser.add_argument(
        "--weights",
        help="hub (default for published cards), local preparation artifacts, or a local Hub snapshot directory",
    )
    parser.add_argument("--revision", help="Pin the Hugging Face weights commit or tag")
    parser.add_argument("--cache-dir", type=Path, help="Hugging Face cache directory")
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Use cached files without network access",
    )


def evaluation_weight_options(args) -> dict[str, Any]:
    return {
        "source": getattr(args, "weights", None),
        "revision": getattr(args, "revision", None),
        "cache_dir": getattr(args, "cache_dir", None),
        "local_files_only": getattr(args, "local_files_only", False),
    }
