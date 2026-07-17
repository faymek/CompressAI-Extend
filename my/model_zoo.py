"""Small, declarative helpers for standard CompressAI-Extend checkpoints.

The runtime intentionally accepts only checkpoints already converted to the
current CompressAI state-dict layout. Raw third-party checkpoints belong to
the one-time preparation workflow in my.prepare_checkpoint.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.util

from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path
from typing import Any

import torch
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
STANDARD_CHECKPOINT_FORMAT = "compressai-extend/v1"


def resolve_project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def _merge_config(base: Mapping[str, Any], overlay: Mapping[str, Any]) -> dict[str, Any]:
    """Deep-merge two YAML mappings without mutating either input."""
    merged = deepcopy(dict(base))
    for key, value in overlay.items():
        existing = merged.get(key)
        if isinstance(existing, Mapping) and isinstance(value, Mapping):
            merged[key] = _merge_config(existing, value)
        else:
            merged[key] = deepcopy(value)
    return merged


def _default_config_path(default: Mapping[str, Any], current_path: Path) -> Path:
    if len(default) != 1:
        raise TypeError(
            "Each defaults entry must select exactly one config group, for example "
            "'- /model: tcm-small'."
        )
    group, name = next(iter(default.items()))
    if not isinstance(group, str) or not isinstance(name, str) or not name:
        raise TypeError("A config-group default must map a string group to a string name.")

    group_path = Path(group.lstrip("/"))
    base_dir = PROJECT_ROOT / "conf" if group.startswith("/") else current_path.parent
    selected = base_dir / group_path / name
    return selected if selected.suffix else selected.with_suffix(".yaml")


def _load_config_file(config_path: Path, stack: tuple[Path, ...]) -> dict[str, Any]:
    config_path = config_path.resolve()
    if config_path in stack:
        chain = " -> ".join(str(path) for path in (*stack, config_path))
        raise RuntimeError(f"Configuration defaults contain a cycle: {chain}")
    if not config_path.is_file():
        raise FileNotFoundError(f"Configuration file does not exist: {config_path}")

    with config_path.open("r", encoding="utf-8") as handle:
        raw_config = yaml.safe_load(handle)
    if raw_config is None:
        raw_config = {}
    if not isinstance(raw_config, Mapping):
        raise TypeError(f"Expected a YAML mapping in {config_path}")

    raw_config = dict(raw_config)
    defaults = raw_config.pop("defaults", [])
    if not isinstance(defaults, list):
        raise TypeError(f"'defaults' must be a YAML list in {config_path}")

    result: dict[str, Any] = {}
    loaded_self = False
    for entry in defaults:
        if entry == "_self_":
            result = _merge_config(result, raw_config)
            loaded_self = True
            continue
        if not isinstance(entry, Mapping):
            raise TypeError(
                f"Unsupported defaults entry {entry!r} in {config_path}; expected "
                "'_self_' or a config-group mapping."
            )
        selected_path = _default_config_path(entry, config_path)
        result = _merge_config(result, _load_config_file(selected_path, (*stack, config_path)))

    # Match Hydra's usual defaults behavior when _self_ is omitted.
    if not loaded_self:
        result = _merge_config(result, raw_config)
    return result


def load_config(path: str | Path) -> dict[str, Any]:
    config_path = resolve_project_path(path)
    return _load_config_file(config_path, ())


def resolve_symbol(spec: str) -> Any:
    # CoFAI model configs use a fully qualified class name.  Retain support
    # for the older module:symbol spelling so existing local configurations do
    # not break during the schema migration.
    module_name, separator, symbol_name = spec.partition(":")
    if not separator:
        module_name, separator, symbol_name = spec.rpartition(".")
    if not separator or not module_name or not symbol_name:
        raise ValueError(
            "Expected a fully-qualified model class such as "
            f"'compressai.models.tcm.TCM', received {spec!r}"
        )
    module = importlib.import_module(module_name)
    return getattr(module, symbol_name)


def model_definition(config: Mapping[str, Any]) -> dict[str, Any]:
    """Return the model declaration exactly as written in its YAML file.

    A resolved plan represents one concrete architecture-and-weights pair.
    Like CoFAI's model configs, ``model.type`` is the fully-qualified class and
    all remaining keys are passed directly to that class constructor. There is
    no factory or second parameter namespace to resolve at runtime.
    """
    model_cfg = config.get("model")
    if not isinstance(model_cfg, Mapping):
        raise KeyError("Model YAML requires a top-level 'model' mapping.")

    definition = dict(model_cfg)
    model_type = definition.get("type")
    if not isinstance(model_type, str) or not model_type:
        raise KeyError(
            "Model YAML requires model.type as a fully-qualified class name."
        )
    return definition


def instantiate_model(config: Mapping[str, Any]) -> torch.nn.Module:
    definition = model_definition(config)
    model_type = str(definition.pop("type"))
    model_class = resolve_symbol(model_type)
    model = model_class(**definition)
    if not isinstance(model, torch.nn.Module):
        raise TypeError(f"model.type did not construct a torch module: {model_type!r}")
    return model


def load_file_symbol(path: str | Path, symbol_name: str) -> Any:
    source_path = resolve_project_path(path)
    module_name = f"_caext_converter_{source_path.stem}"
    spec = importlib.util.spec_from_file_location(module_name, source_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not import converter module from {source_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, symbol_name)


def extract_state_dict(
    checkpoint: Any,
    state_dict_key: str | None = "state_dict",
) -> dict[str, torch.Tensor]:
    candidate = checkpoint
    if state_dict_key and isinstance(checkpoint, Mapping) and state_dict_key in checkpoint:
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
    return dict(candidate)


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
    load_cfg = config.get("load")
    if not isinstance(load_cfg, Mapping):
        raise KeyError("Model YAML requires top-level 'model' and 'load' mappings.")

    checkpoint_path = resolve_project_path(str(load_cfg["path"]))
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
    return model.eval()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
