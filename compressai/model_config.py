"""Model-card configuration, construction and operating-point selection."""

from __future__ import annotations

import importlib
import importlib.util

from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path
from typing import Any

import torch

_SOURCE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = _SOURCE_ROOT if (_SOURCE_ROOT / "conf").is_dir() else Path.cwd()
NON_EXECUTABLE_PLAN_STATUSES = frozenset(
    {"unavailable", "waiting-author-assets", "waiting-weight"}
)


def require_executable_plan(config: Mapping[str, Any]) -> None:
    """Reject inventory-only cards before checkpoint preparation or loading."""
    status = config.get("status")
    if status not in NON_EXECUTABLE_PLAN_STATUSES:
        return

    card = config.get("card", {})
    reason = None
    if isinstance(card, Mapping):
        reason = card.get("unavailable_reason")
        for key in ("checkpoint", "author_assets"):
            section = card.get(key)
            if reason is None and isinstance(section, Mapping):
                reason = section.get("reason")
    suffix = f" Reason: {reason}" if isinstance(reason, str) and reason else ""
    raise RuntimeError(
        f"Model card {config.get('id', '<unknown>')!r} is not executable "
        f"(status={status!r}).{suffix}"
    )


def resolve_project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def _merge_config(
    base: Mapping[str, Any], overlay: Mapping[str, Any]
) -> dict[str, Any]:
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
            "'- /model: model-name'."
        )
    group, name = next(iter(default.items()))
    if not isinstance(group, str) or not isinstance(name, str) or not name:
        raise TypeError(
            "A config-group default must map a string group to a string name."
        )

    group_path = Path(group.lstrip("/"))
    base_dir = PROJECT_ROOT / "conf" if group.startswith("/") else current_path.parent
    selected = base_dir / group_path / name
    return selected if selected.suffix else selected.with_suffix(".yaml")


def _load_config_file(config_path: Path, stack: tuple[Path, ...]) -> dict[str, Any]:
    import yaml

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
        result = _merge_config(
            result, _load_config_file(selected_path, (*stack, config_path))
        )

    # Match Hydra's usual defaults behavior when _self_ is omitted.
    if not loaded_self:
        result = _merge_config(result, raw_config)
    return result


def load_config(path: str | Path) -> dict[str, Any]:
    config_path = resolve_project_path(path)
    config = _load_config_file(config_path, ())
    load_cfg = config.get("load")
    raw_multi_run = config.get("multi_run")
    if not (
        isinstance(load_cfg, Mapping)
        and "default" in load_cfg
        and isinstance(raw_multi_run, Mapping)
    ):
        return config
    default = load_cfg["default"]
    if default not in raw_multi_run:
        raise KeyError(f"load.default does not exist in multi_run: {default!r}")
    return _materialize_pretrained_point(
        config,
        str(default),
        raw_multi_run[default],
        keep_control=True,
    )


def _materialize_pretrained_point(
    config: Mapping[str, Any],
    label: str,
    point: Any,
    *,
    keep_control: bool,
) -> dict[str, Any]:
    if not isinstance(point, Mapping):
        raise TypeError(f"multi_run[{label!r}] must be a mapping.")
    load_cfg = config.get("load")
    if not isinstance(load_cfg, Mapping):
        raise KeyError("A pretrained multi-run plan requires a load mapping.")
    standard = point.get("standard")
    if isinstance(standard, Mapping):
        standard_path = standard.get("path")
    else:
        standard_path = standard
    if not isinstance(standard_path, str) or not standard_path:
        raise KeyError(f"multi_run[{label!r}] requires a standard checkpoint path.")

    prepare_catalog = config.get("_prepare_catalog", config.get("prepare"))
    if prepare_catalog is None:
        prepare_catalog = {}
    if not isinstance(prepare_catalog, Mapping):
        raise TypeError("prepare must be a mapping when provided.")
    selected_prepare = prepare_catalog.get(label)
    if selected_prepare is not None:
        if not isinstance(selected_prepare, Mapping):
            raise TypeError(f"prepare[{label!r}] must be a mapping.")
        prepare_defaults = prepare_catalog.get("_defaults", {})
        if not isinstance(prepare_defaults, Mapping):
            raise TypeError("prepare._defaults must be a mapping when provided.")
        selected_prepare = _merge_config(prepare_defaults, selected_prepare)
        source = selected_prepare.get("source")
        if not isinstance(source, Mapping):
            raise KeyError(f"prepare[{label!r}] requires a source mapping.")
        source = deepcopy(dict(source))
        source.setdefault("state_dict_key", "state_dict")
        source.setdefault("weights_only", True)

        converter = selected_prepare.get("converter")
        if converter is not None and not isinstance(converter, Mapping):
            raise TypeError("prepare.converter must be a mapping when provided.")
        if converter is not None:
            converter = deepcopy(dict(converter))
        prepare_load = selected_prepare.get("load", {})
        if not isinstance(prepare_load, Mapping):
            raise TypeError("prepare load must be a mapping when provided.")
        prepare_load = deepcopy(dict(prepare_load))
        prepare_load.setdefault("strict", True)
        allowed_missing = prepare_load.setdefault("allowed_missing_suffixes", [])
        if not isinstance(allowed_missing, list) or not all(
            isinstance(value, str) for value in allowed_missing
        ):
            raise TypeError("allowed_missing_suffixes must be a list of strings.")
        update = selected_prepare.get("update", {})
        if not isinstance(update, Mapping):
            raise TypeError("prepare update must be a mapping when provided.")
        update = deepcopy(dict(update))
        update.setdefault("force", True)
        eval_cfg = config.get("eval", {})
        if not isinstance(eval_cfg, Mapping):
            raise TypeError("eval must be a mapping.")
        smoke = selected_prepare.get("smoke", {})
        if not isinstance(smoke, Mapping):
            raise TypeError("prepare smoke must be a mapping when provided.")
        smoke = deepcopy(dict(smoke))
        smoke.setdefault(
            "size",
            max(
                64,
                int(eval_cfg.get("input_multiple", 64)),
                int(eval_cfg.get("min_input_size", 0)),
            ),
        )
        selected_prepare = {
            **selected_prepare,
            "source": source,
            "load": prepare_load,
            "update": update,
            "smoke": smoke,
        }
        if converter is None:
            selected_prepare.pop("converter", None)
        else:
            selected_prepare["converter"] = converter

    result = deepcopy(dict(config))
    for key in ("run_id", "point", "prepare"):
        result.pop(key, None)
    model_override = point.get("model")
    if model_override is not None:
        base_model = config.get("model")
        if not isinstance(base_model, Mapping):
            raise KeyError(
                "A multi-run model override requires a top-level model mapping."
            )
        if not isinstance(model_override, Mapping):
            raise TypeError(f"multi_run[{label!r}].model must be a mapping.")
        result["model"] = _merge_config(base_model, model_override)
    materialized_load = deepcopy(dict(load_cfg))
    materialized_load.pop("default", None)
    materialized_load["path"] = standard_path
    hub = materialized_load.get("hub")
    if hub is not None:
        if not isinstance(hub, Mapping):
            raise TypeError("load.hub must be a mapping")
        hub = deepcopy(dict(hub))
        if point.get("hub") is not None:
            hub["filename"] = point["hub"]
        hub["operating_point"] = label
        materialized_load["hub"] = hub
    materialized_load.setdefault("state_dict_key", "state_dict")
    materialized_load.setdefault("weights_only", True)
    materialized_load.setdefault("strict", True)
    point_meta = {
        key: deepcopy(value)
        for key, value in point.items()
        if key not in ("standard", "run_id", "model", "hub")
    }
    result["run_id"] = str(point.get("run_id", label))
    result["point"] = {"label": label, **point_meta}
    result["load"] = materialized_load
    if selected_prepare is not None:
        result["prepare"] = selected_prepare
    if keep_control:
        result["_prepare_catalog"] = deepcopy(dict(prepare_catalog))
    else:
        result.pop("multi_run", None)
        result.pop("_prepare_catalog", None)
    return result


def expand_multi_run(
    config: Mapping[str, Any],
) -> list[tuple[str, dict[str, Any]]]:
    """Expand an optional CoFAI-style ``multi_run`` mapping.

    Each mapping key is the stable label for one RD point and its value is a
    deep patch over the containing plan.  A null patch means "use the base
    plan unchanged".  The control mapping is removed from every expanded
    config so downstream single-run code cannot recurse accidentally.
    """
    raw_multi_run = config.get("multi_run")
    if config.get("_prepare_catalog") is not None:
        if not isinstance(raw_multi_run, Mapping) or not raw_multi_run:
            raise TypeError("multi_run must be a non-empty mapping.")
        return [
            (
                str(label),
                _materialize_pretrained_point(
                    config,
                    str(label),
                    point,
                    keep_control=False,
                ),
            )
            for label, point in raw_multi_run.items()
        ]

    if raw_multi_run is None:
        return []
    if not isinstance(raw_multi_run, Mapping):
        raise TypeError("multi_run must be a mapping from labels to config patches.")

    base = deepcopy(dict(config))
    base.pop("multi_run", None)
    expanded: list[tuple[str, dict[str, Any]]] = []
    for label, patch in raw_multi_run.items():
        if patch is None:
            patch = {}
        if not isinstance(patch, Mapping):
            raise TypeError(
                f"multi_run[{label!r}] must be a mapping or null, received "
                f"{type(patch).__name__}."
            )
        expanded.append((str(label), _merge_config(base, patch)))
    return expanded


def select_multi_run(config: Mapping[str, Any], label: str) -> dict[str, Any]:
    """Resolve one named point from a plan's optional ``multi_run`` mapping."""
    expanded = dict(expand_multi_run(config))
    if not expanded:
        raise KeyError(
            "--run-label requires a plan with a non-empty multi_run mapping."
        )
    try:
        return expanded[label]
    except KeyError as error:
        choices = ", ".join(expanded)
        raise KeyError(
            f"Unknown multi_run label {label!r}; available labels: {choices}."
        ) from error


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


def configure_model_runtime(
    model: torch.nn.Module,
    config: Mapping[str, Any],
) -> None:
    """Apply a card point's non-state runtime controls after strict loading.

    A variable-rate model can share one architecture-and-weights artifact
    across multiple curve labels when the labels differ only by a runtime
    control (for example, QARV's embedded lambda).  Such controls must not
    silently enter the model-definition metadata, because they do not alter
    the state-dict contract.
    """
    point = config.get("point")
    if point is None:
        return
    if not isinstance(point, Mapping):
        raise TypeError("A materialized model-card point must be a mapping.")
    runtime = point.get("runtime")
    if runtime is None:
        return
    if not isinstance(runtime, Mapping):
        raise TypeError("point.runtime must be a mapping.")
    configure = getattr(model, "configure_runtime", None)
    if not callable(configure):
        raise TypeError(
            "This model card declares point.runtime, but its model does not "
            "provide configure_runtime(runtime)."
        )
    configure(dict(runtime))
