"""Convert one raw third-party checkpoint into a standard Extend checkpoint.

Example:
    uv run python -m tools.checkpoints.prepare conf/plan/tcm-small.yaml --device cuda
"""

from __future__ import annotations

import argparse
import json

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

from compressai.checkpoints import (
    STANDARD_CHECKPOINT_FORMAT,
    extract_state_dict,
    load_model_state_dict,
    load_standard_model,
    sha256_file,
)
from compressai.model_config import (
    expand_multi_run,
    instantiate_model,
    load_config,
    load_file_symbol,
    model_definition,
    resolve_project_path,
    select_multi_run,
)

_SAFE_WEIGHTS_ONLY_GLOBALS = {
    "argparse.Namespace": argparse.Namespace,
    # Some older public training snapshots store NumPy arrays in optimizer or
    # scheduler metadata alongside their tensor-only state dict.  These are a
    # closed allowlist of data containers, not arbitrary import paths.
    "numpy.ndarray": np.ndarray,
    "numpy.core.multiarray._reconstruct": np.core.multiarray._reconstruct,
    "numpy.dtype": np.dtype,
    "numpy.dtypes.Float32DType": type(np.dtype("float32")),
    "numpy.dtypes.Float64DType": type(np.dtype("float64")),
    "numpy.dtypes.Int32DType": type(np.dtype("int32")),
}


def load_raw_checkpoint(source_path: Path, source_cfg: dict[str, Any]) -> Any:
    """Load a raw checkpoint without widening ``weights_only`` execution.

    A few public training snapshots wrap a tensor-only ``state_dict`` with an
    ``argparse.Namespace`` of training arguments.  Cards may name that single
    harmless metadata class explicitly; arbitrary import paths and all other
    pickle globals remain rejected by PyTorch's weights-only loader.
    """

    weights_only = bool(source_cfg.get("weights_only", True))
    requested_globals = source_cfg.get("safe_globals", [])
    if not isinstance(requested_globals, list) or not all(
        isinstance(name, str) for name in requested_globals
    ):
        raise TypeError("prepare.source.safe_globals must be a list of strings.")
    unknown_globals = sorted(set(requested_globals) - set(_SAFE_WEIGHTS_ONLY_GLOBALS))
    if unknown_globals:
        raise ValueError(
            "prepare.source.safe_globals contains unsupported names: "
            f"{unknown_globals}."
        )
    if requested_globals and not weights_only:
        raise ValueError(
            "prepare.source.safe_globals is only valid with weights_only: true."
        )
    if not requested_globals:
        return torch.load(source_path, map_location="cpu", weights_only=weights_only)
    safe_types = [_SAFE_WEIGHTS_ONLY_GLOBALS[name] for name in requested_globals]
    with torch.serialization.safe_globals(safe_types):
        return torch.load(source_path, map_location="cpu", weights_only=True)


def load_source_state(
    source_cfg: dict[str, Any],
) -> tuple[Path, str, dict[str, torch.Tensor]]:
    """Validate and safely extract one declared raw source state dict."""

    source_path = resolve_project_path(str(source_cfg["path"]))
    if not source_path.is_file():
        raise FileNotFoundError(f"Raw checkpoint does not exist: {source_path}")

    source_sha256 = sha256_file(source_path)
    expected_source_sha256 = source_cfg.get("sha256")
    if expected_source_sha256 is not None and source_sha256 != str(
        expected_source_sha256
    ):
        raise RuntimeError(
            "Raw checkpoint checksum does not match the YAML provenance: "
            f"expected={expected_source_sha256}, received={source_sha256}."
        )

    raw_checkpoint = load_raw_checkpoint(source_path, source_cfg)
    raw_state_dict = extract_state_dict(
        raw_checkpoint,
        source_cfg.get("state_dict_key", "state_dict"),
    )
    return source_path, source_sha256, raw_state_dict


def count_payload_bytes(value: Any) -> int:
    if isinstance(value, bytes):
        return len(value)
    if isinstance(value, (list, tuple)):
        return sum(count_payload_bytes(item) for item in value)
    if isinstance(value, dict):
        return sum(count_payload_bytes(item) for item in value.values())
    return 0


def display_project_path(path: Path) -> str:
    """Prefer repository-relative provenance without rejecting external paths."""
    try:
        return str(path.relative_to(resolve_project_path(".")))
    except ValueError:
        return str(path)


@torch.inference_mode()
def actual_coding_smoke(
    model: torch.nn.Module,
    *,
    device: torch.device,
    size: int,
    actual_coding_protocol: str = "standard",
) -> dict[str, float | int]:
    model = model.to(device).eval()
    image = torch.rand(1, 3, size, size, device=device)
    if actual_coding_protocol == "standard":
        encoded = model.compress(image)
        decoded = model.decompress(encoded["strings"], encoded["shape"])["x_hat"]
        payload_bytes = count_payload_bytes(encoded["strings"])
    elif actual_coding_protocol == "file-container":
        encode_container = getattr(model, "compress_file_container", None)
        decode_container = getattr(model, "decompress_file_container", None)
        if not callable(encode_container) or not callable(decode_container):
            raise TypeError(
                "file-container smoke requires model.compress_file_container "
                "and model.decompress_file_container."
            )
        encoded = encode_container(image, (size, size))
        if not isinstance(encoded, bytes):
            raise TypeError("file-container smoke must produce bytes.")
        decoded = decode_container(encoded)
        payload_bytes = len(encoded)
    else:
        raise ValueError(
            "eval.actual_coding_protocol must be 'standard' or 'file-container'."
        )

    if decoded.shape != image.shape:
        raise RuntimeError(
            f"Actual-coding shape mismatch: decoded={tuple(decoded.shape)}, "
            f"input={tuple(image.shape)}"
        )
    if not torch.isfinite(decoded).all():
        raise RuntimeError(
            "Actual-coding smoke test produced non-finite reconstruction."
        )

    return {
        "input_size": size,
        "payload_bytes": payload_bytes,
        "payload_bpp": payload_bytes * 8.0 / (size * size),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "config", type=Path, help="Model YAML path, relative to repo root."
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Device for the post-save actual-coding smoke test.",
    )
    parser.add_argument(
        "--skip-smoke",
        action="store_true",
        help="Only convert, validate, update and save the standard checkpoint.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Allow replacing an existing standard checkpoint.",
    )
    run_group = parser.add_mutually_exclusive_group()
    run_group.add_argument(
        "--multi-run",
        action="store_true",
        help=(
            "Expand the plan's optional multi_run mapping. Existing valid "
            "standard artifacts are reported and skipped unless --force is set."
        ),
    )
    run_group.add_argument(
        "--run-label",
        help="Prepare one named multi_run point without traversing the full curve.",
    )
    return parser.parse_args()


def select_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false.")
    return torch.device(requested)


def prepare_config(
    config: dict[str, Any],
    args: argparse.Namespace,
) -> dict[str, Any]:
    prepare_cfg = config.get("prepare")
    load_cfg = config.get("load")
    if not isinstance(prepare_cfg, dict) or not isinstance(load_cfg, dict):
        raise KeyError("Preparation requires top-level 'prepare' and 'load' mappings.")
    if prepare_cfg.get("enabled") is False:
        reason = str(prepare_cfg.get("blocked_reason", "no reason was supplied"))
        raise RuntimeError(f"Preparation is disabled for this plan: {reason}")

    source_cfg = prepare_cfg.get("source")
    converter_cfg = prepare_cfg.get("converter")
    if not isinstance(source_cfg, dict):
        raise KeyError("Preparation requires a 'prepare.source' mapping.")
    if converter_cfg is not None and not isinstance(converter_cfg, dict):
        raise TypeError("prepare.converter must be a mapping when provided.")

    destination_path = resolve_project_path(str(load_cfg["path"]))
    if destination_path.exists() and not args.force:
        raise FileExistsError(
            f"Refusing to overwrite existing standard checkpoint: {destination_path}. "
            "Pass --force only after inspecting its provenance."
        )

    source_path, source_sha256, raw_state_dict = load_source_state(source_cfg)

    additional_source_metadata: dict[str, dict[str, Any]] = {}
    if converter_cfg is None:
        # A raw artifact that already satisfies the current model's strict
        # loading contract needs no synthetic identity converter. Keeping this
        # branch explicit makes the lack of a transformation auditable in the
        # resulting standard-artifact metadata.
        converted_state_dict = raw_state_dict
        converter_metadata: dict[str, str] = {"kind": "none"}
    else:
        converter = load_file_symbol(
            str(converter_cfg["file"]),
            str(converter_cfg["function"]),
        )
        raw_additional_sources = converter_cfg.get("additional_sources", {})
        if not isinstance(raw_additional_sources, dict):
            raise TypeError("prepare.converter.additional_sources must be a mapping.")
        additional_state_dicts: dict[str, dict[str, torch.Tensor]] = {}
        for name, additional_cfg in raw_additional_sources.items():
            if not isinstance(name, str) or not name:
                raise TypeError(
                    "prepare.converter.additional_sources keys must be non-empty strings."
                )
            if not isinstance(additional_cfg, dict):
                raise TypeError(
                    "prepare.converter.additional_sources values must be mappings."
                )
            additional_path, additional_sha256, additional_state = load_source_state(
                additional_cfg
            )
            additional_state_dicts[name] = additional_state
            additional_source_metadata[name] = {
                "path": display_project_path(additional_path),
                "url": additional_cfg.get("url"),
                "sha256": additional_sha256,
            }
        if additional_state_dicts:
            converted_state_dict = converter(raw_state_dict, additional_state_dicts)
        else:
            converted_state_dict = converter(raw_state_dict)
        converter_metadata = {
            "file": str(converter_cfg["file"]),
            "function": str(converter_cfg["function"]),
        }
        if additional_source_metadata:
            converter_metadata["additional_sources"] = additional_source_metadata

    prepare_load_cfg = prepare_cfg.get("load", {})
    if not isinstance(prepare_load_cfg, dict):
        raise TypeError("prepare.load must be a mapping when provided.")
    allowed_missing_suffixes = prepare_load_cfg.get("allowed_missing_suffixes", [])
    if not isinstance(allowed_missing_suffixes, list) or not all(
        isinstance(value, str) for value in allowed_missing_suffixes
    ):
        raise TypeError(
            "prepare.load.allowed_missing_suffixes must be a list of strings."
        )

    model = instantiate_model(config).cpu().eval()
    load_model_state_dict(
        model,
        converted_state_dict,
        strict=bool(prepare_load_cfg.get("strict", True)),
        allowed_missing_suffixes=tuple(allowed_missing_suffixes),
    )

    update_cfg = prepare_cfg.get("update", {})
    force_update = bool(update_cfg.get("force", True))
    was_updated = bool(model.update(force=force_update))

    source_metadata: dict[str, Any] = {
        # Cards normally reference the repository's ``weights`` symlink, but
        # preparation also supports an explicitly external raw source.
        "path": display_project_path(source_path),
        "url": source_cfg.get("url"),
        "sha256": source_sha256,
    }
    if additional_source_metadata:
        source_metadata["additional_sources"] = additional_source_metadata

    metadata = {
        "format": STANDARD_CHECKPOINT_FORMAT,
        "model_id": config.get("id"),
        "run_id": config.get("run_id"),
        "model": model_definition(config),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": source_metadata,
        "converter": converter_metadata,
        "post_load_update": {
            "force": force_update,
            "changed_cdf_state": was_updated,
        },
    }
    standard_checkpoint = {
        "format": STANDARD_CHECKPOINT_FORMAT,
        "state_dict": model.state_dict(),
        "meta": metadata,
    }

    destination_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = destination_path.with_suffix(destination_path.suffix + ".tmp")
    torch.save(standard_checkpoint, temporary_path)
    temporary_path.replace(destination_path)

    reloaded = load_standard_model(config)
    result: dict[str, Any] = {
        "standard_checkpoint": display_project_path(destination_path),
        "standard_sha256": sha256_file(destination_path),
        "source_sha256": source_sha256,
        "model_type": type(reloaded).__name__,
        "cdf_state_updated": was_updated,
    }

    if not args.skip_smoke:
        smoke_cfg = prepare_cfg.get("smoke", {})
        size = int(smoke_cfg.get("size", 64))
        eval_cfg = config.get("eval", {})
        if not isinstance(eval_cfg, dict):
            raise TypeError(
                "eval must be a mapping when preparation runs a smoke test."
            )
        result["actual_coding_smoke"] = actual_coding_smoke(
            reloaded,
            device=select_device(args.device),
            size=size,
            actual_coding_protocol=str(
                eval_cfg.get("actual_coding_protocol", "standard")
            ),
        )

    return result


def existing_standard_result(config: dict[str, Any]) -> dict[str, Any] | None:
    load_cfg = config.get("load")
    if not isinstance(load_cfg, dict):
        return None
    destination_path = resolve_project_path(str(load_cfg["path"]))
    if not destination_path.is_file():
        return None
    reloaded = load_standard_model(config)
    return {
        "status": "already-prepared",
        "standard_checkpoint": display_project_path(destination_path),
        "standard_sha256": sha256_file(destination_path),
        "model_type": type(reloaded).__name__,
    }


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    if args.run_label is not None:
        config = select_multi_run(config, args.run_label)
        existing = None if args.force else existing_standard_result(config)
        print(
            json.dumps(
                existing or prepare_config(config, args), indent=2, ensure_ascii=False
            )
        )
        return
    expanded = expand_multi_run(config) if args.multi_run else []
    if expanded:
        results: dict[str, Any] = {}
        for label, point_config in expanded:
            existing = None if args.force else existing_standard_result(point_config)
            results[label] = existing or prepare_config(point_config, args)
        print(json.dumps({"multi_run": results}, indent=2, ensure_ascii=False))
        return

    print(json.dumps(prepare_config(config, args), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
