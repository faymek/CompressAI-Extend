"""One-time, batched source gate for model-zoo checkpoint cards.

This is deliberately separate from ``compressai/evaluation/batch.py``: daily model-card
evaluation loads standard artifacts only.  The source gate reconstructs the
official raw state through the card's prepare recipe and compares it with the
standard artifact on the complete Kodak dataset.
"""

from __future__ import annotations

import argparse
import gc
import json
import subprocess

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch

from PIL import Image
from torchvision.transforms import ToTensor

from compressai.checkpoints import (
    extract_state_dict,
    load_model_state_dict,
    load_standard_model,
    sha256_file,
)
from compressai.evaluation.batch import card_points, write_result
from compressai.evaluation.image import list_images, pad_to_multiple, resolve_dataset
from compressai.model_config import (
    configure_model_runtime,
    instantiate_model,
    load_config,
    load_file_symbol,
    resolve_project_path,
)

_COMMON_REFERENCE_PATHS = (
    "compressai/models/google.py",
    "compressai/models/base.py",
    "compressai/models/utils.py",
    "compressai/entropy_models",
    "compressai/ans",
    "compressai/layers/__init__.py",
    "compressai/layers/layers.py",
    "compressai/layers/gdn.py",
    "compressai/ops",
)


def verify_reference_code_identity(config: Mapping[str, Any]) -> dict[str, Any]:
    card = config.get("card")
    implementation = card.get("implementation") if isinstance(card, Mapping) else None
    if not isinstance(implementation, Mapping) or not implementation.get("revision"):
        raise KeyError("Model-zoo source gate requires card.implementation.revision.")
    model = config.get("model")
    model_type = model.get("type") if isinstance(model, Mapping) else None
    paths = list(_COMMON_REFERENCE_PATHS)
    if isinstance(model_type, str) and model_type.startswith(
        "compressai.models.waseda."
    ):
        paths.append("compressai/models/waseda.py")
    elif not (
        isinstance(model_type, str)
        and model_type.startswith("compressai.models.google.")
    ):
        raise ValueError(f"Unsupported official model-zoo model type: {model_type!r}.")
    revision = str(implementation["revision"])
    project_root = Path(__file__).resolve().parents[2]
    process = subprocess.run(
        ["git", "diff", "--quiet", revision, "--", *paths],
        cwd=project_root,
        check=False,
    )
    if process.returncode != 0:
        raise RuntimeError(
            "Current model-zoo implementation dependency closure differs from "
            f"reference revision {revision} (git exit {process.returncode})."
        )
    return {"revision": revision, "paths": paths, "identical": True}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("--labels", nargs="+", default=None)
    parser.add_argument("--dataset", default="Kodak")
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument(
        "--cuda-self-repeat-bound",
        action="store_true",
        help="Accept numerical deltas only when covered by a same-standard CUDA repeat.",
    )
    return parser.parse_args(argv)


def load_raw_model(config: Mapping[str, Any]) -> tuple[torch.nn.Module, dict[str, str]]:
    prepare = config.get("prepare")
    if not isinstance(prepare, Mapping):
        raise KeyError("The selected label has no prepare recipe.")
    source = prepare.get("source")
    converter_spec = prepare.get("converter")
    if not isinstance(source, Mapping):
        raise KeyError("prepare requires a source mapping.")
    if converter_spec is not None and not isinstance(converter_spec, Mapping):
        raise TypeError("prepare.converter must be a mapping when provided.")

    source_path = resolve_project_path(str(source["path"]))
    source_sha256 = sha256_file(source_path)
    expected_sha256 = source.get("sha256")
    if expected_sha256 is not None and source_sha256 != str(expected_sha256):
        raise RuntimeError(
            f"Raw source hash mismatch: expected={expected_sha256}, "
            f"received={source_sha256}."
        )
    checkpoint = torch.load(
        source_path,
        map_location="cpu",
        weights_only=bool(source.get("weights_only", True)),
    )
    state_dict = extract_state_dict(
        checkpoint,
        source.get("state_dict_key", "state_dict"),
    )
    if converter_spec is None:
        converted = state_dict
    else:
        converter = load_file_symbol(
            str(converter_spec["file"]),
            str(converter_spec["function"]),
        )
        converted = converter(state_dict)
    model = instantiate_model(config).eval()
    load_cfg = prepare.get("load", {})
    if not isinstance(load_cfg, Mapping):
        raise TypeError("prepare.load must be a mapping.")
    allowed = tuple(load_cfg.get("allowed_missing_suffixes", ()))
    load_model_state_dict(
        model,
        converted,
        strict=bool(load_cfg.get("strict", True)),
        allowed_missing_suffixes=allowed,
    )
    update_cfg = prepare.get("update", {})
    if not isinstance(update_cfg, Mapping):
        raise TypeError("prepare.update must be a mapping.")
    model.update(force=bool(update_cfg.get("force", True)))
    configure_model_runtime(model, config)
    return model, {"path": str(source_path), "sha256": source_sha256}


def compare_state_dicts(
    source: torch.nn.Module,
    standard: torch.nn.Module,
) -> dict[str, Any]:
    source_state = source.state_dict()
    standard_state = standard.state_dict()
    if source_state.keys() != standard_state.keys():
        raise RuntimeError("Raw-converted and standard state-dict keys differ.")
    mismatches = [
        key
        for key in source_state
        if not torch.equal(source_state[key].cpu(), standard_state[key].cpu())
    ]
    return {
        "num_tensors": len(source_state),
        "mismatch_count": len(mismatches),
        "mismatch_keys": mismatches,
        "exact": not mismatches,
    }


def streams_equal(left: Any, right: Any) -> bool:
    if isinstance(left, bytes) or isinstance(right, bytes):
        return isinstance(left, bytes) and isinstance(right, bytes) and left == right
    if isinstance(left, Mapping) or isinstance(right, Mapping):
        return (
            isinstance(left, Mapping)
            and isinstance(right, Mapping)
            and left.keys() == right.keys()
            and all(streams_equal(left[key], right[key]) for key in left)
        )
    if isinstance(left, Sequence) or isinstance(right, Sequence):
        return (
            isinstance(left, Sequence)
            and isinstance(right, Sequence)
            and len(left) == len(right)
            and all(streams_equal(a, b) for a, b in zip(left, right, strict=True))
        )
    return left == right


def max_abs(left: torch.Tensor, right: torch.Tensor, label: str) -> float:
    if not torch.isfinite(left).all():
        raise RuntimeError(f"Non-finite source tensor at {label}.")
    if not torch.isfinite(right).all():
        raise RuntimeError(f"Non-finite standard tensor at {label}.")
    if left.shape != right.shape:
        raise RuntimeError(
            f"Tensor shape mismatch at {label}: {tuple(left.shape)} != {tuple(right.shape)}"
        )
    return float((left - right).abs().max().item())


def source_gate_passed(
    *,
    state_exact: bool,
    stream_mismatches: int,
    shape_mismatches: int,
    maxima: Mapping[str, float],
    repeat_maxima: Mapping[str, float] | None = None,
    repeat_stream_mismatches: int = 0,
    repeat_shape_mismatches: int = 0,
) -> tuple[bool, str | None]:
    structural_exact = (
        state_exact
        and stream_mismatches == 0
        and shape_mismatches == 0
        and repeat_stream_mismatches == 0
        and repeat_shape_mismatches == 0
    )
    if not structural_exact:
        return False, None
    if all(value == 0.0 for value in maxima.values()):
        return True, "exact"
    if repeat_maxima is None or maxima.keys() != repeat_maxima.keys():
        return False, None
    if all(maxima[key] <= repeat_maxima[key] for key in maxima):
        return True, "cuda-self-repeat-bound"
    return False, None


@torch.inference_mode()
def verify_point(
    label: str,
    config: Mapping[str, Any],
    dataset: str,
    cuda_self_repeat_bound: bool = False,
) -> dict[str, Any]:
    device = torch.device("cuda")
    source, raw = load_raw_model(config)
    standard = load_standard_model(config)
    state = compare_state_dicts(source, standard)
    source = source.to(device).eval()
    standard = standard.to(device).eval()

    eval_cfg = config.get("eval", {})
    if not isinstance(eval_cfg, Mapping):
        raise TypeError("eval must be a mapping.")
    dataset_name, dataset_root = resolve_dataset(config, dataset)
    images = list_images(dataset_root)
    multiple = int(eval_cfg.get("input_multiple", 64))
    min_input_size = int(eval_cfg.get("min_input_size", 0))
    padding = str(eval_cfg.get("padding", "trailing"))
    padding_mode = str(eval_cfg.get("padding_mode", "constant"))
    to_tensor = ToTensor()

    maxima = {
        "forward_reconstruction": 0.0,
        "likelihood": 0.0,
        "actual_reconstruction": 0.0,
    }
    stream_mismatches = 0
    shape_mismatches = 0
    repeat_maxima = {key: 0.0 for key in maxima}
    repeat_stream_mismatches = 0
    repeat_shape_mismatches = 0
    records = []
    for path in images:
        with Image.open(path) as image_file:
            image = to_tensor(image_file.convert("RGB")).unsqueeze(0).to(device)
        padded, _, _ = pad_to_multiple(
            image,
            multiple,
            min_input_size=min_input_size,
            padding=padding,
            padding_mode=padding_mode,
        )
        source_forward = source(padded)
        standard_forward = standard(padded)
        forward_delta = max_abs(
            source_forward["x_hat"],
            standard_forward["x_hat"],
            f"{path.name}.forward.x_hat",
        )
        likelihood_delta = 0.0
        if (
            source_forward["likelihoods"].keys()
            != standard_forward["likelihoods"].keys()
        ):
            raise RuntimeError(f"Likelihood keys differ for {path.name}.")
        for key in source_forward["likelihoods"]:
            likelihood_delta = max(
                likelihood_delta,
                max_abs(
                    source_forward["likelihoods"][key],
                    standard_forward["likelihoods"][key],
                    f"{path.name}.likelihoods.{key}",
                ),
            )

        repeat_forward_delta = 0.0
        repeat_likelihood_delta = 0.0
        if cuda_self_repeat_bound:
            repeated_standard_forward = standard(padded)
            repeat_forward_delta = max_abs(
                standard_forward["x_hat"],
                repeated_standard_forward["x_hat"],
                f"{path.name}.standard_repeat.forward.x_hat",
            )
            if (
                standard_forward["likelihoods"].keys()
                != repeated_standard_forward["likelihoods"].keys()
            ):
                raise RuntimeError(
                    f"Standard-repeat likelihood keys differ for {path.name}."
                )
            for key in standard_forward["likelihoods"]:
                repeat_likelihood_delta = max(
                    repeat_likelihood_delta,
                    max_abs(
                        standard_forward["likelihoods"][key],
                        repeated_standard_forward["likelihoods"][key],
                        f"{path.name}.standard_repeat.likelihoods.{key}",
                    ),
                )

        source_encoded = source.compress(padded)
        standard_encoded = standard.compress(padded)
        repeated_standard_encoded = (
            standard.compress(padded) if cuda_self_repeat_bound else standard_encoded
        )
        same_streams = streams_equal(
            source_encoded["strings"], standard_encoded["strings"]
        )
        same_shape = source_encoded["shape"] == standard_encoded["shape"]
        stream_mismatches += int(not same_streams)
        shape_mismatches += int(not same_shape)
        same_repeat_streams = streams_equal(
            standard_encoded["strings"], repeated_standard_encoded["strings"]
        )
        same_repeat_shape = (
            standard_encoded["shape"] == repeated_standard_encoded["shape"]
        )
        repeat_stream_mismatches += int(not same_repeat_streams)
        repeat_shape_mismatches += int(not same_repeat_shape)
        source_decoded = source.decompress(
            source_encoded["strings"], source_encoded["shape"]
        )["x_hat"]
        standard_decoded = standard.decompress(
            standard_encoded["strings"], standard_encoded["shape"]
        )["x_hat"]
        repeated_standard_decoded = (
            standard.decompress(
                repeated_standard_encoded["strings"],
                repeated_standard_encoded["shape"],
            )["x_hat"]
            if cuda_self_repeat_bound
            else standard_decoded
        )
        actual_delta = max_abs(
            source_decoded,
            standard_decoded,
            f"{path.name}.actual.x_hat",
        )
        repeat_actual_delta = max_abs(
            standard_decoded,
            repeated_standard_decoded,
            f"{path.name}.standard_repeat.actual.x_hat",
        )
        maxima["forward_reconstruction"] = max(
            maxima["forward_reconstruction"], forward_delta
        )
        maxima["likelihood"] = max(maxima["likelihood"], likelihood_delta)
        maxima["actual_reconstruction"] = max(
            maxima["actual_reconstruction"], actual_delta
        )
        repeat_maxima["forward_reconstruction"] = max(
            repeat_maxima["forward_reconstruction"], repeat_forward_delta
        )
        repeat_maxima["likelihood"] = max(
            repeat_maxima["likelihood"], repeat_likelihood_delta
        )
        repeat_maxima["actual_reconstruction"] = max(
            repeat_maxima["actual_reconstruction"], repeat_actual_delta
        )
        records.append(
            {
                "file": str(path.relative_to(dataset_root)),
                "forward_reconstruction_max_abs": forward_delta,
                "likelihood_max_abs": likelihood_delta,
                "actual_reconstruction_max_abs": actual_delta,
                "streams_equal": same_streams,
                "shape_equal": same_shape,
                "standard_repeat": {
                    "forward_reconstruction_max_abs": repeat_forward_delta,
                    "likelihood_max_abs": repeat_likelihood_delta,
                    "actual_reconstruction_max_abs": repeat_actual_delta,
                    "streams_equal": same_repeat_streams,
                    "shape_equal": same_repeat_shape,
                },
            }
        )

    load_cfg = config.get("load", {})
    artifact_path = resolve_project_path(str(load_cfg["path"]))
    passed, passed_by = source_gate_passed(
        state_exact=bool(state["exact"]),
        stream_mismatches=stream_mismatches,
        shape_mismatches=shape_mismatches,
        maxima=maxima,
        repeat_maxima=repeat_maxima if cuda_self_repeat_bound else None,
        repeat_stream_mismatches=repeat_stream_mismatches,
        repeat_shape_mismatches=repeat_shape_mismatches,
    )
    return {
        "label": label,
        "run_id": config.get("run_id"),
        "device": "cuda",
        "raw": raw,
        "standard": {
            "path": str(artifact_path),
            "sha256": sha256_file(artifact_path),
        },
        "dataset": dataset_name,
        "num_images": len(records),
        "state": state,
        "max_abs": maxima,
        "stream_mismatch_count": stream_mismatches,
        "shape_mismatch_count": shape_mismatches,
        "cuda_self_repeat_bound": cuda_self_repeat_bound,
        "standard_repeat_max_abs": repeat_maxima if cuda_self_repeat_bound else None,
        "standard_repeat_stream_mismatch_count": repeat_stream_mismatches,
        "standard_repeat_shape_mismatch_count": repeat_shape_mismatches,
        "passed_by": passed_by,
        "passed": passed,
        "records": records,
    }


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if not torch.cuda.is_available():
        raise RuntimeError("The model-zoo source gate requires CUDA.")
    config = load_config(args.config)
    points = card_points(config, args.labels)
    code_identity = verify_reference_code_identity(config)
    output: dict[str, Any] = {
        "model_id": config.get("id"),
        "card": str(args.config),
        "reference_type": "official-model-zoo",
        "code_identity": code_identity,
        "dataset": args.dataset,
        "labels": [label for label, _ in points],
        "points": {},
    }
    for label, point_config in points:
        try:
            output["points"][label] = verify_point(
                label,
                point_config,
                args.dataset,
                cuda_self_repeat_bound=args.cuda_self_repeat_bound,
            )
        except Exception as error:  # Preserve the complete curve audit.
            output["points"][label] = {
                "label": label,
                "status": "failed",
                "error_type": type(error).__name__,
                "error": str(error),
                "passed": False,
            }
        write_result(args.result, output)
        print(json.dumps({label: output["points"][label]}, indent=2), flush=True)
        torch.cuda.empty_cache()
        gc.collect()
    if not all(point.get("passed") is True for point in output["points"].values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
