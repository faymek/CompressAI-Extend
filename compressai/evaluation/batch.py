"""Batch-evaluate one model card across curve points and datasets.

Example:
    uv run --no-sync python -m compressai.evaluation.batch conf/plan/bmshj2018-hyperprior.yaml \
        --labels q3 q4 q5 q6 q7 q8 \
        --datasets Kodak CLIC20-pro-val Tecnick \
        --mode both --result /tmp/bmshj2018-hyperprior-q3-q8.json
"""

from __future__ import annotations

import argparse
import gc
import json
import math

from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from PIL import Image
from torchvision.transforms import ToTensor

from compressai.checkpoints import (
    add_weight_arguments,
    evaluation_weight_options,
    load_evaluation_model,
)
from compressai.evaluation.image import (
    average_records,
    evaluate_image,
    list_images,
    resolve_dataset,
    resolve_eval_device,
)
from compressai.model_config import (
    expand_multi_run,
    load_config,
    require_executable_plan,
    resolve_project_path,
)
from compressai.version import git_version as code_revision


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path, help="Self-contained model-card YAML.")
    parser.add_argument(
        "--labels",
        nargs="+",
        default=None,
        help="Optional multi_run labels. Defaults to the complete card curve.",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=None,
        help="Dataset keys from eval.datasets. Defaults to every declared dataset.",
    )
    parser.add_argument(
        "--mode",
        choices=("actual", "estimate", "both"),
        default="both",
        help="Run actual coding, likelihood estimation, or both.",
    )
    parser.add_argument(
        "--device",
        choices=("cuda",),
        default="cuda",
        help="Network device. Entropy coders retain their internal CPU execution.",
    )
    parser.add_argument(
        "--max-images",
        type=int,
        default=None,
        help="Diagnostic subset only. Omit for an integration verdict.",
    )
    parser.add_argument("--result", type=Path, default=None, help="Full JSON result.")
    parser.add_argument("--verbose", action="store_true")
    add_weight_arguments(parser)
    return parser.parse_args(argv)


def card_points(
    config: Mapping[str, Any], labels: list[str] | None
) -> list[tuple[str, dict]]:
    require_executable_plan(config)
    expanded = expand_multi_run(config)
    if not expanded:
        label = str(config.get("run_id", "default"))
        expanded = [(label, dict(config))]
    available = dict(expanded)
    selected = list(available) if labels is None else labels
    unknown = [label for label in selected if label not in available]
    if unknown:
        raise KeyError(f"Unknown labels {unknown}; available labels: {list(available)}")
    if len(selected) != len(set(selected)):
        raise ValueError("--labels must not contain duplicates.")
    return [(label, available[label]) for label in selected]


def card_datasets(config: Mapping[str, Any], requested: list[str] | None) -> list[str]:
    eval_cfg = config.get("eval", {})
    datasets = eval_cfg.get("datasets") if isinstance(eval_cfg, Mapping) else None
    if not isinstance(datasets, Mapping) or not datasets:
        if requested is None:
            raise KeyError("The model card must declare eval.datasets.")
        return requested
    selected = list(datasets) if requested is None else requested
    unknown = [dataset for dataset in selected if dataset not in datasets]
    if unknown:
        raise KeyError(f"Unknown datasets {unknown}; card datasets: {list(datasets)}")
    if len(selected) != len(set(selected)):
        raise ValueError("--datasets must not contain duplicates.")
    return selected


def assert_finite_tree(value: Any, label: str) -> None:
    if value is None or isinstance(value, (str, bool)):
        return
    if isinstance(value, (int, float)):
        if not math.isfinite(float(value)):
            raise RuntimeError(f"Non-finite value at {label}: {value}")
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            assert_finite_tree(item, f"{label}.{key}")
        return
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            assert_finite_tree(item, f"{label}[{index}]")


def relative_rate_gap_percent(estimated_bpp: float, actual_bpp: float) -> float:
    if actual_bpp <= 0:
        raise ValueError("Actual payload bpp must be positive.")
    return abs(estimated_bpp - actual_bpp) / actual_bpp * 100.0


@torch.inference_mode()
def evaluate_dataset_mode(
    model: torch.nn.Module,
    config: Mapping[str, Any],
    dataset_value: str,
    mode: str,
    *,
    max_images: int | None,
    verbose: bool,
) -> dict[str, Any]:
    eval_cfg = config.get("eval", {})
    if not isinstance(eval_cfg, Mapping):
        raise TypeError("eval must be a mapping.")
    device = resolve_eval_device("cuda", eval_cfg)
    dataset_name, dataset_root = resolve_dataset(config, dataset_value)
    images = list_images(dataset_root)
    if max_images is not None:
        if max_images <= 0:
            raise ValueError("--max-images must be positive.")
        images = images[:max_images]

    multiple = int(eval_cfg.get("input_multiple", 64))
    min_input_size = int(eval_cfg.get("min_input_size", 0))
    padding = str(eval_cfg.get("padding", "trailing"))
    padding_mode = str(eval_cfg.get("padding_mode", "constant"))
    metric_round_to_8bit = bool(eval_cfg.get("metric_round_to_8bit", False))
    actual_coding_protocol = str(eval_cfg.get("actual_coding_protocol", "standard"))
    records = []
    to_tensor = ToTensor()
    for index, path in enumerate(images, start=1):
        with Image.open(path) as source:
            image = to_tensor(source.convert("RGB"))
        record = evaluate_image(
            model,
            image,
            multiple=multiple,
            min_input_size=min_input_size,
            padding=padding,
            padding_mode=padding_mode,
            metric_round_to_8bit=metric_round_to_8bit,
            actual_coding_protocol=actual_coding_protocol,
            mode=mode,
            device=device,
        )
        assert_finite_tree(record, f"{dataset_name}.{mode}.{path.name}")
        records.append({"file": str(path.relative_to(dataset_root)), **record})
        if verbose:
            print(
                f"{config.get('run_id')} {dataset_name} {mode} "
                f"{index}/{len(images)} {path.name}",
                flush=True,
            )

    metrics = average_records(records)
    assert_finite_tree(metrics, f"{dataset_name}.{mode}.metrics")
    return {
        "dataset": dataset_name,
        "dataset_path": str(dataset_root),
        "mode": mode,
        "device": str(device),
        "num_images": len(records),
        "metrics": metrics,
        "records": records,
    }


def evaluate_point(
    label: str,
    config: Mapping[str, Any],
    datasets: list[str],
    modes: tuple[str, ...],
    args: argparse.Namespace,
) -> dict[str, Any]:
    eval_cfg = config.get("eval", {})
    if not isinstance(eval_cfg, Mapping):
        raise TypeError("eval must be a mapping.")
    device = resolve_eval_device(args.device, eval_cfg)
    model, artifact = load_evaluation_model(config, **evaluation_weight_options(args))
    model = model.to(device).eval()

    dataset_results = {}
    for dataset in datasets:
        mode_results = {}
        for mode in modes:
            try:
                mode_results[mode] = evaluate_dataset_mode(
                    model,
                    config,
                    dataset,
                    mode,
                    max_images=args.max_images,
                    verbose=args.verbose,
                )
            except Exception as error:  # Keep the rest of a batch observable.
                mode_results[mode] = {
                    "status": "failed",
                    "error_type": type(error).__name__,
                    "error": str(error),
                }
            finally:
                torch.cuda.empty_cache()
                gc.collect()
        successful_modes = {
            mode
            for mode, result in mode_results.items()
            if isinstance(result, Mapping) and "metrics" in result
        }
        if {"actual", "estimate"}.issubset(successful_modes):
            actual_bpp = float(mode_results["actual"]["metrics"]["payload_bpp"])
            estimated_bpp = float(mode_results["estimate"]["metrics"]["payload_bpp"])
            tolerance = float(
                eval_cfg.get("estimated_actual_rate_gap_tolerance_percent", 3.0)
            )
            gap = relative_rate_gap_percent(estimated_bpp, actual_bpp)
            mode_results["rate_consistency"] = {
                "estimated_bpp": estimated_bpp,
                "actual_payload_bpp": actual_bpp,
                "relative_gap_percent": gap,
                "tolerance_percent": tolerance,
                "passed": gap <= tolerance,
            }
        dataset_results[dataset] = mode_results

    return {
        "label": label,
        "run_id": config.get("run_id"),
        "model": config.get("model"),
        "artifact": artifact,
        "device": str(device),
        "datasets": dataset_results,
    }


def compact_summary(result: Mapping[str, Any]) -> dict[str, Any]:
    summary = {}
    for label, point in result["points"].items():
        if "error" in point:
            summary[label] = {
                "status": "failed",
                "error_type": point["error_type"],
                "error": point["error"],
            }
            continue
        datasets = {}
        for dataset, modes in point["datasets"].items():
            datasets[dataset] = {}
            for mode, value in modes.items():
                if mode not in ("actual", "estimate"):
                    continue
                if "metrics" in value:
                    datasets[dataset][mode] = value["metrics"]
                else:
                    datasets[dataset][mode] = {
                        "status": "failed",
                        "error_type": value["error_type"],
                        "error": value["error"],
                    }
            if "rate_consistency" in modes:
                datasets[dataset]["rate_consistency"] = modes["rate_consistency"]
        summary[label] = {
            "device": point["device"],
            "datasets": datasets,
        }
    return summary


def write_result(path: Path, output: Mapping[str, Any]) -> None:
    result_path = resolve_project_path(path)
    result_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = result_path.with_suffix(result_path.suffix + ".tmp")
    temporary_path.write_text(
        json.dumps(output, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary_path.replace(result_path)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    config = load_config(args.config)
    points = card_points(config, args.labels)
    if not torch.cuda.is_available():
        raise RuntimeError("Model-card evaluation requires CUDA.")
    datasets = card_datasets(config, args.datasets)
    modes = ("actual", "estimate") if args.mode == "both" else (args.mode,)

    output = {
        "model_id": config.get("id"),
        "code_revision": code_revision,
        "card": str(args.config),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "labels": [label for label, _ in points],
        "datasets": datasets,
        "modes": list(modes),
        "max_images": args.max_images,
        "weights_revision": getattr(args, "revision", None),
        "points": {},
    }
    for label, point_config in points:
        try:
            output["points"][label] = evaluate_point(
                label, point_config, datasets, modes, args
            )
        except Exception as error:  # A broken point must not hide later labels.
            output["points"][label] = {
                "label": label,
                "run_id": point_config.get("run_id"),
                "status": "failed",
                "error_type": type(error).__name__,
                "error": str(error),
            }
        if args.result is not None:
            write_result(args.result, output)
        print(
            json.dumps(
                {
                    label: compact_summary(
                        {"points": {label: output["points"][label]}}
                    )[label]
                },
                indent=2,
                ensure_ascii=False,
            ),
            flush=True,
        )
        torch.cuda.empty_cache()
        gc.collect()

    failures = []
    for label, point in output["points"].items():
        if point.get("status") == "failed":
            failures.append(label)
            continue
        for dataset, values in point.get("datasets", {}).items():
            for mode in modes:
                if values.get(mode, {}).get(
                    "status"
                ) == "failed" or "metrics" not in values.get(mode, {}):
                    failures.append(f"{label}.{dataset}.{mode}")
    if failures:
        raise SystemExit(
            f"Evaluation failed for {len(failures)} point/mode(s): {', '.join(failures)}"
        )


if __name__ == "__main__":
    main()
