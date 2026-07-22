"""Batch-evaluate one model card across curve points and datasets.

Example:
    uv run python my/eval_v3.py conf/plan/bmshj2018-hyperprior.yaml \
        --labels q3 q4 q5 q6 q7 q8 \
        --datasets Kodak CLIC20-pro-val Tecnick \
        --mode both --result /tmp/bmshj2018-hyperprior-q3-q8.json
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time

from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from statistics import fmean
from typing import Any

import torch

from PIL import Image
from torchvision.transforms import ToTensor

from my.eval_standard import (
    evaluate_image,
    list_images,
    measure_quality,
    pad_to_multiple,
    resolve_dataset,
    resolve_eval_device,
    synchronize,
)
from my.model_zoo import (
    expand_multi_run,
    load_config,
    load_standard_model,
    require_executable_plan,
    resolve_project_path,
    sha256_file,
)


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


def average_records(records: list[Mapping[str, Any]]) -> dict[str, float]:
    scalar_keys = (
        "payload_bpp",
        "psnr",
        "ms_ssim",
        "enc_seconds",
        "dec_seconds",
        "peak_memory_bytes",
    )
    return {
        key: fmean(float(record[key]) for record in records if key in record)
        for key in scalar_keys
        if any(key in record for record in records)
    }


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
    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = resolve_eval_device(args.device, eval_cfg)
    model = load_standard_model(config)
    load_cfg = config.get("load", {})
    if not isinstance(load_cfg, Mapping):
        raise TypeError("load must be a mapping.")
    artifact_path = resolve_project_path(str(load_cfg["path"]))
    artifact = {"path": str(artifact_path), "sha256": sha256_file(artifact_path)}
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


def progressive_batch_enabled(config: Mapping[str, Any]) -> bool:
    eval_cfg = config.get("eval", {})
    return (
        isinstance(eval_cfg, Mapping)
        and eval_cfg.get("progressive_batch") == "dpict-tritplanes"
    )


def progressive_runtime(
    points: list[tuple[str, Mapping[str, Any]]],
) -> dict[int, tuple[str, str]]:
    """Return the card's complete prefix-index to label/postprocess mapping."""

    mapping: dict[int, tuple[str, str]] = {}
    for label, config in points:
        point = config.get("point", {})
        if not isinstance(point, Mapping):
            raise TypeError(f"DPICT point metadata must be a mapping: {label}")
        runtime = point.get("runtime", {})
        if not isinstance(runtime, Mapping):
            raise TypeError(f"DPICT runtime metadata must be a mapping: {label}")
        prefix_index = runtime.get("prefix_index")
        if not isinstance(prefix_index, int) or prefix_index < 0:
            raise ValueError(f"DPICT {label} must declare a non-negative prefix_index.")
        postprocess = runtime.get("postprocess", "main")
        if postprocess not in {"main", "post2", "post3"}:
            raise ValueError(f"DPICT {label} has invalid postprocess {postprocess!r}.")
        if prefix_index in mapping:
            raise ValueError(
                f"DPICT prefix_index {prefix_index} is assigned to both "
                f"{mapping[prefix_index][0]} and {label}."
            )
        mapping[prefix_index] = (label, str(postprocess))
    expected = set(range(len(mapping)))
    if set(mapping) != expected:
        raise ValueError(
            "DPICT card prefix indexes must be contiguous from zero; "
            f"received {sorted(mapping)}."
        )
    return mapping


def progressive_common_prefix_offset(
    *,
    prefix_count: int,
    common_prefix_count: int,
    source_prefix_counts: set[int],
) -> int:
    """Align a source-defined variable prefix sequence to a complete card.

    DPICT normally produces one extra base layer when its dynamic CDF reaches
    seven levels.  The common curve begins at the first prefix shared by every
    image, so that source-only layer must still be decoded but is not emitted as
    a card record.
    """

    if common_prefix_count < 1:
        raise ValueError("DPICT common prefix count must be positive.")
    if prefix_count not in source_prefix_counts:
        raise RuntimeError(
            "DPICT emitted an unsupported source prefix count: "
            f"encoded={prefix_count}, supported={sorted(source_prefix_counts)}."
        )
    offset = prefix_count - common_prefix_count
    if offset < 0:
        raise RuntimeError(
            "DPICT emitted fewer prefixes than the complete card requires: "
            f"encoded={prefix_count}, common={common_prefix_count}."
        )
    return offset


def _progressive_result(
    *,
    dataset_name: str,
    dataset_root: Path,
    mode: str,
    device: torch.device,
    records: list[dict[str, Any]],
) -> dict[str, Any]:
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


@torch.inference_mode()
def evaluate_progressive_card(
    points: list[tuple[str, Mapping[str, Any]]],
    datasets: list[str],
    modes: tuple[str, ...],
    args: argparse.Namespace,
) -> dict[str, dict[str, Any]]:
    """Evaluate every DPICT prefix from one actual encode/decode pass per image.

    The model exposes an explicit progressive API because its dynamic-CDF
    bitstream is a single nested sequence, not 164 independently encoded
    checkpoints.  Both result modes share that one coding pass: the estimate is
    the conditional probability of the actual emitted ternary symbols.
    """

    _first_label, first_config = points[0]
    eval_cfg = first_config.get("eval", {})
    if not isinstance(eval_cfg, Mapping):
        raise TypeError("eval must be a mapping.")
    if not all(progressive_batch_enabled(config) for _, config in points):
        raise ValueError(
            "Every selected point must use the DPICT progressive batch path."
        )

    runtime_by_prefix = progressive_runtime(points)
    common_prefix_count = int(
        eval_cfg.get("progressive_common_prefix_count", len(runtime_by_prefix))
    )
    if common_prefix_count != len(runtime_by_prefix):
        raise ValueError(
            "DPICT card common prefix count must match its complete runtime map: "
            f"common={common_prefix_count}, card={len(runtime_by_prefix)}."
        )
    source_counts_value = eval_cfg.get(
        "progressive_source_prefix_counts", [common_prefix_count]
    )
    if not isinstance(source_counts_value, list) or not all(
        isinstance(value, int) for value in source_counts_value
    ):
        raise TypeError("DPICT source prefix counts must be a list of integers.")
    source_prefix_counts = set(source_counts_value)
    if not source_prefix_counts:
        raise ValueError("DPICT source prefix counts must not be empty.")
    device = resolve_eval_device(args.device, eval_cfg)
    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    model = load_standard_model(first_config).to(device).eval()
    for method in (
        "encode_progressive",
        "decode_progressive",
        "progressive_prefix_count",
        "progressive_payload_bytes",
        "progressive_estimated_bits",
        "reconstruct_progressive",
    ):
        if not callable(getattr(model, method, None)):
            raise TypeError(f"DPICT progressive model is missing {method}().")

    load_cfg = first_config.get("load", {})
    if not isinstance(load_cfg, Mapping):
        raise TypeError("load must be a mapping.")
    artifact_path = resolve_project_path(str(load_cfg["path"]))
    artifact = {"path": str(artifact_path), "sha256": sha256_file(artifact_path)}

    results: dict[str, dict[str, Any]] = {
        label: {
            "label": label,
            "run_id": config.get("run_id"),
            "model": config.get("model"),
            "artifact": artifact,
            "device": str(device),
            "datasets": {},
        }
        for label, config in points
    }

    multiple = int(eval_cfg.get("input_multiple", 64))
    min_input_size = int(eval_cfg.get("min_input_size", 0))
    padding = str(eval_cfg.get("padding", "trailing"))
    padding_mode = str(eval_cfg.get("padding_mode", "constant"))
    metric_round_to_8bit = bool(eval_cfg.get("metric_round_to_8bit", False))
    to_tensor = ToTensor()

    for dataset_value in datasets:
        dataset_name, dataset_root = resolve_dataset(first_config, dataset_value)
        images = list_images(dataset_root)
        if args.max_images is not None:
            images = images[: args.max_images]
        records = {label: {mode: [] for mode in modes} for label, _ in points}
        try:
            for image_index, path in enumerate(images, start=1):
                with Image.open(path) as source:
                    image = to_tensor(source.convert("RGB"))
                image = image.unsqueeze(0).to(device)
                padded, original_size, crop_origin = pad_to_multiple(
                    image,
                    multiple,
                    min_input_size=min_input_size,
                    padding=padding,
                    padding_mode=padding_mode,
                )
                torch.cuda.reset_peak_memory_stats(device)
                synchronize(device)
                encode_start = time.perf_counter()
                encoded = model.encode_progressive(padded)
                synchronize(device)
                encode_seconds = time.perf_counter() - encode_start
                prefix_count = int(model.progressive_prefix_count(encoded))
                source_prefix_offset = progressive_common_prefix_offset(
                    prefix_count=prefix_count,
                    common_prefix_count=common_prefix_count,
                    source_prefix_counts=source_prefix_counts,
                )

                synchronize(device)
                decode_start = time.perf_counter()
                emitted = 0
                decoded = 0
                for source_prefix_index, y_hat in enumerate(
                    model.decode_progressive(encoded)
                ):
                    decoded += 1
                    prefix_index = source_prefix_index - source_prefix_offset
                    if prefix_index < 0:
                        continue
                    try:
                        label, postprocess = runtime_by_prefix[prefix_index]
                    except KeyError as error:
                        raise RuntimeError(
                            "DPICT decoder emitted an unknown common prefix: "
                            f"source={source_prefix_index}, common={prefix_index}."
                        ) from error
                    reconstructed = model.reconstruct_progressive(y_hat, postprocess)
                    synchronize(device)
                    decode_seconds = time.perf_counter() - decode_start
                    top, left = crop_origin
                    reconstruction = reconstructed[
                        ...,
                        top : top + original_size[0],
                        left : left + original_size[1],
                    ].clamp(0, 1)
                    quality = measure_quality(
                        reconstruction,
                        image,
                        round_to_8bit=metric_round_to_8bit,
                    )
                    pixels = original_size[0] * original_size[1]
                    peak_memory = torch.cuda.max_memory_allocated(device)
                    common: dict[str, Any] = {
                        "enc_seconds": encode_seconds,
                        "dec_seconds": decode_seconds,
                        "original_size": list(original_size),
                        "padded_size": list(padded.shape[-2:]),
                        "crop_origin": list(crop_origin),
                        "peak_memory_bytes": peak_memory,
                        "source_prefix_index": source_prefix_index,
                        "source_prefix_count": prefix_count,
                        "common_prefix_index": prefix_index,
                        **quality,
                    }
                    if "actual" in modes:
                        actual = {
                            "payload_bpp": model.progressive_payload_bytes(
                                encoded, prefix_index
                            )
                            * 8.0
                            / pixels,
                            **common,
                        }
                        assert_finite_tree(
                            actual, f"{dataset_name}.actual.{path.name}.{label}"
                        )
                        records[label]["actual"].append(
                            {"file": str(path.relative_to(dataset_root)), **actual}
                        )
                    if "estimate" in modes:
                        estimate = {
                            "payload_bpp": model.progressive_estimated_bits(
                                encoded, prefix_index
                            )
                            / pixels,
                            **common,
                        }
                        assert_finite_tree(
                            estimate, f"{dataset_name}.estimate.{path.name}.{label}"
                        )
                        records[label]["estimate"].append(
                            {"file": str(path.relative_to(dataset_root)), **estimate}
                        )
                    emitted += 1
                if decoded != prefix_count:
                    raise RuntimeError(
                        f"DPICT decoded {decoded} prefixes after encoding {prefix_count}."
                    )
                if emitted != common_prefix_count:
                    raise RuntimeError(
                        "DPICT emitted an incomplete common curve: "
                        f"emitted={emitted}, common={common_prefix_count}, "
                        f"source={prefix_count}."
                    )
                if args.verbose:
                    print(
                        f"DPICT {dataset_name} {image_index}/{len(images)} {path.name} "
                        f"({prefix_count} source prefixes, {emitted} common prefixes)",
                        flush=True,
                    )
                del encoded
                torch.cuda.empty_cache()

            for label, _ in points:
                mode_results: dict[str, Any] = {}
                for mode in modes:
                    mode_results[mode] = _progressive_result(
                        dataset_name=dataset_name,
                        dataset_root=dataset_root,
                        mode=mode,
                        device=device,
                        records=records[label][mode],
                    )
                if {"actual", "estimate"}.issubset(mode_results):
                    actual_bpp = float(mode_results["actual"]["metrics"]["payload_bpp"])
                    estimated_bpp = float(
                        mode_results["estimate"]["metrics"]["payload_bpp"]
                    )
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
                results[label]["datasets"][dataset_value] = mode_results
        except Exception as error:
            for label, _ in points:
                results[label]["datasets"][dataset_value] = {
                    mode: {
                        "status": "failed",
                        "error_type": type(error).__name__,
                        "error": str(error),
                    }
                    for mode in modes
                }
        finally:
            torch.cuda.empty_cache()
            gc.collect()

    return results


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
        raise RuntimeError("eval_v3 model-card evaluation requires CUDA.")
    datasets = card_datasets(config, args.datasets)
    modes = ("actual", "estimate") if args.mode == "both" else (args.mode,)

    output = {
        "model_id": config.get("id"),
        "card": str(args.config),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "labels": [label for label, _ in points],
        "datasets": datasets,
        "modes": list(modes),
        "max_images": args.max_images,
        "points": {},
    }
    is_progressive_batch = bool(points) and all(
        progressive_batch_enabled(point) for _, point in points
    )
    if is_progressive_batch:
        try:
            output["points"].update(
                evaluate_progressive_card(points, datasets, modes, args)
            )
        except Exception as error:  # Keep all labels observable if setup fails.
            for label, point_config in points:
                output["points"][label] = {
                    "label": label,
                    "run_id": point_config.get("run_id"),
                    "status": "failed",
                    "error_type": type(error).__name__,
                    "error": str(error),
                }
    else:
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
    if is_progressive_batch:
        if args.result is not None:
            write_result(args.result, output)
    else:
        for label, _ in points:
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

    if is_progressive_batch:
        completed = sum(
            1
            for point in output["points"].values()
            if isinstance(point, Mapping) and "datasets" in point
        )
        print(
            json.dumps(
                {
                    "model_id": output["model_id"],
                    "progressive_batch": True,
                    "labels": len(points),
                    "datasets": datasets,
                    "completed_points": completed,
                    "result": str(args.result) if args.result is not None else None,
                },
                indent=2,
                ensure_ascii=False,
            )
        )
    else:
        print(json.dumps(compact_summary(output), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
