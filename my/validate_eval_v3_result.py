"""Validate a complete standard-only eval_v3 card result.

This is the post-source benchmark gate. It does not establish source
equivalence; that remains separate evidence for every label.
"""

from __future__ import annotations

import argparse
import json
import math

from collections.abc import Mapping
from pathlib import Path
from statistics import fmean
from typing import Any

from my.eval_standard import list_images, resolve_dataset
from my.eval_v3 import (
    assert_finite_tree,
    card_datasets,
    card_points,
    relative_rate_gap_percent,
)
from my.model_zoo import load_config, resolve_project_path, sha256_file


def _expected_dataset_files(config: Mapping[str, Any], dataset: str) -> set[str]:
    _, root = resolve_dataset(config, dataset)
    return {str(path.relative_to(root)) for path in list_images(root)}


def _require_mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise RuntimeError(f"{label} must be a mapping.")
    return value


def validate_result(
    config: Mapping[str, Any],
    result: Mapping[str, Any],
    *,
    expected_files: Mapping[str, set[str]] | None = None,
    validate_artifacts: bool = True,
) -> dict[str, Any]:
    expected_points = dict(card_points(config, None))
    expected_labels = list(expected_points)
    expected_datasets = card_datasets(config, None)
    expected_files = (
        {name: _expected_dataset_files(config, name) for name in expected_datasets}
        if expected_files is None
        else expected_files
    )

    if result.get("max_images") is not None:
        raise RuntimeError("Integration result must cover full datasets (max_images=null).")
    if result.get("model_id") != config.get("id"):
        raise RuntimeError("Result model_id does not match the card id.")
    if result.get("modes") != ["actual", "estimate"]:
        raise RuntimeError("Integration result must contain actual then estimate modes.")
    if result.get("labels") != expected_labels:
        raise RuntimeError(
            f"Result labels do not match the complete card: "
            f"expected={expected_labels}, received={result.get('labels')}."
        )
    if result.get("datasets") != expected_datasets:
        raise RuntimeError(
            f"Result datasets do not match the card: expected={expected_datasets}, "
            f"received={result.get('datasets')}."
        )

    points = _require_mapping(result.get("points"), "points")
    if list(points) != expected_labels:
        raise RuntimeError(
            f"Completed point keys do not match the card: expected={expected_labels}, "
            f"received={list(points)}."
        )

    eval_cfg = _require_mapping(config.get("eval"), "eval")
    tolerance = float(eval_cfg["estimated_actual_rate_gap_tolerance_percent"])
    summary: dict[str, Any] = {}
    for label in expected_labels:
        expected_point = expected_points[label]
        point = _require_mapping(points[label], f"points.{label}")
        if "error" in point:
            raise RuntimeError(f"Point {label} failed: {point['error']}")
        if not str(point.get("device", "")).startswith("cuda"):
            raise RuntimeError(f"Point {label} did not run on CUDA: {point.get('device')}")
        if point.get("run_id") != expected_point.get("run_id"):
            raise RuntimeError(f"Point {label} run_id does not match the card.")
        if point.get("model") != expected_point.get("model"):
            raise RuntimeError(f"Point {label} resolved model does not match the card.")
        if validate_artifacts:
            artifact = _require_mapping(point.get("artifact"), f"points.{label}.artifact")
            expected_load = _require_mapping(
                expected_point.get("load"), f"card point {label}.load"
            )
            expected_artifact = resolve_project_path(str(expected_load["path"])).resolve()
            received_artifact = Path(str(artifact.get("path"))).resolve()
            if received_artifact != expected_artifact:
                raise RuntimeError(f"Point {label} artifact path does not match the card.")
            actual_hash = sha256_file(expected_artifact)
            if artifact.get("sha256") != actual_hash:
                raise RuntimeError(f"Point {label} artifact SHA-256 is stale or incorrect.")
        datasets = _require_mapping(point.get("datasets"), f"points.{label}.datasets")
        if list(datasets) != expected_datasets:
            raise RuntimeError(f"Point {label} has incomplete or reordered datasets.")

        point_summary = {}
        for dataset in expected_datasets:
            modes = _require_mapping(datasets[dataset], f"{label}.{dataset}")
            expected = expected_files[dataset]
            mode_metrics = {}
            record_files = {}
            for mode in ("actual", "estimate"):
                value = _require_mapping(modes.get(mode), f"{label}.{dataset}.{mode}")
                if "error" in value or value.get("status") == "failed":
                    raise RuntimeError(f"{label}.{dataset}.{mode} failed: {value}")
                records = value.get("records")
                if not isinstance(records, list):
                    raise RuntimeError(f"{label}.{dataset}.{mode}.records must be a list.")
                if value.get("num_images") != len(records) or len(records) != len(expected):
                    raise RuntimeError(
                        f"{label}.{dataset}.{mode} image count mismatch: "
                        f"declared={value.get('num_images')}, records={len(records)}, "
                        f"expected={len(expected)}."
                    )
                files = [record.get("file") for record in records]
                if len(files) != len(set(files)) or set(files) != expected:
                    raise RuntimeError(f"{label}.{dataset}.{mode} file coverage mismatch.")
                assert_finite_tree(records, f"{label}.{dataset}.{mode}.records")
                metrics = _require_mapping(
                    value.get("metrics"), f"{label}.{dataset}.{mode}.metrics"
                )
                assert_finite_tree(metrics, f"{label}.{dataset}.{mode}.metrics")
                payload_bpp = float(metrics["payload_bpp"])
                if payload_bpp <= 0:
                    raise RuntimeError(f"{label}.{dataset}.{mode} payload_bpp must be positive.")
                record_bpp = fmean(float(record["payload_bpp"]) for record in records)
                if not math.isclose(payload_bpp, record_bpp, rel_tol=1e-12, abs_tol=1e-12):
                    raise RuntimeError(
                        f"{label}.{dataset}.{mode} aggregate payload_bpp does not "
                        "match the per-image macro average."
                    )
                mode_metrics[mode] = payload_bpp
                record_files[mode] = files
            if record_files["actual"] != record_files["estimate"]:
                raise RuntimeError(f"{label}.{dataset} mode record order differs.")

            rate = _require_mapping(
                modes.get("rate_consistency"), f"{label}.{dataset}.rate_consistency"
            )
            assert_finite_tree(rate, f"{label}.{dataset}.rate_consistency")
            gap = relative_rate_gap_percent(
                mode_metrics["estimate"], mode_metrics["actual"]
            )
            if not math.isclose(
                float(rate.get("estimated_bpp", math.nan)),
                mode_metrics["estimate"],
                rel_tol=1e-12,
                abs_tol=1e-12,
            ) or not math.isclose(
                float(rate.get("actual_payload_bpp", math.nan)),
                mode_metrics["actual"],
                rel_tol=1e-12,
                abs_tol=1e-12,
            ):
                raise RuntimeError(f"{label}.{dataset} stored rate inputs are inconsistent.")
            if not math.isclose(
                float(rate.get("relative_gap_percent", math.nan)), gap, abs_tol=1e-9
            ):
                raise RuntimeError(f"{label}.{dataset} stored rate gap is inconsistent.")
            if float(rate.get("tolerance_percent", math.nan)) != tolerance:
                raise RuntimeError(f"{label}.{dataset} tolerance differs from the card.")
            if rate.get("passed") is not True or gap > tolerance:
                raise RuntimeError(
                    f"{label}.{dataset} rate gap {gap:.6f}% exceeds {tolerance:.6f}%."
                )
            point_summary[dataset] = {
                "images": len(expected),
                "actual_bpp": mode_metrics["actual"],
                "estimated_bpp": mode_metrics["estimate"],
                "gap_percent": gap,
            }
        summary[label] = point_summary
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("result", type=Path)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    config = load_config(args.config)
    result_path = resolve_project_path(args.result)
    with result_path.open("r", encoding="utf-8") as handle:
        result = json.load(handle)
    summary = validate_result(config, result)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
