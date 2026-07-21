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


def _rate_gap_acceptances(
    eval_cfg: Mapping[str, Any],
    expected_labels: list[str],
    expected_datasets: list[str],
) -> Mapping[str, Mapping[str, Mapping[str, Any]]]:
    """Return the card-local, explicit exceptions to the rate-gap gate.

    A result remains honest about its raw ``rate_consistency.passed`` value.
    This mapping only records a human acceptance of a known above-threshold
    problem for one label and one dataset; it cannot loosen the default gate
    for another point or card.
    """

    raw = eval_cfg.get("rate_gap_acceptances", {})
    acceptances = _require_mapping(raw, "eval.rate_gap_acceptances")
    unknown_labels = set(acceptances).difference(expected_labels)
    if unknown_labels:
        raise RuntimeError(
            "eval.rate_gap_acceptances contains labels not present in the card: "
            f"{sorted(unknown_labels)}."
        )

    parsed: dict[str, Mapping[str, Mapping[str, Any]]] = {}
    for label, value in acceptances.items():
        by_dataset = _require_mapping(value, f"eval.rate_gap_acceptances.{label}")
        unknown_datasets = set(by_dataset).difference(expected_datasets)
        if unknown_datasets:
            raise RuntimeError(
                f"eval.rate_gap_acceptances.{label} contains datasets not present "
                f"in the card: {sorted(unknown_datasets)}."
            )
        parsed[label] = {
            dataset: _require_mapping(
                acceptance,
                f"eval.rate_gap_acceptances.{label}.{dataset}",
            )
            for dataset, acceptance in by_dataset.items()
        }
    return parsed


def _validate_rate_gap_acceptance(
    acceptance: Mapping[str, Any],
    *,
    label: str,
    dataset: str,
    gap: float,
    tolerance: float,
    raw_passed: Any,
) -> str:
    """Validate a user decision without concealing the underlying problem."""

    if gap <= tolerance:
        raise RuntimeError(
            f"{label}.{dataset} has a rate-gap acceptance but its recomputed gap "
            f"{gap:.6f}% is within the {tolerance:.6f}% default tolerance."
        )
    if acceptance.get("user_accepted") is not True:
        raise RuntimeError(
            f"{label}.{dataset} rate-gap acceptance must set user_accepted=true."
        )
    observed_gap = float(acceptance.get("observed_relative_gap_percent", math.nan))
    if not math.isfinite(observed_gap) or not math.isclose(
        observed_gap, gap, abs_tol=1e-9
    ):
        raise RuntimeError(
            f"{label}.{dataset} accepted rate gap does not match the recomputed "
            f"value: card={observed_gap!r}, result={gap:.12f}."
        )
    issue = acceptance.get("issue")
    if not isinstance(issue, str) or not issue.strip():
        raise RuntimeError(
            f"{label}.{dataset} rate-gap acceptance needs a nonempty issue."
        )
    if raw_passed is not False:
        raise RuntimeError(
            f"{label}.{dataset} accepted rate gap must retain "
            "rate_consistency.passed=false."
        )
    return issue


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
        raise RuntimeError(
            "Integration result must cover full datasets (max_images=null)."
        )
    if result.get("model_id") != config.get("id"):
        raise RuntimeError("Result model_id does not match the card id.")
    if result.get("modes") != ["actual", "estimate"]:
        raise RuntimeError(
            "Integration result must contain actual then estimate modes."
        )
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
    acceptances = _rate_gap_acceptances(eval_cfg, expected_labels, expected_datasets)
    summary: dict[str, Any] = {}
    for label in expected_labels:
        expected_point = expected_points[label]
        point = _require_mapping(points[label], f"points.{label}")
        if "error" in point:
            raise RuntimeError(f"Point {label} failed: {point['error']}")
        if not str(point.get("device", "")).startswith("cuda"):
            raise RuntimeError(
                f"Point {label} did not run on CUDA: {point.get('device')}"
            )
        if point.get("run_id") != expected_point.get("run_id"):
            raise RuntimeError(f"Point {label} run_id does not match the card.")
        if point.get("model") != expected_point.get("model"):
            raise RuntimeError(f"Point {label} resolved model does not match the card.")
        if validate_artifacts:
            artifact = _require_mapping(
                point.get("artifact"), f"points.{label}.artifact"
            )
            expected_load = _require_mapping(
                expected_point.get("load"), f"card point {label}.load"
            )
            expected_artifact = resolve_project_path(
                str(expected_load["path"])
            ).resolve()
            received_artifact = Path(str(artifact.get("path"))).resolve()
            if received_artifact != expected_artifact:
                raise RuntimeError(
                    f"Point {label} artifact path does not match the card."
                )
            actual_hash = sha256_file(expected_artifact)
            if artifact.get("sha256") != actual_hash:
                raise RuntimeError(
                    f"Point {label} artifact SHA-256 is stale or incorrect."
                )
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
                    raise RuntimeError(
                        f"{label}.{dataset}.{mode}.records must be a list."
                    )
                if value.get("num_images") != len(records) or len(records) != len(
                    expected
                ):
                    raise RuntimeError(
                        f"{label}.{dataset}.{mode} image count mismatch: "
                        f"declared={value.get('num_images')}, records={len(records)}, "
                        f"expected={len(expected)}."
                    )
                files = [record.get("file") for record in records]
                if len(files) != len(set(files)) or set(files) != expected:
                    raise RuntimeError(
                        f"{label}.{dataset}.{mode} file coverage mismatch."
                    )
                assert_finite_tree(records, f"{label}.{dataset}.{mode}.records")
                metrics = _require_mapping(
                    value.get("metrics"), f"{label}.{dataset}.{mode}.metrics"
                )
                assert_finite_tree(metrics, f"{label}.{dataset}.{mode}.metrics")
                payload_bpp = float(metrics["payload_bpp"])
                if payload_bpp <= 0:
                    raise RuntimeError(
                        f"{label}.{dataset}.{mode} payload_bpp must be positive."
                    )
                record_bpp = fmean(float(record["payload_bpp"]) for record in records)
                if not math.isclose(
                    payload_bpp, record_bpp, rel_tol=1e-12, abs_tol=1e-12
                ):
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
                raise RuntimeError(
                    f"{label}.{dataset} stored rate inputs are inconsistent."
                )
            if not math.isclose(
                float(rate.get("relative_gap_percent", math.nan)), gap, abs_tol=1e-9
            ):
                raise RuntimeError(
                    f"{label}.{dataset} stored rate gap is inconsistent."
                )
            if float(rate.get("tolerance_percent", math.nan)) != tolerance:
                raise RuntimeError(
                    f"{label}.{dataset} tolerance differs from the card."
                )
            acceptance = acceptances.get(label, {}).get(dataset)
            if gap > tolerance:
                if acceptance is None:
                    raise RuntimeError(
                        f"{label}.{dataset} rate gap {gap:.6f}% exceeds "
                        f"{tolerance:.6f}%."
                    )
                issue = _validate_rate_gap_acceptance(
                    acceptance,
                    label=label,
                    dataset=dataset,
                    gap=gap,
                    tolerance=tolerance,
                    raw_passed=rate.get("passed"),
                )
                rate_gap_status = "user-accepted-problem"
            elif acceptance is not None:
                raise RuntimeError(
                    f"{label}.{dataset} has an unnecessary rate-gap acceptance."
                )
            elif rate.get("passed") is not True:
                raise RuntimeError(
                    f"{label}.{dataset} rate gap {gap:.6f}% did not pass the "
                    f"{tolerance:.6f}% default tolerance."
                )
            else:
                issue = None
                rate_gap_status = "passed"
            point_summary[dataset] = {
                "images": len(expected),
                "actual_bpp": mode_metrics["actual"],
                "estimated_bpp": mode_metrics["estimate"],
                "gap_percent": gap,
                "rate_gap_status": rate_gap_status,
                "rate_gap_issue": issue,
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
