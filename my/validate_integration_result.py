"""Validate pointwise source evidence and the complete standard benchmark."""

from __future__ import annotations

import argparse
import json
import math

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from my.eval_standard import list_images, resolve_dataset
from my.eval_v3 import assert_finite_tree, card_points
from my.model_zoo import load_config, resolve_project_path, sha256_file
from my.validate_eval_v3_result import validate_result
from my.verify_model_zoo_source import (
    source_gate_passed,
    verify_reference_code_identity,
)


def _mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise RuntimeError(f"{label} must be a mapping.")
    return value


def _kodak_files(config: Mapping[str, Any]) -> set[str]:
    _, root = resolve_dataset(config, "Kodak")
    return {str(path.relative_to(root)) for path in list_images(root)}


def _check_file_and_hash(
    evidence: Mapping[str, Any], expected_path: Path, expected_hash: str | None, label: str
) -> str:
    received_path = Path(str(evidence.get("path"))).resolve()
    expected_path = expected_path.resolve()
    if received_path != expected_path:
        raise RuntimeError(f"{label} path does not match the materialized card.")
    actual_hash = sha256_file(expected_path)
    if expected_hash is not None and actual_hash != expected_hash:
        raise RuntimeError(f"{label} live SHA-256 does not match card provenance.")
    if evidence.get("sha256") != actual_hash:
        raise RuntimeError(f"{label} evidence SHA-256 is stale or incorrect.")
    return actual_hash


def validate_source_result(
    config: Mapping[str, Any],
    source: Mapping[str, Any],
    *,
    require_reference_type: str,
    expected_files: set[str] | None = None,
    validate_hashes: bool = True,
    validate_code_identity: bool = True,
) -> dict[str, Any]:
    expected_points = dict(card_points(config, None))
    labels = list(expected_points)
    if source.get("model_id") != config.get("id"):
        raise RuntimeError("Source model_id does not match the card id.")
    if source.get("reference_type") != require_reference_type:
        raise RuntimeError(
            f"Source reference type mismatch: expected={require_reference_type!r}, "
            f"received={source.get('reference_type')!r}."
        )
    if source.get("dataset") != "Kodak":
        raise RuntimeError("Source gate must cover Kodak.")
    if source.get("labels") != labels:
        raise RuntimeError("Source labels do not match the complete card.")
    points = _mapping(source.get("points"), "source.points")
    if list(points) != labels:
        raise RuntimeError("Source point keys do not match the complete card.")
    expected_files = _kodak_files(config) if expected_files is None else expected_files

    code_identity = None
    if require_reference_type == "official-model-zoo" and validate_code_identity:
        code_identity = verify_reference_code_identity(config)
        recorded_identity = source.get("code_identity")
        if recorded_identity is not None and recorded_identity != code_identity:
            raise RuntimeError("Recorded source code identity differs from the live audit.")

    summary = {}
    record_to_max = {
        "forward_reconstruction_max_abs": "forward_reconstruction",
        "likelihood_max_abs": "likelihood",
        "actual_reconstruction_max_abs": "actual_reconstruction",
    }
    for label, point_config in expected_points.items():
        point = _mapping(points[label], f"source.points.{label}")
        if point.get("passed") is not True:
            raise RuntimeError(f"Source point {label} is not passed.")
        if point.get("run_id") != point_config.get("run_id"):
            raise RuntimeError(f"Source point {label} run_id does not match the card.")
        if point.get("device") != "cuda" or point.get("dataset") != "Kodak":
            raise RuntimeError(f"Source point {label} did not use CUDA Kodak protocol.")
        records = point.get("records")
        if not isinstance(records, list):
            raise RuntimeError(f"Source point {label} records must be a list.")
        if point.get("num_images") != len(records) or len(records) != len(expected_files):
            raise RuntimeError(f"Source point {label} image count is incomplete.")
        files = [record.get("file") for record in records]
        if len(files) != len(set(files)) or set(files) != expected_files:
            raise RuntimeError(f"Source point {label} file coverage mismatch.")
        assert_finite_tree(records, f"source.{label}.records")

        state = _mapping(point.get("state"), f"source.{label}.state")
        if state.get("exact") is not True or state.get("mismatch_count") != 0:
            raise RuntimeError(f"Source point {label} state dict is not exact.")
        maxima = _mapping(point.get("max_abs"), f"source.{label}.max_abs")
        assert_finite_tree(maxima, f"source.{label}.max_abs")
        recomputed_maxima = {
            target: max(float(record[source_key]) for record in records)
            for source_key, target in record_to_max.items()
        }
        for key, value in recomputed_maxima.items():
            if not math.isclose(float(maxima.get(key, math.nan)), value, abs_tol=1e-12):
                raise RuntimeError(f"Source point {label} {key} maximum is inconsistent.")
        stream_mismatches = sum(record.get("streams_equal") is not True for record in records)
        shape_mismatches = sum(record.get("shape_equal") is not True for record in records)
        if point.get("stream_mismatch_count") != stream_mismatches:
            raise RuntimeError(f"Source point {label} stream mismatch count is inconsistent.")
        if point.get("shape_mismatch_count") != shape_mismatches:
            raise RuntimeError(f"Source point {label} shape mismatch count is inconsistent.")

        repeat_maxima = point.get("standard_repeat_max_abs")
        repeat_streams = int(point.get("standard_repeat_stream_mismatch_count", 0))
        repeat_shapes = int(point.get("standard_repeat_shape_mismatch_count", 0))
        recomputed_passed, passed_by = source_gate_passed(
            state_exact=True,
            stream_mismatches=stream_mismatches,
            shape_mismatches=shape_mismatches,
            maxima={key: float(value) for key, value in maxima.items()},
            repeat_maxima=(
                {key: float(value) for key, value in repeat_maxima.items()}
                if isinstance(repeat_maxima, Mapping)
                else None
            ),
            repeat_stream_mismatches=repeat_streams,
            repeat_shape_mismatches=repeat_shapes,
        )
        if not recomputed_passed:
            raise RuntimeError(f"Source point {label} fails the recomputed source gate.")
        recorded_passed_by = point.get("passed_by")
        if recorded_passed_by is not None and recorded_passed_by != passed_by:
            raise RuntimeError(f"Source point {label} passed_by is inconsistent.")

        raw_hash = standard_hash = None
        if validate_hashes:
            prepare = _mapping(point_config.get("prepare"), f"card point {label}.prepare")
            source_cfg = _mapping(prepare.get("source"), f"card point {label}.source")
            raw_hash = _check_file_and_hash(
                _mapping(point.get("raw"), f"source.{label}.raw"),
                resolve_project_path(str(source_cfg["path"])),
                str(source_cfg["sha256"]),
                f"Source point {label} raw",
            )
            load_cfg = _mapping(point_config.get("load"), f"card point {label}.load")
            standard_hash = _check_file_and_hash(
                _mapping(point.get("standard"), f"source.{label}.standard"),
                resolve_project_path(str(load_cfg["path"])),
                None,
                f"Source point {label} standard",
            )
        summary[label] = {
            "images": len(records),
            "passed_by": passed_by,
            "max_abs": dict(maxima),
            "raw_sha256": raw_hash,
            "standard_sha256": standard_hash,
        }
    return {"reference_type": require_reference_type, "code_identity": code_identity, "points": summary}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("source_result", type=Path)
    parser.add_argument("benchmark_result", type=Path)
    parser.add_argument(
        "--require-reference-type",
        choices=("official-model-zoo", "author-source-rerun"),
        required=True,
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    config = load_config(args.config)
    with args.source_result.open("r", encoding="utf-8") as handle:
        source = json.load(handle)
    with args.benchmark_result.open("r", encoding="utf-8") as handle:
        benchmark = json.load(handle)
    output = {
        "source": validate_source_result(
            config, source, require_reference_type=args.require_reference_type
        ),
        "benchmark": validate_result(config, benchmark),
    }
    print(json.dumps(output, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
