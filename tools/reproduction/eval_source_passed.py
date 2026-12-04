"""Batch-evaluate only labels that passed a one-time source gate.

This is an integration-queue helper, not a model-card evaluation feature. It
keeps source provenance outside the card evaluator and delegates the actual
standard-artifact benchmark to ``compressai/evaluation/batch.py``.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys

from collections.abc import Mapping
from pathlib import Path
from typing import Any


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source_result", type=Path)
    parser.add_argument("config", type=Path)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument(
        "--require-reference-type",
        choices=("official-model-zoo", "author-source-rerun"),
        required=True,
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["Kodak", "CLIC20-pro-val", "Tecnick"],
    )
    parser.add_argument(
        "--mode", choices=("actual", "estimate", "both"), default="both"
    )
    return parser.parse_args(argv)


def source_passed_labels(source_result: Mapping[str, Any]) -> list[str]:
    points = source_result.get("points")
    if not isinstance(points, Mapping):
        raise KeyError("Source result must contain a points mapping.")
    declared = source_result.get("labels")
    if declared is None:
        labels = list(points)
    elif isinstance(declared, list) and all(
        isinstance(label, str) for label in declared
    ):
        labels = declared
    else:
        raise TypeError("Source result labels must be a list of strings.")
    missing = [label for label in labels if label not in points]
    if missing:
        raise KeyError(f"Source result is missing declared labels: {missing}")
    return [
        label
        for label in labels
        if isinstance(points[label], Mapping) and points[label].get("passed") is True
    ]


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    source_result = json.loads(args.source_result.read_text(encoding="utf-8"))
    reference_type = source_result.get("reference_type")
    if reference_type != args.require_reference_type:
        raise ValueError(
            "Source reference type mismatch: "
            f"expected={args.require_reference_type!r}, received={reference_type!r}."
        )
    labels = source_passed_labels(source_result)
    if not labels:
        print("No source-passed labels; skipping standard benchmark.", flush=True)
        return
    command = [
        sys.executable,
        "-m",
        "compressai.evaluation.batch",
        str(args.config),
        "--labels",
        *labels,
        "--datasets",
        *args.datasets,
        "--mode",
        args.mode,
        "--result",
        str(args.result),
    ]
    subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
