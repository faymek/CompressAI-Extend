"""Count registered parameters for the architectures declared in model cards."""

from __future__ import annotations

import argparse
import gc
import json

from pathlib import Path

import torch

from compressai.model_config import (
    expand_multi_run,
    instantiate_model,
    load_config,
    model_definition,
)

ROOT = Path(__file__).resolve().parents[2]


def count_parameters(paths: list[Path]) -> dict:
    architectures = {}
    cards = []
    for path in paths:
        config = load_config(path)
        points = expand_multi_run(config) or [(config.get("run_id", "default"), config)]
        counts = {}
        for label, point in points:
            definition = model_definition(point)
            key = json.dumps(definition, sort_keys=True)
            if key not in architectures:
                try:
                    model = instantiate_model(point)
                    try:
                        result = {
                            "parameters": sum(p.numel() for p in model.parameters()),
                            "trainable_parameters": sum(
                                p.numel() for p in model.parameters() if p.requires_grad
                            ),
                        }
                    finally:
                        del model
                except Exception as error:
                    result = {"error": f"{type(error).__name__}: {error}"}
                gc.collect()
                architectures[key] = {"model": definition, **result}
                value = result.get("parameters", result.get("error"))
                print(f"{config['id']} / {label}: {value}", flush=True)
            result = architectures[key]
            counts[str(label)] = {k: v for k, v in result.items() if k != "model"}
        cards.append(
            {
                "config": path.relative_to(ROOT).as_posix()
                if path.is_relative_to(ROOT)
                else str(path),
                "id": config["id"],
                "status": config.get("status"),
                "points": counts,
            }
        )
    return {
        "definition": "sum(p.numel() for p in model.parameters())",
        "scope": "All registered parameters, including frozen parameters; shared parameters counted once; buffers excluded.",
        "architectures": list(architectures.values()),
        "cards": cards,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("configs", nargs="*", type=Path)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "build/model-parameters.json"
    )
    args = parser.parse_args()
    torch.set_num_threads(2)
    paths = args.configs or sorted((ROOT / "conf/plan").glob("*.yaml"))
    report = count_parameters([p.resolve() for p in paths])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    failed = sum("error" in row for row in report["architectures"])
    print(
        f"Counted {len(report['architectures']) - failed} architectures across "
        f"{len(report['cards'])} cards; {failed} failed."
    )
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
