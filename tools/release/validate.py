"""Compare original and exported weights through the CUDA image evaluator.

This is a diagnostic image check, not a full-dataset reproduction benchmark.
Run after export: python -m tools.release.validate --files CVPR23-TCM/small-mse-l025.caext.pth
"""

from __future__ import annotations

import argparse
import gc
import json
import math

from pathlib import Path

import torch

from PIL import Image
from torchvision.transforms import ToTensor

from compressai.checkpoints import load_release_model, load_standard_model
from compressai.evaluation.image import evaluate_image, list_images
from compressai.model_config import expand_multi_run, load_config
from tools.checkpoints.export import write_json

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--files", nargs="+", required=True)
    parser.add_argument("--image", type=Path, default=ROOT / "data/Kodak")
    parser.add_argument(
        "--output", type=Path, default=ROOT / "build/release-coding-validation.json"
    )
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(0)
    device = torch.device("cuda")
    image_path = list_images(args.image)[0] if args.image.is_dir() else args.image
    image = ToTensor()(Image.open(image_path).convert("RGB"))
    manifest = json.loads((ROOT / "weight-release/manifest.json").read_text())
    private = json.loads((ROOT / "build/weight-release-manifest.json").read_text())
    entries = {e["file"]: e for e in manifest["checkpoints"]}
    sources = {e["file"]: e["source"] for e in private["files"]}
    configs = {}
    for path in sorted((ROOT / "conf/plan").glob("*.yaml")):
        config = load_config(path)
        for label, point in (
            expand_multi_run(config)
            if config.get("multi_run")
            else [(config.get("run_id", "default"), config)]
        ):
            source = point.get("load", {}).get("path")
            if source:
                configs[(source, point.get("run_id"), str(label))] = point
    report = (
        json.loads(args.output.read_text())
        if args.output.exists()
        else {"image": str(image_path), "files": {}}
    )
    for name in args.files:
        entry = entries[name]
        path = ROOT / "weight-release" / name
        if path.is_symlink():
            raise RuntimeError(f"Checkpoint has not been exported: {name}")
        # During a resumed export, public sizes are committed at the end.
        entry = {**entry, "bytes": path.stat().st_size}
        entry.pop("sha256", None)
        records = []
        recipes = entry["loading"]
        selected = [recipes[0]]
        if recipes[-1].get("runtime") != recipes[0].get("runtime"):
            selected.append(recipes[-1])
        for recipe in selected:
            config = configs[(sources[name], recipe["run_id"], recipe["label"])]
            cfg = config.get("eval", {})
            settings = dict(
                multiple=int(cfg.get("input_multiple", 64)),
                min_input_size=int(cfg.get("min_input_size", 0)),
                padding=cfg.get("padding", "trailing"),
                padding_mode=cfg.get("padding_mode", "constant"),
                metric_round_to_8bit=bool(cfg.get("metric_round_to_8bit", False)),
                actual_coding_protocol=cfg.get("actual_coding_protocol", "standard"),
                device=device,
            )
            outputs = {}
            for kind in ("original", "release"):
                model = (
                    load_standard_model(config).to(device).eval()
                    if kind == "original"
                    else load_release_model(
                        path, entry, operating_point=recipe["label"], device=device
                    )
                )
                with torch.inference_mode():
                    outputs[kind] = {
                        mode: evaluate_image(model, image, mode=mode, **settings)
                        for mode in ("actual", "estimate")
                    }
                del model
                gc.collect()
                torch.cuda.empty_cache()
            checked = []
            differences = {}
            for mode in ("actual", "estimate"):
                for key in ("psnr", "ms_ssim", "payload_bpp"):
                    value = outputs["original"][mode][key]
                    released_value = outputs["release"][mode][key]
                    if not (math.isfinite(value) and math.isfinite(released_value)):
                        raise RuntimeError(
                            f"Non-finite evaluation metric: {name} {mode} {key}"
                        )
                    tolerance = {"psnr": 1e-4, "ms_ssim": 1e-6, "payload_bpp": 1e-6}[
                        key
                    ]
                    if mode == "actual" and key == "payload_bpp":
                        tolerance = 0
                    delta = abs(value - released_value)
                    differences[f"{mode}.{key}"] = delta
                    if delta > tolerance:
                        raise RuntimeError(
                            f"Changed evaluation metric: {name} {mode} {key}: {value} vs {released_value}, delta={delta}"
                        )
                    checked.append(f"{mode}.{key}")
            if not checked:
                raise RuntimeError(
                    "Evaluator returned no comparable quality/rate metrics"
                )
            records.append(
                {
                    "operating_point": recipe["label"],
                    "metrics_checked": checked,
                    "absolute_differences": differences,
                    "results": outputs,
                }
            )
        report["files"][name] = records
        write_json(args.output, report)
        print(f"Passed actual+estimate: {name}", flush=True)


if __name__ == "__main__":
    main()
