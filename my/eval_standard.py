"""Evaluate a model YAML against one standard image dataset.

Example:
    uv run python -m my.eval_standard conf/plan/tcm-small-mse-l025.yaml --dataset Kodak --mode actual --device cuda
"""

from __future__ import annotations

import argparse
import json
import math
import time

from collections.abc import Mapping
from pathlib import Path
from statistics import fmean
from typing import Any

import torch
import torch.nn.functional as F

from PIL import Image
from pytorch_msssim import ms_ssim
from torchvision.transforms import ToTensor

from my.model_zoo import load_config, load_standard_model, resolve_project_path


IMAGE_EXTENSIONS = {
    ".bmp",
    ".jpeg",
    ".jpg",
    ".pgm",
    ".png",
    ".ppm",
    ".tif",
    ".tiff",
    ".webp",
}


def count_payload_bytes(value: Any) -> int:
    if isinstance(value, bytes):
        return len(value)
    if isinstance(value, (list, tuple)):
        return sum(count_payload_bytes(item) for item in value)
    if isinstance(value, Mapping):
        return sum(count_payload_bytes(item) for item in value.values())
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "config", type=Path, help="Model YAML path, relative to repo root."
    )
    parser.add_argument(
        "--dataset", required=True, help="Dataset key from YAML or a local path."
    )
    parser.add_argument("--mode", choices=("actual", "estimate"), default="actual")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument(
        "--output", type=Path, default=None, help="Optional JSON result path."
    )
    return parser.parse_args()


def select_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false.")
    return torch.device(requested)


def resolve_dataset(config: Mapping[str, Any], value: str) -> tuple[str, Path]:
    eval_cfg = config.get("eval")
    datasets = eval_cfg.get("datasets") if isinstance(eval_cfg, Mapping) else None
    if isinstance(datasets, Mapping) and value in datasets:
        path = resolve_project_path(str(datasets[value]))
        return value, path
    path = resolve_project_path(value)
    return path.name, path


def list_images(root: Path) -> list[Path]:
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {root}")
    images = sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not images:
        raise FileNotFoundError(f"No supported images found under {root}")
    return images


def pad_to_multiple(
    image: torch.Tensor,
    multiple: int,
    *,
    min_input_size: int = 0,
    padding: str = "trailing",
) -> tuple[torch.Tensor, tuple[int, int], tuple[int, int]]:
    height, width = image.shape[-2:]
    if multiple <= 0:
        raise ValueError("input multiple must be positive.")
    if min_input_size < 0:
        raise ValueError("min_input_size must be non-negative.")
    minimum = math.ceil(min_input_size / multiple) * multiple
    padded_height = max(minimum, math.ceil(height / multiple) * multiple)
    padded_width = max(minimum, math.ceil(width / multiple) * multiple)
    if padding == "trailing":
        left = top = 0
    elif padding == "symmetric":
        left = (padded_width - width) // 2
        top = (padded_height - height) // 2
    else:
        raise ValueError("eval.padding must be 'trailing' or 'symmetric'.")
    right = padded_width - width - left
    bottom = padded_height - height - top
    return F.pad(image, (left, right, top, bottom)), (height, width), (top, left)


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def measure_quality(
    reconstruction: torch.Tensor, image: torch.Tensor
) -> dict[str, float]:
    mse = F.mse_loss(reconstruction, image).item()
    psnr = 100.0 if mse < 1e-10 else -10.0 * math.log10(mse)
    return {
        "psnr": psnr,
        "ms_ssim": ms_ssim(reconstruction, image, data_range=1.0).item(),
    }


@torch.inference_mode()
def evaluate_image(
    model: torch.nn.Module,
    image: torch.Tensor,
    *,
    multiple: int,
    min_input_size: int = 0,
    padding: str = "trailing",
    mode: str,
    device: torch.device,
) -> dict[str, float | int | list[int]]:
    image = image.unsqueeze(0).to(device)
    padded, original_size, crop_origin = pad_to_multiple(
        image,
        multiple,
        min_input_size=min_input_size,
        padding=padding,
    )
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    if mode == "actual":
        synchronize(device)
        start = time.perf_counter()
        encoded = model.compress(padded)
        synchronize(device)
        enc_seconds = time.perf_counter() - start

        synchronize(device)
        start = time.perf_counter()
        reconstructed = model.decompress(encoded["strings"], encoded["shape"])["x_hat"]
        synchronize(device)
        dec_seconds = time.perf_counter() - start
        payload_bpp = (
            count_payload_bytes(encoded["strings"])
            * 8.0
            / (original_size[0] * original_size[1])
        )
    else:
        synchronize(device)
        start = time.perf_counter()
        output = model(padded)
        synchronize(device)
        elapsed = time.perf_counter() - start
        reconstructed = output["x_hat"]
        payload_bpp = sum(
            -torch.log2(likelihood).sum().item() / (original_size[0] * original_size[1])
            for likelihood in output["likelihoods"].values()
        )
        enc_seconds = elapsed
        dec_seconds = 0.0

    top, left = crop_origin
    reconstructed = reconstructed[
        ..., top : top + original_size[0], left : left + original_size[1]
    ].clamp(0, 1)
    result: dict[str, float | int | list[int]] = {
        "payload_bpp": payload_bpp,
        "enc_seconds": enc_seconds,
        "dec_seconds": dec_seconds,
        "original_size": list(original_size),
        "padded_size": list(padded.shape[-2:]),
        "crop_origin": list(crop_origin),
    }
    result.update(measure_quality(reconstructed, image))
    if device.type == "cuda":
        result["peak_memory_bytes"] = torch.cuda.max_memory_allocated(device)
    return result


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


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    dataset_name, dataset_root = resolve_dataset(config, args.dataset)
    images = list_images(dataset_root)
    if args.max_images is not None:
        images = images[: args.max_images]

    device = select_device(args.device)
    eval_cfg = config.get("eval", {})
    cudnn_enabled = bool(eval_cfg.get("cudnn_enabled", True))
    torch.backends.cudnn.enabled = cudnn_enabled
    model = load_standard_model(config).to(device).eval()
    multiple = int(eval_cfg.get("input_multiple", 64))
    if multiple <= 0:
        raise ValueError("eval.input_multiple must be positive.")
    min_input_size = int(eval_cfg.get("min_input_size", 0))
    if min_input_size < 0:
        raise ValueError("eval.min_input_size must be non-negative.")
    padding = str(eval_cfg.get("padding", "trailing"))

    records = []
    to_tensor = ToTensor()
    for path in images:
        with Image.open(path) as source:
            image = to_tensor(source.convert("RGB"))
        result = evaluate_image(
            model,
            image,
            multiple=multiple,
            min_input_size=min_input_size,
            padding=padding,
            mode=args.mode,
            device=device,
        )
        records.append({"file": str(path.relative_to(dataset_root)), **result})

    output: dict[str, Any] = {
        "model_id": config.get("id"),
        "run_id": config.get("run_id"),
        "dataset": dataset_name,
        "dataset_path": str(dataset_root),
        "mode": args.mode,
        "device": str(device),
        "cudnn_enabled": cudnn_enabled,
        "num_images": len(records),
        "metrics": average_records(records),
        "records": records,
    }
    rendered = json.dumps(output, indent=2, ensure_ascii=False)
    print(rendered)
    if args.output is not None:
        output_path = resolve_project_path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
