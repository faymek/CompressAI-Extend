"""Evaluate a model YAML against one standard image dataset.

Example:
    uv run --no-sync python -m compressai.evaluation.image conf/plan/tcm-small.yaml --dataset Kodak --mode actual --device cuda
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

from compressai.checkpoints import (
    add_weight_arguments,
    evaluation_weight_options,
    load_evaluation_model,
)
from compressai.model_config import (
    expand_multi_run,
    load_config,
    resolve_project_path,
    select_multi_run,
)
from compressai.version import git_version as code_revision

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


def output_estimated_bits(output: Mapping[str, Any]) -> float | None:
    """Return an optional scalar model-rate estimate from a standard output.

    Most CompressAI models expose continuous likelihoods, which remain the
    default estimate below. Some research codecs expose an equivalent scalar
    likelihood estimate for a structured or progressive representation. They
    may expose ``estimated_bits`` without requiring a model-specific evaluator
    or payload-accounting branch; the card must document its semantics.
    """

    if "estimated_bits" not in output:
        return None
    value = output["estimated_bits"]
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            raise TypeError("estimated_bits must be a scalar.")
        value = value.item()
    if not isinstance(value, (float, int)):
        raise TypeError("estimated_bits must be a scalar number or tensor.")
    estimated_bits = float(value)
    if not math.isfinite(estimated_bits) or estimated_bits < 0:
        raise ValueError("estimated_bits must be finite and non-negative.")
    return estimated_bits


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
    run_group = parser.add_mutually_exclusive_group()
    run_group.add_argument(
        "--multi-run",
        action="store_true",
        help=(
            "Expand the plan's optional multi_run mapping. If the mapping is "
            "absent, evaluation remains a single run."
        ),
    )
    run_group.add_argument(
        "--run-label",
        help="Evaluate one named multi_run point without traversing the full curve.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=("Single-run JSON path, or a result directory when --multi-run is set."),
    )
    add_weight_arguments(parser)
    return parser.parse_args()


def select_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false.")
    return torch.device(requested)


def resolve_eval_device(
    requested: str,
    eval_config: Mapping[str, Any],
) -> torch.device:
    required = eval_config.get("required_device")
    if required is None:
        return select_device(requested)
    if required not in ("cpu", "cuda"):
        raise ValueError("eval.required_device must be 'cpu' or 'cuda'.")
    if requested not in ("auto", required):
        raise RuntimeError(
            f"This plan requires --device {required}; received --device {requested}."
        )
    return select_device(str(required))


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
    padding_mode: str = "constant",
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
    if padding_mode not in {"constant", "replicate"}:
        raise ValueError("eval.padding_mode must be 'constant' or 'replicate'.")
    right = padded_width - width - left
    bottom = padded_height - height - top
    return (
        F.pad(image, (left, right, top, bottom), mode=padding_mode),
        (height, width),
        (top, left),
    )


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def measure_quality(
    reconstruction: torch.Tensor,
    image: torch.Tensor,
    *,
    round_to_8bit: bool = False,
) -> dict[str, float]:
    if round_to_8bit:
        reconstruction = (reconstruction * 255.0).clamp(0, 255).round()
        image = (image * 255.0).clamp(0, 255).round()
        data_range = 255.0
    else:
        data_range = 1.0
    mse = F.mse_loss(reconstruction, image).item()
    normalized_mse = mse / (data_range * data_range)
    psnr = 100.0 if normalized_mse < 1e-10 else -10.0 * math.log10(normalized_mse)
    return {
        "psnr": psnr,
        "ms_ssim": ms_ssim(reconstruction, image, data_range=data_range).item(),
    }


@torch.inference_mode()
def evaluate_image(
    model: torch.nn.Module,
    image: torch.Tensor,
    *,
    multiple: int,
    min_input_size: int = 0,
    padding: str = "trailing",
    padding_mode: str = "constant",
    metric_round_to_8bit: bool = False,
    actual_coding_protocol: str = "standard",
    mode: str,
    device: torch.device,
) -> dict[str, float | int | list[int]]:
    image = image.unsqueeze(0).to(device)
    padded, original_size, crop_origin = pad_to_multiple(
        image,
        multiple,
        min_input_size=min_input_size,
        padding=padding,
        padding_mode=padding_mode,
    )
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    if mode == "actual":
        synchronize(device)
        start = time.perf_counter()
        if actual_coding_protocol == "standard":
            encoded = model.compress(padded)
        elif actual_coding_protocol == "file-container":
            encode_container = getattr(model, "compress_file_container", None)
            if not callable(encode_container):
                raise TypeError(
                    "file-container actual coding requires "
                    "model.compress_file_container(image, original_size)."
                )
            encoded = encode_container(padded, original_size)
            if not isinstance(encoded, bytes):
                raise TypeError("file-container actual coding must return bytes.")
        else:
            raise ValueError(
                "eval.actual_coding_protocol must be 'standard' or " "'file-container'."
            )
        synchronize(device)
        enc_seconds = time.perf_counter() - start

        synchronize(device)
        start = time.perf_counter()
        if actual_coding_protocol == "standard":
            reconstructed = model.decompress(encoded["strings"], encoded["shape"])[
                "x_hat"
            ]
            payload_bytes = count_payload_bytes(encoded["strings"])
        else:
            decode_container = getattr(model, "decompress_file_container", None)
            if not callable(decode_container):
                raise TypeError(
                    "file-container actual coding requires "
                    "model.decompress_file_container(payload)."
                )
            reconstructed = decode_container(encoded)
            payload_bytes = len(encoded)
        synchronize(device)
        dec_seconds = time.perf_counter() - start
        payload_bpp = payload_bytes * 8.0 / (original_size[0] * original_size[1])
    else:
        synchronize(device)
        start = time.perf_counter()
        estimate_container = getattr(model, "estimate_file_container", None)
        if actual_coding_protocol == "file-container" and callable(estimate_container):
            estimated = estimate_container(padded, original_size)
            if (
                not isinstance(estimated, tuple)
                or len(estimated) != 2
                or not isinstance(estimated[0], torch.Tensor)
            ):
                raise TypeError(
                    "file-container estimate requires model.estimate_file_container(image, "
                    "original_size) to return (reconstruction, estimated_bits)."
                )
            reconstructed, estimated_bits = estimated
            if not isinstance(estimated_bits, (float, int)):
                raise TypeError("file-container estimated_bits must be a scalar.")
            payload_bpp = float(estimated_bits) / (original_size[0] * original_size[1])
        else:
            output = model(padded)
            reconstructed = output["x_hat"]
            estimated_bits = output_estimated_bits(output)
            if estimated_bits is not None:
                payload_bpp = estimated_bits / (original_size[0] * original_size[1])
            else:
                payload_bpp = sum(
                    -torch.log2(likelihood).sum().item()
                    / (original_size[0] * original_size[1])
                    for likelihood in output["likelihoods"].values()
                )
        synchronize(device)
        elapsed = time.perf_counter() - start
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
    result.update(
        measure_quality(
            reconstructed,
            image,
            round_to_8bit=metric_round_to_8bit,
        )
    )
    if not all(
        math.isfinite(float(result[key])) for key in ("payload_bpp", "psnr", "ms_ssim")
    ):
        raise RuntimeError("Evaluation produced non-finite metrics.")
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


def evaluate_config(
    config: Mapping[str, Any], args: argparse.Namespace
) -> dict[str, Any]:
    dataset_name, dataset_root = resolve_dataset(config, args.dataset)
    images = list_images(dataset_root)
    if args.max_images is not None:
        if args.max_images <= 0:
            raise ValueError("--max-images must be positive.")
        images = images[: args.max_images]

    eval_cfg = config.get("eval", {})
    if not isinstance(eval_cfg, Mapping):
        raise TypeError("eval must be a mapping.")
    device = resolve_eval_device(args.device, eval_cfg)
    torch.backends.cudnn.enabled = True
    model, artifact = load_evaluation_model(config, **evaluation_weight_options(args))
    model = model.to(device).eval()
    multiple = int(eval_cfg.get("input_multiple", 64))
    if multiple <= 0:
        raise ValueError("eval.input_multiple must be positive.")
    min_input_size = int(eval_cfg.get("min_input_size", 0))
    if min_input_size < 0:
        raise ValueError("eval.min_input_size must be non-negative.")
    padding = str(eval_cfg.get("padding", "trailing"))
    padding_mode = str(eval_cfg.get("padding_mode", "constant"))
    metric_round_to_8bit = bool(eval_cfg.get("metric_round_to_8bit", False))
    actual_coding_protocol = str(eval_cfg.get("actual_coding_protocol", "standard"))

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
            padding_mode=padding_mode,
            metric_round_to_8bit=metric_round_to_8bit,
            actual_coding_protocol=actual_coding_protocol,
            mode=args.mode,
            device=device,
        )
        records.append({"file": str(path.relative_to(dataset_root)), **result})

    return {
        "artifact": artifact,
        "model_id": config.get("id"),
        "code_revision": code_revision,
        "run_id": config.get("run_id"),
        "dataset": dataset_name,
        "dataset_path": str(dataset_root),
        "mode": args.mode,
        "device": str(device),
        "num_images": len(records),
        "metrics": average_records(records),
        "records": records,
    }


def write_json(path: Path, value: Mapping[str, Any]) -> None:
    output_path = resolve_project_path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def summarize_multi_run(
    dataset: str,
    results: list[tuple[str, Mapping[str, Any]]],
) -> dict[str, Any]:
    metric_keys = sorted(
        {key for _, result in results for key in result.get("metrics", {})}
    )
    return {
        "dataset": dataset,
        "qualities": [label for label, _ in results],
        "model_ids": [result.get("model_id") for _, result in results],
        "run_ids": [result.get("run_id") for _, result in results],
        "results": {
            key: [result.get("metrics", {}).get(key) for _, result in results]
            for key in metric_keys
        },
    }


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    if args.run_label is not None:
        config = select_multi_run(config, args.run_label)
    expanded = expand_multi_run(config) if args.multi_run else []
    if expanded:
        results: list[tuple[str, Mapping[str, Any]]] = []
        for label, point_config in expanded:
            result = evaluate_config(point_config, args)
            results.append((label, result))
            if args.output is not None:
                write_json(args.output / f"q{label}" / f"{args.dataset}.json", result)
        summary = summarize_multi_run(args.dataset, results)
        if args.output is not None:
            write_json(args.output / f"{args.dataset}-summary.json", summary)
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return

    output = evaluate_config(config, args)
    if args.output is not None:
        write_json(args.output, output)
        console_output = {
            key: output[key]
            for key in (
                "model_id",
                "run_id",
                "dataset",
                "mode",
                "device",
                "num_images",
                "metrics",
            )
        }
    else:
        console_output = output
    print(json.dumps(console_output, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
