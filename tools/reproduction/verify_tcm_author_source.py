"""One-time batched LIC author-source comparison."""

from __future__ import annotations

import argparse
import gc
import importlib
import importlib.util
import inspect
import json
import re
import sys
import types

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch

from PIL import Image
from torchvision.transforms import ToTensor

from compressai.checkpoints import extract_state_dict, load_standard_model, sha256_file
from compressai.evaluation.batch import card_points, write_result
from compressai.evaluation.image import list_images, pad_to_multiple, resolve_dataset
from compressai.model_config import load_config, resolve_project_path
from tools.checkpoints.prepare import count_payload_bytes

_AUTHOR_IMPORT_COMPAT: list[str] = []
_STF_ENTROPY_PARAMETER = re.compile(
    r"^(entropy_bottleneck)\._(matrix|bias|factor)(\d+)$"
)


def install_author_import_compat() -> None:
    """Provide removed CompressAI symbols needed by released author modules."""
    import compressai.models.priors as priors
    import compressai.ops as ops

    from compressai.entropy_models import GaussianConditional

    if not hasattr(ops, "ste_round"):
        ops.ste_round = lambda x: torch.round(x) - x.detach() + x  # type: ignore[attr-defined]
        _AUTHOR_IMPORT_COMPAT.append("compressai.ops.ste_round")
    if not hasattr(priors, "GaussianConditional"):
        priors.GaussianConditional = GaussianConditional  # type: ignore[attr-defined]
        _AUTHOR_IMPORT_COMPAT.append("compressai.models.priors.GaussianConditional")
    for module_name, symbol_name in (
        ("thop", "profile"),
        ("ptflops", "get_model_complexity_info"),
    ):
        if module_name in sys.modules:
            continue
        module = types.ModuleType(module_name)
        setattr(module, symbol_name, lambda *args, **kwargs: None)
        sys.modules[module_name] = module
        _AUTHOR_IMPORT_COMPAT.append(f"optional-import-stub:{module_name}")


def adapt_author_checkpoint_keys(
    model_class: type[torch.nn.Module],
    state_dict: Mapping[str, torch.Tensor],
) -> tuple[dict[str, torch.Tensor], list[str]]:
    """Translate checkpoint API-era names back to a released author module."""
    if model_class.__name__ != "SymmetricalTransFormer":
        return dict(state_dict), []

    plural = {"matrix": "matrices", "bias": "biases", "factor": "factors"}
    adapted: dict[str, torch.Tensor] = {}
    changed = False
    for key, value in state_dict.items():
        match = _STF_ENTROPY_PARAMETER.match(key)
        if match is None:
            adapted[key] = value
            continue
        module, kind, index = match.groups()
        adapted[f"{module}.{plural[kind]}.{index}"] = value
        changed = True
    return adapted, (["stf-entropy-parameter-api-names"] if changed else [])


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("--labels", nargs="+", default=None)
    parser.add_argument("--author-file", type=Path, required=True)
    parser.add_argument("--author-class", default="TCM")
    parser.add_argument(
        "--author-import-mode",
        choices=("auto", "direct", "package"),
        default="auto",
    )
    parser.add_argument("--dataset", default="Kodak")
    parser.add_argument("--result", type=Path, required=True)
    return parser.parse_args(argv)


def load_author_class(
    path: Path,
    class_name: str = "TCM",
    import_mode: str = "auto",
) -> type[torch.nn.Module]:
    install_author_import_compat()
    package_import = import_mode == "package" or (
        import_mode == "auto" and (path.parent / "__init__.py").is_file()
    )
    if package_import:
        sys.path.insert(0, str(path.parent.parent))
        module = importlib.import_module(f"{path.parent.name}.{path.stem}")
    else:
        sys.path.insert(0, str(path.parent))
        package_name = f"_caext_author_{path.parent.name}"
        package = types.ModuleType(package_name)
        package.__path__ = [str(path.parent)]  # type: ignore[attr-defined]
        package.__package__ = package_name
        sys.modules[package_name] = package
        spec = importlib.util.spec_from_file_location(
            f"{package_name}.{path.stem}",
            path,
        )
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot import author model from {path}.")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    model_class = getattr(module, class_name)
    if not issubclass(model_class, torch.nn.Module):
        raise TypeError(f"Author class {class_name!r} is not a torch module.")
    return model_class


def load_author_model(
    model_class: type[torch.nn.Module],
    config: Mapping[str, Any],
) -> tuple[torch.nn.Module, dict[str, Any]]:
    prepare = config.get("prepare")
    model_cfg = config.get("model")
    if not isinstance(prepare, Mapping) or not isinstance(model_cfg, Mapping):
        raise KeyError(
            "Resolved author-source point requires prepare and model mappings."
        )
    source = prepare.get("source")
    if not isinstance(source, Mapping):
        raise KeyError("Resolved author-source point has no raw source.")
    source_path = resolve_project_path(str(source["path"]))
    source_sha256 = sha256_file(source_path)
    if source_sha256 != str(source["sha256"]):
        raise RuntimeError("Raw author checkpoint hash mismatch.")
    checkpoint = torch.load(
        source_path,
        map_location="cpu",
        weights_only=bool(source.get("weights_only", True)),
    )
    state_dict = extract_state_dict(
        checkpoint,
        source.get("state_dict_key", "state_dict"),
    )
    state_dict = {
        key.removeprefix("module."): value for key, value in state_dict.items()
    }
    author_profile: list[str] = []
    if model_class.__name__ == "LICAutoencoder":
        kwargs = {
            "M": model_cfg["latent_channels"],
            "prop_slices": model_cfg["slice_proportions"],
            "ae_dim": model_cfg["encoder_dims"],
            "em_dim": model_cfg["em_hidden_channels"],
            "ae_layers": model_cfg["encoder_layers"],
            "em_layers": model_cfg["em_num_layers"],
            "cca_training": model_cfg["cca_training"],
        }
        constructor_metadata: Mapping[str, Any] = kwargs
        ignored_model_keys: list[str] = []
    elif model_class.__name__ == "MLICPlusPlus":
        card_cfg = config.get("card", {})
        if not isinstance(card_cfg, Mapping):
            raise TypeError("card must be a mapping for MLIC++ author loading.")
        variant = str(card_cfg.get("variant", ""))
        if variant == "mlicpp-2023-old":
            module = sys.modules[model_class.__module__]
            synthesis = importlib.import_module("modules.transform.synthesis")
            quantization = importlib.import_module("modules.transform.quantization")
            module.SynthesisTransform = synthesis.SynthesisTransformOld
            module.LatentResidualPrediction = quantization.LatentResidualPredictionOld
            author_profile.append(
                "mlicpp-2023:SynthesisTransformOld+LatentResidualPredictionOld"
            )
        author_config = {
            key: model_cfg[key] for key in ("N", "M", "context_window", "slice_num")
        }
        kwargs = {"config": types.SimpleNamespace(**author_config)}
        constructor_metadata = {"config": author_config}
        ignored_model_keys = []
    else:
        card_kwargs = {key: value for key, value in model_cfg.items() if key != "type"}
        signature = inspect.signature(model_class.__init__)
        accepts_extra = any(
            parameter.kind is inspect.Parameter.VAR_KEYWORD
            for parameter in signature.parameters.values()
        )
        kwargs = (
            card_kwargs
            if accepts_extra
            else {
                key: value
                for key, value in card_kwargs.items()
                if key in signature.parameters
            }
        )
        constructor_metadata = kwargs
        ignored_model_keys = sorted(
            key for key in model_cfg if key not in kwargs and key != "type"
        )
    state_dict, checkpoint_compat = adapt_author_checkpoint_keys(
        model_class,
        state_dict,
    )
    model = model_class(**kwargs).eval()
    model.load_state_dict(state_dict)
    model.update(force=True)
    return model, {
        "path": str(source_path),
        "sha256": source_sha256,
        "constructor_kwargs": constructor_metadata,
        "ignored_model_keys": ignored_model_keys,
        "checkpoint_compat": checkpoint_compat,
        "author_profile": author_profile,
    }


def tensor_delta(left: torch.Tensor, right: torch.Tensor, label: str) -> float:
    if not torch.isfinite(left).all() or not torch.isfinite(right).all():
        raise RuntimeError(f"Non-finite tensor at {label}.")
    if left.shape != right.shape:
        raise RuntimeError(f"Shape mismatch at {label}.")
    return float((left - right).abs().max().item())


def canonical_likelihoods(
    likelihoods: object,
    label: str,
) -> dict[str, torch.Tensor]:
    """Normalize released ``y_likelihoods`` keys to CompressAI's ``y`` API."""
    if not isinstance(likelihoods, Mapping):
        raise TypeError(f"Likelihoods at {label} must be a mapping.")
    canonical: dict[str, torch.Tensor] = {}
    for raw_key, value in likelihoods.items():
        if not isinstance(raw_key, str) or not isinstance(value, torch.Tensor):
            raise TypeError(f"Invalid likelihood entry at {label}.{raw_key}.")
        key = raw_key.removesuffix("_likelihoods")
        if key in canonical:
            raise RuntimeError(f"Duplicate canonical likelihood key at {label}.{key}.")
        canonical[key] = value
    return canonical


@torch.inference_mode()
def verify_point(
    label: str,
    config: Mapping[str, Any],
    author_class: type[torch.nn.Module],
    dataset: str,
) -> dict[str, Any]:
    device = torch.device("cuda")
    author, raw = load_author_model(author_class, config)
    standard = load_standard_model(config)
    author = author.to(device).eval()
    standard = standard.to(device).eval()

    eval_cfg = config.get("eval", {})
    if not isinstance(eval_cfg, Mapping):
        raise TypeError("eval must be a mapping.")
    dataset_name, dataset_root = resolve_dataset(config, dataset)
    images = list_images(dataset_root)
    multiple = int(eval_cfg.get("input_multiple", 128))
    min_input_size = int(eval_cfg.get("min_input_size", 0))
    padding = str(eval_cfg.get("padding", "symmetric"))
    padding_mode = str(eval_cfg.get("padding_mode", "constant"))
    to_tensor = ToTensor()
    maxima = {"forward": 0.0, "likelihood": 0.0, "actual": 0.0}
    overhead_bytes = []
    records = []

    for path in images:
        with Image.open(path) as image_file:
            image = to_tensor(image_file.convert("RGB")).unsqueeze(0).to(device)
        padded, _, _ = pad_to_multiple(
            image,
            multiple,
            min_input_size=min_input_size,
            padding=padding,
            padding_mode=padding_mode,
        )
        author_forward = author(padded)
        standard_forward = standard(padded)
        forward_delta = tensor_delta(
            author_forward["x_hat"], standard_forward["x_hat"], f"{path.name}.forward"
        )
        author_likelihoods = canonical_likelihoods(
            author_forward["likelihoods"],
            f"{path.name}.author.likelihoods",
        )
        standard_likelihoods = canonical_likelihoods(
            standard_forward["likelihoods"],
            f"{path.name}.standard.likelihoods",
        )
        if author_likelihoods.keys() != standard_likelihoods.keys():
            raise RuntimeError(
                f"Likelihood key mismatch at {path.name}: "
                f"author={sorted(author_likelihoods)}, "
                f"standard={sorted(standard_likelihoods)}."
            )
        likelihood_delta = 0.0
        for key in author_likelihoods:
            likelihood_delta = max(
                likelihood_delta,
                tensor_delta(
                    author_likelihoods[key],
                    standard_likelihoods[key],
                    f"{path.name}.likelihoods.{key}",
                ),
            )

        author_encoded = author.compress(padded)
        standard_encoded = standard.compress(padded)
        author_decoded = author.decompress(
            author_encoded["strings"], author_encoded["shape"]
        )["x_hat"]
        standard_decoded = standard.decompress(
            standard_encoded["strings"], standard_encoded["shape"]
        )["x_hat"]
        actual_delta = tensor_delta(
            author_decoded, standard_decoded, f"{path.name}.actual"
        )
        author_bytes = count_payload_bytes(author_encoded["strings"])
        standard_bytes = count_payload_bytes(standard_encoded["strings"])
        overhead = standard_bytes - author_bytes
        overhead_bytes.append(overhead)
        maxima["forward"] = max(maxima["forward"], forward_delta)
        maxima["likelihood"] = max(maxima["likelihood"], likelihood_delta)
        maxima["actual"] = max(maxima["actual"], actual_delta)
        records.append(
            {
                "file": str(path.relative_to(dataset_root)),
                "forward_max_abs": forward_delta,
                "likelihood_max_abs": likelihood_delta,
                "actual_max_abs": actual_delta,
                "author_payload_bytes": author_bytes,
                "standard_payload_bytes": standard_bytes,
                "standard_minus_author_bytes": overhead,
            }
        )

    load_cfg = config.get("load", {})
    standard_path = resolve_project_path(str(load_cfg["path"]))
    passed = all(value == 0.0 for value in maxima.values())
    return {
        "label": label,
        "run_id": config.get("run_id"),
        "device": "cuda",
        "raw": raw,
        "standard": {
            "path": str(standard_path),
            "sha256": sha256_file(standard_path),
        },
        "dataset": dataset_name,
        "num_images": len(records),
        "max_abs": maxima,
        "stream_identity_expected": False,
        "standard_minus_author_bytes": {
            "mean": sum(overhead_bytes) / len(overhead_bytes),
            "min": min(overhead_bytes),
            "max": max(overhead_bytes),
        },
        "passed": passed,
        "records": records,
    }


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if not torch.cuda.is_available():
        raise RuntimeError("Author-source comparison requires CUDA.")
    config = load_config(args.config)
    points = card_points(config, args.labels)
    author_class = load_author_class(
        args.author_file,
        args.author_class,
        args.author_import_mode,
    )
    output: dict[str, Any] = {
        "model_id": config.get("id"),
        "reference_type": "author-source-rerun",
        "author_file": str(args.author_file),
        "author_class": args.author_class,
        "author_import_mode": args.author_import_mode,
        "author_import_compat": list(_AUTHOR_IMPORT_COMPAT),
        "dataset": args.dataset,
        "labels": [label for label, _ in points],
        "points": {},
    }
    for label, point_config in points:
        try:
            output["points"][label] = verify_point(
                label, point_config, author_class, args.dataset
            )
        except Exception as error:
            output["points"][label] = {
                "label": label,
                "status": "failed",
                "error_type": type(error).__name__,
                "error": str(error),
                "passed": False,
            }
        write_result(args.result, output)
        point = output["points"][label]
        print(
            json.dumps(
                {
                    label: {
                        "passed": point.get("passed"),
                        "num_images": point.get("num_images"),
                        "max_abs": point.get("max_abs"),
                        "standard_minus_author_bytes": point.get(
                            "standard_minus_author_bytes"
                        ),
                        "error": point.get("error"),
                    }
                },
                indent=2,
            ),
            flush=True,
        )
        torch.cuda.empty_cache()
        gc.collect()
    if not all(point.get("passed") is True for point in output["points"].values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
