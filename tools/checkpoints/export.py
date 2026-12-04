"""Export tensor-only release checkpoints, validate them, then record SHA-256.

Run from the repository root: python -m tools.checkpoints.export
Original standard checkpoints are read-only inputs. Each output is replaced
atomically, so an interrupted export can be resumed without following symlinks.
"""

from __future__ import annotations

import argparse
import gc
import json
import os

from pathlib import Path

import torch

from compressai.checkpoints import (
    extract_state_dict,
    load_model_state_dict,
    sha256_file,
    validate_standard_checkpoint,
)
from compressai.model_config import configure_model_runtime, instantiate_model

ROOT = Path(__file__).resolve().parents[2]


def write_json(path, value):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    os.replace(temporary, path)


def file_identity(path):
    stat = path.stat()
    return {"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns, "inode": stat.st_ino}


def export_checkpoint(source: Path, target: Path, recipes: list[dict]):
    """Preserve every tensor and state-dict metadata; verify a fresh reload."""
    if not recipes:
        raise ValueError("A release checkpoint requires a loading recipe")
    source_identity = file_identity(source)
    if target.exists() and not target.is_symlink() and target.samefile(source):
        raise ValueError("Release output must not alias the original file")
    if target.is_symlink() and target.resolve() != source.resolve():
        raise FileExistsError(f"Conflicting release link: {target}")
    checkpoint = torch.load(source, map_location="cpu", weights_only=True)
    for recipe in recipes:
        validate_standard_checkpoint(
            checkpoint,
            {
                "id": recipe["model_id"],
                "run_id": recipe["run_id"],
                "model": recipe["model"],
            },
        )
    state = extract_state_dict(checkpoint, "state_dict")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".exporting")
    try:
        torch.save(state, temporary)
        released = torch.load(temporary, map_location="cpu", weights_only=True)
        extract_state_dict(released, None)
        if state.keys() != released.keys():
            raise RuntimeError("Export changed state-dict keys")
        if getattr(state, "_metadata", None) != getattr(released, "_metadata", None):
            raise RuntimeError("Export changed PyTorch module metadata")
        for key, original in state.items():
            copied = released[key]
            if original.dtype != copied.dtype or original.shape != copied.shape:
                raise RuntimeError(f"Export changed tensor layout: {key}")
            # Byte comparison preserves NaNs and signed zeros as well.
            if not torch.equal(
                original.reshape(-1).view(torch.uint8),
                copied.reshape(-1).view(torch.uint8),
            ):
                raise RuntimeError(f"Export changed tensor bytes: {key}")
        definitions = {}
        for recipe in recipes:
            definitions.setdefault(
                json.dumps(recipe["model"], sort_keys=True), []
            ).append(recipe)
        for matching_recipes in definitions.values():
            model = instantiate_model({"model": matching_recipes[0]["model"]})
            load_model_state_dict(model, released, strict=True)
            for recipe in matching_recipes:
                if recipe.get("runtime"):
                    configure_model_runtime(
                        model, {"point": {"runtime": recipe["runtime"]}}
                    )
            del model
        if file_identity(source) != source_identity:
            raise RuntimeError("Original checkpoint changed during export")
        # os.replace replaces the symlink itself, never its source.
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
    return {
        "source_identity": source_identity,
        "output_identity": file_identity(target),
        "tensor_count": len(state),
        "loading_recipes": len(recipes),
        "tensor_bytes_equal": True,
        "strict_load": True,
        "module_metadata_preserved": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-count", type=int, default=202)
    phase = parser.add_mutually_exclusive_group()
    phase.add_argument(
        "--skip-hash",
        action="store_true",
        help="Export and validate before a separate coding check",
    )
    phase.add_argument(
        "--hash-only",
        action="store_true",
        help="Hash previously validated, unchanged exports",
    )
    args = parser.parse_args()
    torch.set_num_threads(2)
    private_path = ROOT / "build/weight-release-manifest.json"
    report_path = ROOT / "build/state-dict-export-validation.json"
    private = json.loads(private_path.read_text())
    public = json.loads((ROOT / "weight-release/manifest.json").read_text())
    entries = {entry["file"]: entry for entry in public["checkpoints"]}
    files = private["files"]
    if len(files) != args.expected_count or set(entries) != {e["file"] for e in files}:
        raise ValueError("Release inventory does not match the expected selection")
    report = (
        json.loads(report_path.read_text()) if report_path.exists() else {"files": {}}
    )
    report["complete"] = False
    failures = {}
    for index, entry in enumerate(files, 1):
        name = entry["file"]
        source, target = ROOT / entry["source"], ROOT / "weight-release" / name
        previous = report["files"].get(name)
        if (
            previous
            and not target.is_symlink()
            and target.exists()
            and previous["source_identity"] == file_identity(source)
            and previous["output_identity"] == file_identity(target)
            and previous.get("recipes") == entries[name]["loading"]
        ):
            result = previous
        else:
            if args.hash_only:
                raise RuntimeError(f"Export needs validation before hashing: {name}")
            try:
                result = export_checkpoint(source, target, entries[name]["loading"])
            except Exception as error:
                failures[name] = f"{type(error).__name__}: {error}"
                report["failures"] = failures
                write_json(report_path, report)
                print(
                    f"[{index}/{len(files)}] failed {name}: {failures[name]}",
                    flush=True,
                )
                gc.collect()
                continue
            result["recipes"] = entries[name]["loading"]
            report["files"][name] = result
            write_json(report_path, report)
        entry["bytes"] = result["output_identity"]["bytes"]
        entry["export"] = {
            key: result[key] for key in ("source_identity", "output_identity")
        }
        entry.pop("sha256", None)
        print(f"[{index}/{len(files)}] validated {name}", flush=True)
        gc.collect()
    report["failures"] = failures
    write_json(report_path, report)
    if failures:
        raise RuntimeError(
            f"{len(failures)} exports failed validation; no hashes computed. See {report_path}"
        )
    report["validation_complete"] = True
    if args.skip_hash:
        private["storage"] = "Independent tensor-only PyTorch state dictionaries"
        private["logical_bytes"] = sum(e["bytes"] for e in files)
        write_json(private_path, private)
        from tools.release.write_readmes import write_readmes

        write_readmes()
        write_json(report_path, report)
        print(f"Validated {len(files)} exports; hashes deferred", flush=True)
        return
    # Hashing starts only after every exported file passes validation.
    for index, entry in enumerate(files, 1):
        name = entry["file"]
        target = ROOT / "weight-release" / name
        result = report["files"][name]
        if target.is_symlink() or file_identity(target) != result["output_identity"]:
            raise RuntimeError(f"Export changed before hashing: {name}")
        digest = sha256_file(target)
        entry["sha256"] = digest
        result["sha256"] = digest
        write_json(report_path, report)
        print(f"[{index}/{len(files)}] hashed {name}", flush=True)
    private["storage"] = "Independent tensor-only PyTorch state dictionaries"
    private["logical_bytes"] = sum(e["bytes"] for e in files)
    write_json(private_path, private)
    from tools.release.write_readmes import write_readmes

    write_readmes()
    report["complete"] = True
    write_json(report_path, report)
    print(f"Complete: {len(files)} exports verified and hashed", flush=True)


if __name__ == "__main__":
    main()
