"""Load standard CompressAI-Extend checkpoints from a Hugging Face model repo."""

from __future__ import annotations

import json
import re

from pathlib import Path, PurePosixPath

import torch


def from_pretrained(
    repo_id: str,
    filename: str,
    *,
    operating_point: str | None = None,
    revision: str | None = None,
    device: str | torch.device = "cpu",
    cache_dir: str | Path | None = None,
    local_files_only: bool = False,
) -> torch.nn.Module:
    """Download, cache and load one model using its published manifest recipe.

    ``operating_point`` selects a configured rate setting for shared weights.
    When omitted, the first published setting is selected. ``revision`` may pin
    a repository commit. Only the manifest and selected checkpoint are fetched.
    """
    model, _ = _load_pretrained(
        repo_id,
        filename,
        operating_point=operating_point,
        revision=revision,
        device=device,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
    )
    return model


def _load_pretrained(
    repo_id,
    filename,
    *,
    operating_point=None,
    revision=None,
    device="cpu",
    cache_dir=None,
    local_files_only=False,
    snapshot_dir=None,
    expected_config=None,
):
    path = PurePosixPath(filename)
    if (
        path.is_absolute()
        or ".." in path.parts
        or "\\" in filename
        or re.search(r"[\*?\[\]]", filename)
        or not filename.endswith(".caext.pth")
    ):
        raise ValueError("filename must be a relative standard-checkpoint path")
    if snapshot_dir is None:
        try:
            from huggingface_hub import snapshot_download
        except ImportError as exc:
            raise ImportError(
                "Hub loading requires: uv pip install huggingface-hub"
            ) from exc
        snapshot = Path(
            snapshot_download(
                repo_id=repo_id,
                repo_type="model",
                revision=revision,
                allow_patterns=["manifest.json", filename],
                cache_dir=cache_dir,
                local_files_only=local_files_only,
            )
        )
    else:
        snapshot = Path(snapshot_dir).resolve()
    manifest = json.loads((snapshot / "manifest.json").read_text())
    if (
        manifest.get("format", "compressai-extend/state-dict-v1")
        != "compressai-extend/state-dict-v1"
    ):
        raise ValueError("Unsupported published manifest format")
    matches = [e for e in manifest.get("checkpoints", []) if e.get("file") == filename]
    if len(matches) != 1:
        raise ValueError("Checkpoint must have exactly one published manifest entry")
    entry = matches[0]
    from compressai.checkpoints import load_release_model

    if operating_point is None:
        operating_point = entry.get("default_operating_point")
    candidates = [
        recipe
        for recipe in entry.get("loading", [])
        if operating_point is None or recipe["label"] == operating_point
    ]
    if expected_config is not None and candidates:
        from compressai.model_config import model_definition

        recipe = candidates[0]
        for key, expected in (
            ("model_id", expected_config.get("id")),
            ("run_id", expected_config.get("run_id")),
            ("model", model_definition(expected_config)),
            ("runtime", (expected_config.get("point") or {}).get("runtime", {})),
        ):
            if recipe.get(key, {} if key == "runtime" else None) != expected:
                raise ValueError(
                    f"Published recipe {key} does not match the model card"
                )
    model = load_release_model(
        snapshot / filename, entry, operating_point=operating_point, device=device
    )
    commit = snapshot.name if re.fullmatch(r"[0-9a-f]{40}", snapshot.name) else revision
    artifact = {
        "source": "hub" if snapshot_dir is None else "snapshot",
        "path": str((snapshot / filename).resolve()),
        "manifest": str((snapshot / "manifest.json").resolve()),
        "sha256": entry.get("sha256"),
        "repo_id": repo_id,
        "filename": filename,
        "revision": commit,
        "requested_revision": revision,
        "operating_point": candidates[0]["label"] if candidates else operating_point,
    }
    return model, artifact
