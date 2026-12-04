"""Shared fixtures for published-checkpoint evaluation contracts."""

import hashlib
import json

import pytest
import torch
import yaml

from PIL import Image

from compressai.model_config import load_config
from compressai.models.google import FactorizedPrior


@pytest.fixture
def published_card(tmp_path, monkeypatch):
    import huggingface_hub

    import tools.checkpoints.prepare

    torch.set_num_threads(2)
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    filename = "Test/model.caext.pth"
    checkpoint = snapshot / filename
    checkpoint.parent.mkdir()
    model = FactorizedPrior(N=8, M=12).eval()
    model.update(force=True)
    torch.save(model.state_dict(), checkpoint)
    definition = {"type": "compressai.models.google.FactorizedPrior", "N": 8, "M": 12}
    entry = {
        "file": filename,
        "bytes": checkpoint.stat().st_size,
        "sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "loading": [
            {
                "label": q,
                "model_id": "test",
                "run_id": q,
                "model": definition,
                "runtime": {"quality": n},
            }
            for n, q in enumerate(("q1", "q2"), 1)
        ],
    }
    manifest = snapshot / "manifest.json"
    manifest.write_text(json.dumps({"checkpoints": [entry]}))
    calls = []

    def download(**kwargs):
        calls.append(kwargs)
        return str(snapshot)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", download)
    monkeypatch.setattr(
        FactorizedPrior,
        "configure_runtime",
        lambda self, runtime: setattr(self, "selected_quality", runtime["quality"]),
        raising=False,
    )

    def forbidden(*args, **kwargs):
        raise AssertionError("Public evaluation must not prepare raw checkpoints")

    monkeypatch.setattr(tools.checkpoints.prepare, "prepare_config", forbidden)
    dataset = tmp_path / "images"
    dataset.mkdir()
    Image.new("RGB", (163, 161), color=(32, 64, 128)).save(dataset / "example.png")
    config = {
        "id": "test",
        "model": definition,
        "load": {
            "default": "q1",
            "prepare_pretrained": True,
            "hub": {"repo_id": "test/repo", "filename": filename},
        },
        "multi_run": {
            q: {
                "standard": str(tmp_path / "missing" / (q + ".pth")),
                "runtime": {"quality": n},
            }
            for n, q in enumerate(("q1", "q2"), 1)
        },
        "eval": {
            "required_device": "cpu",
            "input_multiple": 64,
            "padding": "symmetric",
            "datasets": {"example": str(dataset)},
        },
    }
    path = tmp_path / "card.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    return load_config(path), snapshot, manifest, entry, calls, path
