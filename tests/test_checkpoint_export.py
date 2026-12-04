"""Tensor-only export must preserve coder state and original artifacts."""

import json

from pathlib import Path

import pytest
import torch

from compressai.checkpoints import load_release_model, sha256_file
from compressai.models.google import FactorizedPrior
from tools.checkpoints.export import export_checkpoint


def test_export_preserves_original_buffers_and_module_metadata(tmp_path):
    original = tmp_path / "original.pth"
    model = FactorizedPrior(N=8, M=12).eval()
    model.update(force=True)
    state = model.state_dict()
    recipe = {
        "model_id": "test",
        "run_id": "q1",
        "label": "q1",
        "model": {"type": "compressai.models.google.FactorizedPrior", "N": 8, "M": 12},
        "runtime": {},
    }
    torch.save(
        {
            "format": "compressai-extend/v1",
            "state_dict": state,
            "meta": {**recipe, "source": {"path": "private-path"}},
        },
        original,
    )
    identity = original.stat()
    original_hash = sha256_file(original)
    target = tmp_path / "release.pth"
    target.symlink_to(original)
    result = export_checkpoint(original, target, [recipe])
    assert not target.is_symlink()
    assert not target.samefile(original)
    assert sha256_file(original) == original_hash
    assert original.stat().st_mtime_ns == identity.st_mtime_ns
    released = torch.load(target, weights_only=True)
    assert released._metadata == state._metadata
    assert all(isinstance(v, torch.Tensor) for v in released.values())
    assert "meta" not in released and "state_dict" not in released
    assert any(k.endswith("_quantized_cdf") for k in released)
    assert result["strict_load"] and result["tensor_bytes_equal"]
    loaded = load_release_model(
        target,
        {
            "bytes": target.stat().st_size,
            "sha256": sha256_file(target),
            "loading": [recipe],
        },
    )
    for key, tensor in state.items():
        assert torch.equal(tensor, loaded.state_dict()[key])


def test_export_refuses_to_overwrite_original(tmp_path):
    source = tmp_path / "source.pth"
    source.write_bytes(b"original")
    with pytest.raises(ValueError, match="alias"):
        export_checkpoint(source, source, [{}])
    assert source.read_bytes() == b"original"


def test_failed_strict_load_blocks_publication_and_hashing(tmp_path, monkeypatch):
    from tools.checkpoints import export

    recipe = {
        "label": "q1",
        "model_id": "test",
        "run_id": "q1",
        "model": {"type": "compressai.models.google.FactorizedPrior", "N": 8, "M": 12},
        "runtime": {},
    }
    source = tmp_path / "weights/test.pth"
    source.parent.mkdir()
    torch.save(
        {
            "format": "compressai-extend/v1",
            "state_dict": {"wrong": torch.zeros(1)},
            "meta": recipe,
        },
        source,
    )
    target = tmp_path / "weight-release/test.caext.pth"
    target.parent.mkdir()
    target.symlink_to(source)
    build = tmp_path / "build"
    build.mkdir()
    (build / "weight-release-manifest.json").write_text(
        json.dumps({"files": [{"file": target.name, "source": "weights/test.pth"}]})
    )
    (target.parent / "manifest.json").write_text(
        json.dumps({"checkpoints": [{"file": target.name, "loading": [recipe]}]})
    )
    monkeypatch.setattr(export, "ROOT", tmp_path)
    monkeypatch.setattr("sys.argv", ["export", "--expected-count", "1"])
    hashes = []
    monkeypatch.setattr(export, "sha256_file", lambda p: hashes.append(p))
    with pytest.raises(RuntimeError, match="no hashes computed"):
        export.main()
    assert hashes == []
    assert target.is_symlink() and target.resolve() == source
    report = json.loads((build / "state-dict-export-validation.json").read_text())
    assert not report["complete"]
    assert target.name in report["failures"]
    assert not (target.parent / (target.name + ".exporting")).exists()
