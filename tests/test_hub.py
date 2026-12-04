"""Hub loading contracts using small real checkpoints and no network access."""

import hashlib
import json

import pytest
import torch

from compressai.hub import from_pretrained
from compressai.models.google import FactorizedPrior


@pytest.fixture
def hub_snapshot(tmp_path, monkeypatch):
    import huggingface_hub

    model = FactorizedPrior(N=8, M=12).eval()
    model.update(force=True)
    definition = {"type": "compressai.models.google.FactorizedPrior", "N": 8, "M": 12}
    filename = "Test/model.caext.pth"
    checkpoint = tmp_path / filename
    checkpoint.parent.mkdir()
    torch.save(model.state_dict(), checkpoint)
    entry = {
        "file": filename,
        "bytes": checkpoint.stat().st_size,
        "sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "loading": [
            {
                "label": "q1",
                "model_id": "test",
                "run_id": "q1",
                "model": definition,
                "runtime": {},
            }
        ],
    }
    calls = []

    def download(**kwargs):
        calls.append(kwargs)
        return str(tmp_path)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", download)

    def save():
        (tmp_path / "manifest.json").write_text(json.dumps({"checkpoints": [entry]}))

    save()
    return filename, entry, calls, save


def test_hub_loads_actual_model_and_codes(hub_snapshot):
    filename, _, calls, _ = hub_snapshot
    model = from_pretrained("test/repo", filename, revision="frozen-release")
    assert not model.training
    x = torch.rand(1, 3, 64, 64)
    with torch.no_grad():
        coded = model.compress(x)
        decoded = model.decompress(coded["strings"], coded["shape"])["x_hat"]
    assert decoded.shape == x.shape
    assert torch.isfinite(decoded).all()
    assert calls[0]["allow_patterns"] == ["manifest.json", filename]
    assert calls[0]["revision"] == "frozen-release"


def test_shared_checkpoint_selects_runtime(hub_snapshot, monkeypatch):
    filename, entry, _, save = hub_snapshot
    recipe = dict(entry["loading"][0], label="q2", runtime={"quality": 2})
    entry["loading"].append(recipe)
    save()
    monkeypatch.setattr(
        FactorizedPrior,
        "configure_runtime",
        lambda self, r: setattr(self, "selected_quality", r["quality"]),
        raising=False,
    )
    model = from_pretrained("test/repo", filename, operating_point="q2")
    assert model.selected_quality == 2


def test_hub_rejects_manifest_size_mismatch(hub_snapshot):
    filename, entry, _, save = hub_snapshot
    entry["bytes"] = 1
    save()
    with pytest.raises(ValueError, match="size does not match"):
        from_pretrained("test/repo", filename)


def test_hub_rejects_external_model_code(hub_snapshot):
    filename, entry, _, save = hub_snapshot
    entry["loading"][0]["model"] = {"type": "os.system"}
    save()
    with pytest.raises(ValueError, match="installed CompressAI"):
        from_pretrained("test/repo", filename)


def test_hub_rejects_unknown_operating_point(hub_snapshot):
    filename, _, _, _ = hub_snapshot
    with pytest.raises(ValueError, match="Unknown operating point"):
        from_pretrained("test/repo", filename, operating_point="missing")


@pytest.mark.parametrize("path", ["../x.caext.pth", "/x.caext.pth", "Test/*.caext.pth"])
def test_hub_rejects_unsafe_filenames(path):
    with pytest.raises(ValueError, match="relative standard"):
        from_pretrained("test/repo", path)


@pytest.mark.parametrize("has_checksum", [True, False])
def test_repeated_hub_loading_does_not_hash_weights(
    hub_snapshot, monkeypatch, has_checksum
):
    import compressai.checkpoints as checkpoints

    filename, entry, _, save = hub_snapshot
    if not has_checksum:
        entry.pop("sha256")
    save()

    def forbidden(*args, **kwargs):
        raise AssertionError("Runtime loading must not hash the checkpoint")

    monkeypatch.setattr(checkpoints, "sha256_file", forbidden)
    for _ in range(2):
        assert not from_pretrained("test/repo", filename).training


def test_hub_keeps_strict_loading(hub_snapshot):
    filename, entry, _, save = hub_snapshot
    entry["loading"][0]["model"]["N"] = 9
    save()
    with pytest.raises(RuntimeError, match="size mismatch|incompatible"):
        from_pretrained("test/repo", filename)
