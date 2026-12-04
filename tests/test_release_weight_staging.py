"""Publication exclusions must never remove or silently re-add source weights."""

import json

from pathlib import Path

import pytest

from tools.release import stage_weights as stage_release_weights
from tools.release import write_readmes as write_release_readmes


@pytest.fixture
def staging_tree(tmp_path, monkeypatch):
    (tmp_path / "conf").mkdir()
    sources = tmp_path / "weights/test"
    sources.mkdir(parents=True)
    (sources / "old.caext.pth").write_bytes(b"preserve-old")
    (sources / "current.caext.pth").write_bytes(b"preserve-current")
    output = tmp_path / "weight-release/CVPR25-Test"
    output.mkdir(parents=True)
    (output / "old.caext.pth").symlink_to(sources / "old.caext.pth")
    (tmp_path / "conf/weight-release-layout.json").write_text(
        json.dumps(
            {
                "folders": {"test": {"destination": "CVPR25-Test", "evidence": "test"}},
                "excluded_sources": {
                    "weights/test/old.caext.pth": {"reason": "superseded"}
                },
            }
        )
    )
    monkeypatch.setattr(stage_release_weights, "ROOT", tmp_path)
    monkeypatch.setattr(write_release_readmes, "write_readmes", lambda: None)
    return tmp_path, sources, output


def test_exclusion_is_idempotent_and_preserves_source(staging_tree):
    root, source, output = staging_tree
    stage_release_weights.main()
    stage_release_weights.main()
    assert not (output / "old.caext.pth").is_symlink()
    assert (source / "old.caext.pth").read_bytes() == b"preserve-old"
    assert (output / "current.caext.pth").samefile(source / "current.caext.pth")
    manifest = json.loads((root / "build/weight-release-manifest.json").read_text())
    assert [e["source"] for e in manifest["files"]] == [
        "weights/test/current.caext.pth"
    ]


def test_refuses_regular_file_in_exclusion_target(staging_tree):
    _, source, output = staging_tree
    target = output / "old.caext.pth"
    target.unlink()
    target.write_bytes(b"unrelated-file")
    with pytest.raises(FileExistsError, match="non-symlink"):
        stage_release_weights.main()
    assert target.read_bytes() == b"unrelated-file"
    assert (source / "old.caext.pth").read_bytes() == b"preserve-old"


def test_refuses_excluded_link_to_another_file(staging_tree):
    _, source, output = staging_tree
    target = output / "old.caext.pth"
    target.unlink()
    target.symlink_to(source / "current.caext.pth")
    with pytest.raises(FileExistsError, match="Conflicting excluded link"):
        stage_release_weights.main()
    assert target.is_symlink()


def test_restaging_preserves_export_and_checksum(staging_tree):
    from tools.checkpoints.export import file_identity

    root, source, output = staging_tree
    stage_release_weights.main()
    target = output / "current.caext.pth"
    target.unlink()
    target.write_bytes(b"exported-tensors")
    private_path = root / "build/weight-release-manifest.json"
    manifest = json.loads(private_path.read_text())
    entry = manifest["files"][0]
    entry["bytes"] = target.stat().st_size
    entry["sha256"] = "verified-digest"
    entry["export"] = {
        "source_identity": file_identity(source / "current.caext.pth"),
        "output_identity": file_identity(target),
    }
    private_path.write_text(json.dumps(manifest))
    stage_release_weights.main()
    regenerated = json.loads(private_path.read_text())["files"][0]
    assert regenerated["sha256"] == "verified-digest"
    assert regenerated["bytes"] == len(b"exported-tensors")
    assert target.read_bytes() == b"exported-tensors"
    assert not target.is_symlink()
    target.write_bytes(b"changed-export")
    with pytest.raises(FileExistsError, match="Changed exported"):
        stage_release_weights.main()
