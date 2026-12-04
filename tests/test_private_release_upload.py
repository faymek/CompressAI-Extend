"""Local integrity and private-only publication contracts; no network calls."""

import hashlib
import json

from types import SimpleNamespace

import pytest

from tools.release.upload import upload_private, validate_release


@pytest.fixture
def payload(tmp_path):
    path = tmp_path / "Test/model.caext.pth"
    path.parent.mkdir()
    path.write_bytes(b"validated-model-state")
    entry = {
        "file": "Test/model.caext.pth",
        "bytes": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "loading": [{"label": "q1"}],
    }
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {"format": "compressai-extend/state-dict-v1", "checkpoints": [entry]}
        )
    )
    (tmp_path / "README.md").write_text("# Test")
    return tmp_path, entry


def test_release_validation_detects_corruption_and_unselected_files(payload):
    root, entry = payload
    assert entry["file"] in validate_release(root, 1)
    (root / "extra.caext.pth").write_bytes(b"unselected")
    with pytest.raises(ValueError, match="unselected"):
        validate_release(root, 1)
    (root / "extra.caext.pth").unlink()
    (root / entry["file"]).write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="mismatch"):
        validate_release(root, 1)


@pytest.mark.parametrize("state", ["public", "existing-tag"])
def test_private_upload_refuses_public_target_or_frozen_tag(payload, state):
    root, _ = payload

    class API:
        def model_info(self, *args, **kwargs):
            return SimpleNamespace(private=state != "public", siblings=[])

        def list_repo_refs(self, *args, **kwargs):
            return SimpleNamespace(tags=[SimpleNamespace(name="frozen")])

        def upload_large_folder(self, *args, **kwargs):
            raise AssertionError("No upload should occur")

    with pytest.raises(RuntimeError, match="public|already exists"):
        upload_private(API(), root, "test/repo", "frozen", [])


def test_private_upload_verifies_inventory_then_tags_exact_commit(payload):
    root, entry = payload
    calls = []
    (root / "Test/COPYING").write_text("Original reference-package license")
    files = validate_release(root, 1)
    assert "Test/COPYING" in files
    siblings = [
        SimpleNamespace(
            rfilename=n,
            size=entry["bytes"],
            lfs=SimpleNamespace(sha256=entry["sha256"]),
        )
        for n in files
    ]

    class API:
        uploaded = False

        def model_info(self, *args, **kwargs):
            return SimpleNamespace(
                private=True, siblings=siblings if self.uploaded else [], sha="a" * 40
            )

        def list_repo_refs(self, *args, **kwargs):
            return SimpleNamespace(tags=[])

        def upload_large_folder(self, *args, **kwargs):
            assert kwargs["private"] is True and kwargs["allow_patterns"] == files
            calls.append("upload")
            self.uploaded = True

        def create_tag(self, *args, **kwargs):
            assert kwargs["revision"] == "a" * 40
            calls.append("tag")

    assert upload_private(API(), root, "test/repo", "frozen", files) == "a" * 40
    assert calls == ["upload", "tag"]


def test_release_validation_rejects_same_size_corruption(payload):
    root, entry = payload
    (root / entry["file"]).write_bytes(b"x" * entry["bytes"])
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        validate_release(root, 1)
