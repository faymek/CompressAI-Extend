"""Validate a frozen release locally, then upload it to a private HF model repo.

Default: local validation only. Use --upload after HF authentication is ready.
This command never makes a repository public and never replaces an existing tag.
"""

from __future__ import annotations

import argparse
import hashlib
import json

from pathlib import Path, PurePosixPath


def validate_release(folder: Path, expected_count: int = 202) -> list[str]:
    manifest = json.loads((folder / "manifest.json").read_text())
    if manifest.get("format") != "compressai-extend/state-dict-v1":
        raise ValueError("Unsupported published manifest format")
    entries = manifest["checkpoints"]
    if len(entries) != expected_count:
        raise ValueError("Checkpoint count does not match the frozen selection")
    names = set()
    for entry in entries:
        name = entry["file"]
        relative = PurePosixPath(name)
        if (
            relative.is_absolute()
            or ".." in relative.parts
            or "\\" in name
            or not name.endswith(".caext.pth")
        ):
            raise ValueError("Unsafe release checkpoint path")
        if name in names:
            raise ValueError("Duplicate release checkpoint")
        names.add(name)
        path = folder / name
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Release checkpoint must be an independent file: {name}")
        if path.stat().st_size != entry["bytes"]:
            raise ValueError(f"Checkpoint size mismatch: {name}")
        with path.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        if digest != entry["sha256"]:
            raise ValueError(f"Checkpoint SHA-256 mismatch: {name}")
        if not entry.get("loading"):
            raise ValueError(f"Checkpoint has no loading recipe: {name}")
    actual = {p.relative_to(folder).as_posix() for p in folder.rglob("*.caext.pth")}
    if actual != names:
        raise ValueError("Publication folder contains unselected checkpoints")
    cards = {p.relative_to(folder).as_posix() for p in folder.rglob("README.md")}
    notice_names = {"LICENSE", "LICENSE.txt", "COPYING", "NOTICE", "NOTICE.txt"}
    notices = {
        p.relative_to(folder).as_posix()
        for p in folder.rglob("*")
        if p.is_file() and p.name in notice_names
    }
    return sorted(names | cards | notices | {"manifest.json"})


def upload_private(api, folder: Path, repo_id: str, tag: str, files: list[str]):
    """Upload a validated payload without publishing or overwriting frozen releases."""
    from huggingface_hub.errors import RepositoryNotFoundError

    try:
        info = api.model_info(repo_id)
    except RepositoryNotFoundError:
        api.create_repo(repo_id, repo_type="model", private=True, exist_ok=True)
        info = api.model_info(repo_id)
    if not info.private:
        raise RuntimeError("Refusing to upload: the target repository is public")
    refs = api.list_repo_refs(repo_id, repo_type="model")
    if any(item.name == tag for item in refs.tags):
        raise RuntimeError(
            f"Release tag already exists; select a new release tag: {tag}"
        )
    existing = {item.rfilename for item in info.siblings or []}
    unexpected = existing - set(files) - {".gitattributes"}
    if unexpected:
        raise RuntimeError(
            "Target repository contains unrelated files; no files were uploaded"
        )
    api.upload_large_folder(
        repo_id,
        folder,
        repo_type="model",
        private=True,
        allow_patterns=files,
        num_workers=4,
        print_report_every=60,
    )
    info = api.model_info(repo_id, files_metadata=True)
    if not info.private:
        raise RuntimeError("Target repository lost private visibility during upload")
    remote = {item.rfilename for item in info.siblings or []}
    if not set(files).issubset(remote):
        raise RuntimeError("Remote file inventory is incomplete")
    manifest = json.loads((folder / "manifest.json").read_text())
    entries = {e["file"]: e for e in manifest["checkpoints"]}
    for item in info.siblings or []:
        if item.rfilename not in entries:
            continue
        expected = entries[item.rfilename]
        if item.size != expected["bytes"]:
            raise RuntimeError(f"Remote checkpoint size mismatch: {item.rfilename}")
        lfs = getattr(item, "lfs", None)
        sha = getattr(lfs, "sha256", None) if lfs else None
        if sha and sha != expected["sha256"]:
            raise RuntimeError(f"Remote checkpoint SHA-256 mismatch: {item.rfilename}")
    api.create_tag(repo_id, tag=tag, revision=info.sha, repo_type="model")
    return info.sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path("weight-release"))
    parser.add_argument("--repo-id", default="faymek/CompressAI-Extend")
    parser.add_argument("--tag", default="weights-v0.1.0-rc1")
    parser.add_argument(
        "--upload",
        action="store_true",
        help="Upload to a private repository after local validation",
    )
    args = parser.parse_args()
    files = validate_release(args.folder)
    print(
        f"Validated 202 checkpoint SHA-256 values; {len(files)} publication files",
        flush=True,
    )
    if not args.upload:
        print("Local validation complete; no network changes made")
        return
    from huggingface_hub import HfApi

    revision = upload_private(HfApi(), args.folder, args.repo_id, args.tag, files)
    print(f"Private release uploaded: {args.repo_id} at {revision}; tag {args.tag}")


if __name__ == "__main__":
    main()
