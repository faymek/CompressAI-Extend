"""Create a local venue-year model layout using links to standard checkpoints.

No checkpoint is moved, copied, loaded or uploaded. Names are independent of
runtime model paths. Re-running is safe; conflicting destinations are rejected.
"""

import json
import os

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    layout = json.loads((ROOT / "conf/weight-release-layout.json").read_text())
    output = ROOT / "weight-release"
    private_manifest = ROOT / "build/weight-release-manifest.json"
    previous = (
        json.loads(private_manifest.read_text()) if private_manifest.exists() else {}
    )
    known_exports = {e["file"]: e for e in previous.get("files", []) if e.get("export")}
    sources = sorted((ROOT / "weights").rglob("*.caext.pth"))
    exclusions = layout.get("excluded_sources", {})
    excluded_links = []
    for key in exclusions:
        source = ROOT / key
        relative = source.relative_to(ROOT / "weights")
        if ".." in relative.parts or relative.parts[0] == "raw":
            raise ValueError(f"Invalid excluded standard artifact: {key}")
        metadata = layout["folders"][relative.parts[0]]
        destination = Path(metadata["destination"]) / Path(*relative.parts[1:])
        if destination.is_absolute() or ".." in destination.parts:
            raise ValueError(f"Unsafe exclusion destination: {destination}")
        target = output / destination
        if target.is_symlink():
            if target.resolve() != source.resolve():
                raise FileExistsError(f"Conflicting excluded link: {target}")
            excluded_links.append(target)
        elif target.exists():
            raise FileExistsError(f"Refusing to remove non-symlink: {target}")
    entries, targets = [], set()
    # Preflight the complete mapping before making directories or links.
    for source in sources:
        relative = source.relative_to(ROOT / "weights")
        if (
            relative.parts[0] == "raw"
            or source.relative_to(ROOT).as_posix() in exclusions
        ):
            continue
        metadata = layout["folders"][relative.parts[0]]
        destination = Path(metadata["destination"]) / Path(*relative.parts[1:])
        if destination.is_absolute() or ".." in destination.parts:
            raise ValueError(f"Unsafe destination: {destination}")
        if destination in targets:
            raise ValueError(f"Duplicate destination: {destination}")
        targets.add(destination)
        target = output / destination
        exported = known_exports.get(destination.as_posix())
        if exported and not target.is_symlink() and target.is_file():
            from tools.checkpoints.export import file_identity

            if (
                exported["source"] != source.relative_to(ROOT).as_posix()
                or exported["export"]["source_identity"] != file_identity(source)
                or exported["export"]["output_identity"] != file_identity(target)
            ):
                raise FileExistsError(f"Changed exported destination: {target}")
        elif target.exists() or target.is_symlink():
            if not target.is_symlink() or target.resolve() != source.resolve():
                raise FileExistsError(f"Conflicting destination: {target}")
        if not source.is_file():
            raise FileNotFoundError(source)
        entries.append(
            {
                "file": destination.as_posix(),
                "source": source.relative_to(ROOT).as_posix(),
                "bytes": source.stat().st_size,
                "naming_evidence": metadata["evidence"],
                "note": metadata.get("note", ""),
                "release_status": "local-candidate-not-cleared",
                "sha256": None,
                **(exported or {}),
            }
        )
    if not entries:
        raise RuntimeError("No standard checkpoints found")
    for target in excluded_links:
        target.unlink()
    for entry in entries:
        target = output / entry["file"]
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists() and not target.is_symlink():
            target.symlink_to(os.path.relpath(ROOT / entry["source"], target.parent))
    manifest = {
        "schema_version": 1,
        "scope": "Local naming candidates only; validation and redistribution selection are separate.",
        "storage": "Relative symbolic links; uploader must read target bytes, not archive links.",
        "file_count": len(entries),
        "logical_bytes": sum(e["bytes"] for e in entries),
        "files": entries,
    }
    if all(e.get("export") for e in entries):
        manifest["storage"] = "Independent tensor-only PyTorch state dictionaries"
    private_manifest.parent.mkdir(parents=True, exist_ok=True)
    private_manifest.write_text(json.dumps(manifest, indent=2) + "\n")
    from tools.release.write_readmes import write_readmes

    write_readmes()
    print(
        f"Staged {len(entries)} standard files in {len({e["file"].split("/")[0] for e in entries})} model folders; "
        f"{manifest['logical_bytes'] / 2**30:.3f} GiB logical size; no copies/uploads."
    )


if __name__ == "__main__":
    main()
