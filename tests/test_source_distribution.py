"""Source packages preserve their own revision, including inside another repo."""

import os
import shutil
import subprocess
import sys

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("git_location", ["absent", "parent", "checkout"])
def test_source_metadata_keeps_the_correct_revision(tmp_path, git_location):
    source = tmp_path / "source"
    package = source / "compressai"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    revision = "a" * 40
    (package / "version.py").write_text(
        f'__version__ = "1.2.9.dev0"\ngit_version = "{revision}"\n'
    )
    shutil.copy2(ROOT / "setup.py", source / "setup.py")
    (source / "pyproject.toml").write_text(
        '[project]\nname = "compressai"\nversion = "1.2.9.dev0"\n'
        '[tool.setuptools.packages.find]\ninclude = ["compressai*"]\n'
    )
    if git_location != "absent":
        git_root = source if git_location == "checkout" else tmp_path
        subprocess.run(["git", "init", "-q", str(git_root)], check=True)
        subprocess.run(
            [
                "git",
                "-c",
                "user.name=Package Test",
                "-c",
                "user.email=test@example.invalid",
                "commit",
                "--allow-empty",
                "-qm",
                "fixture",
            ],
            cwd=git_root,
            check=True,
        )
        if git_location == "checkout":
            revision = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=git_root, text=True
            ).strip()
    subprocess.run(
        [sys.executable, "setup.py", "--version"],
        cwd=source,
        env={**os.environ, "PYTHONPATH": ""},
        check=True,
        capture_output=True,
    )
    namespace = {}
    exec((package / "version.py").read_text(), namespace)
    assert namespace["git_version"] == revision
