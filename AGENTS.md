# Development commands

Use UV for this repository. Python 3.12 is required.

- Install the selected environment with `uv sync --locked --no-default-groups --group eval --group test` and the model group when needed.
- Run Python, tests and tools with `uv run --no-sync ...` after installation.
- Build distributions with `uv build`. Setuptools remains the build backend.
- CPU CI uses `uv venv` and `uv pip` with an explicit CPU PyTorch index; it does not use the CUDA lock as a CPU lock.
- Keep checkpoint conversion separate from normal evaluation. Published weights load through the manifest.
- Preserve the model card's clamp, rounding, padding and rate-accounting protocol.
- Evaluation reports failures directly; there is no separate result-validation command.
- Full-file checksum verification belongs to preparation and release acceptance; normal loading and evaluation do not recompute checkpoint hashes.
