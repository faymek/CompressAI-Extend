# Project tools

Run these commands from the repository root with the model's required dependency
groups installed. Runtime model loading lives in `compressai.checkpoints` and
`compressai.hub`; evaluation lives in `compressai.evaluation`.

## Checkpoint preparation

```sh
uv run --no-sync python -m tools.checkpoints.prepare \
  conf/plan/tcm-small.yaml --run-label mse-l025 --device cuda
```

Preparation reads the raw file named by the configuration, applies its declared
converter, and writes a local standard checkpoint with conversion provenance.
Model converters are in `tools/checkpoints/converters/`.

## Weight release

```sh
uv run --no-sync python -m tools.release.stage_weights
uv run --no-sync python -m tools.checkpoints.export --skip-hash
uv run --no-sync python -m tools.release.validate \
  --files CVPR23-TCM/small-mse-l025.caext.pth
uv run --no-sync python -m tools.checkpoints.export --hash-only
```

Staging selects the current 202 artifacts and assigns publication folders.
Export creates independent state-dict files, verifies tensor bytes and strict
loading. After the coding check, `--hash-only` computes SHA-256 for unchanged,
validated exports. Original files remain unchanged. Re-running
staging preserves verified exports and checksums. Export resumes from its local
validation report after interruption.

The public manifest stores model construction, operating points and file
checksums. Local preparation provenance and export reports stay outside the
publication directory. See the [release guide](../docs/weight-release-layout.md).

Compare an exported checkpoint with its original through actual coding and
likelihood estimation on one Kodak image:

```sh
uv run --no-sync python -m tools.release.validate \
  --files CVPR23-TCM/small-mse-l025.caext.pth
```

This image check verifies the export workflow; full dataset evaluation uses
`python -m compressai.evaluation.batch`.

## Reproduction and inventory

- `tools.reproduction.count_parameters`: instantiate card architectures and count
  registered parameters without loading weights; writes `build/model-parameters.json`.
- `tools.reproduction.verify_model_zoo_source`: compare a model-zoo reference.
- `tools.reproduction.verify_tcm_author_source`: run author-source comparisons.
- `tools.reproduction.eval_source_passed`: evaluate labels that passed a source gate.
- `tools.release.inventory`: regenerate source-license declarations (`--check` checks freshness).

Use `python -m <module> --help` for each command's arguments.

Measured counts and the counting convention are listed in
[model parameter counts](../docs/model-parameters.md).

## Private Hugging Face candidate

Validate the frozen publication directory and every checkpoint SHA-256:

```sh
uv run --no-sync python -m tools.release.upload
```

After local acceptance and HF authentication, upload the exact selection:

```sh
uv run --no-sync hf auth login
uv run --no-sync python -m tools.release.upload --upload
```

The uploader requires a private target, verifies the remote inventory and freezes
`weights-v0.1.0-rc1` at the uploaded commit. It refuses public targets, unrelated
remote files and existing release tags. It never changes visibility to public.
Use the [release workflow](../docs/public-release-workflow.md) for acceptance and
code/weight version tracking.
