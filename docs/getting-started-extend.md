# Load and evaluate pretrained models

Use Python 3.12 and install CompressAI-Extend from the source release matching
the weight release. From the checkout root, install the evaluator and the model's
dependency group. For LALIC:

```sh
uv sync --locked --no-default-groups --group eval --group lic-lalic
```

Use a CUDA toolkit compatible with the installed PyTorch build when compiling
model-specific CUDA extensions. See [model runtimes](lic-runtime-environments.md).

## Load from Hugging Face

```python
from compressai.hub import from_pretrained

model = from_pretrained(
    "faymek/CompressAI-Extend",
    "CVPR25-LALIC/mse-l0018.caext.pth",
    device="cuda",
    revision="weights-v0.1.0-rc1",
)
```

The loader fetches the selected checkpoint and manifest from one Hub snapshot,
checks the file size, strictly loads the model and switches it to evaluation
mode. For shared weights, select the card's label with `operating_point`.
Pass `revision` to pin a weight commit, or `local_files_only=True` to use the cache.

## Evaluate Kodak

Place Kodak images in `data/Kodak/` and run both actual and estimated rates:

```sh
uv run --no-sync python -m compressai.evaluation.batch \
  conf/plan/lalic-mse.yaml --labels mse-l0018 --datasets Kodak --mode both \
  --result results/lalic-kodak.json
```

This command uses the published state dictionary directly. The model card supplies
the operating point, input sizing, padding, metrics and payload counting protocol.
The result records the resolved weight revision, manifest path and the SHA-256
declared in the manifest.
Failed points remain visible in the result, later points continue, and the command
returns a nonzero exit status if any point or coding mode fails.

For a diagnostic image check, add `--max-images 1`. Omit this option for a complete
dataset result. To evaluate the whole curve, omit `--labels`.

## Evaluate your own image folder

The image evaluator accepts either a dataset key or a folder path:

```sh
uv run --no-sync python -m compressai.evaluation.image \
  conf/plan/lalic-mse.yaml --run-label mse-l0018 \
  --dataset /path/to/images --mode actual --device cuda --output results/images.json
```

For likelihood-estimated rate, use `--mode estimate`. Both commands apply the
same model-card image protocol.

## Reproducible and offline runs

Add `--revision <weights-commit>` to pin weights. The compatible source commit
is recorded with the weight release; use that code revision when comparing results.
A complete local Hub snapshot can be used without a download:

```sh
uv run --no-sync python -m compressai.evaluation.batch \
  conf/plan/lalic-mse.yaml --labels mse-l0018 --datasets Kodak --mode both \
  --weights /path/to/snapshot --result results/lalic-offline.json
```

## Development checkpoints

Checkpoint preparation is a separate development tool. `tools.checkpoints.prepare`
reads the raw author artifact declared by a card and preserves conversion
provenance in a local standard checkpoint. Select these files with `--weights local`
when diagnosing an integration. Published checkpoints contain the complete direct
state dictionary; construction and operating points are defined by the manifest.
See the [tool guide](../tools/README.md) for conversion and release commands.
