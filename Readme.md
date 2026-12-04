# CompressAI-Extend

A research extension of [CompressAI](https://github.com/InterDigitalInc/CompressAI)
for learned image compression: model-card configurations, checkpoint
normalization, actual-coding evaluation and explicit reproduction boundaries.
The Python import remains `compressai`; the distribution metadata also remains
`compressai` for compatibility. Use a dedicated environment rather than installing
alongside another CompressAI checkout.

**Release preparation:** this checkout includes integrations with unresolved or
restricted third-party terms. It is not yet a cleared public release candidate.
See [third-party review](docs/third-party-notices.md) before redistributing code
or weights. The [original upstream introduction](docs/upstream-readme.md) is
retained as background; its installation and support claims are not Extend's.

## Environment and installation

Supported project Python: **3.12**. Core dependencies require PyTorch >=2.7,<3.
A C++17 compiler is required to build the native entropy coders. Some models
also need a matching CUDA toolkit and optional native extensions.

From the root of your CompressAI-Extend checkout:

```sh
uv sync --locked --no-default-groups --group eval
uv run --no-sync python -c "import compressai; print(compressai.__version__)"
```

This uses the repository's locked CUDA 12.8 Torch index. A CUDA-enabled Torch
wheel does not require a GPU for CPU operations. For a separate CPU environment:

```sh
uv venv --python 3.12 .venv-cpu
uv pip install --python .venv-cpu/bin/python torch==2.7.1 torchvision==0.22.1 \
  --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv-cpu/bin/python -e '.[test]' pyyaml bd-metric
```

CPU installation does not imply CPU support for every integrated model. The
[model runtime guide](docs/lic-runtime-environments.md) lists optional groups
and native boundaries. Do not install all extras to run the core toolkit.

## Model coverage and evidence

- Browse self-contained model cards in [`conf/plan/`](conf/plan/).
- Check the objective, quality labels, `card.reproduction`, known issues and
  `card.runtime` fields before choosing a card.
- Browse [test coverage by model](docs/model-test-coverage.md) for loading, coding,
  dataset and source-comparison evidence.
- Browse [measured parameter counts](docs/model-parameters.md) for all model cards
  and operating points that use different architectures.
- Consult [reproduction results](docs/reproduction-results.md) for measured
  results and their reference/protocol boundaries.
- Consult the [source/license inventory](docs/third-party-inventory.json) for
  local declarations; these are not confirmed redistribution permissions.

`integrated` describes an operational integration, not automatic equivalence to
an author's implementation, paper SOTA, or permission to redistribute assets.

## Load weights from Hugging Face

Once the weight repository is published, load a model directly:

```python
from compressai.hub import from_pretrained

model = from_pretrained(
    "faymek/CompressAI-Extend",
    "CVPR25-LALIC/mse-l0018.caext.pth",
    device="cuda",
    revision="weights-v0.1.0-rc1",
)
```

The loader downloads and caches the selected checkpoint and model definition.
Use `device="cuda"` for GPU execution, `operating_point` for a configured shared-
weight rate setting, and `revision` to pin a Hub release. No manual YAML parsing
or local checkpoint-path editing is required.

## Evaluate published models

Install the evaluation dependencies and the selected model group:

```sh
uv sync --locked --no-default-groups --group eval --group lic-lalic
```

Put Kodak images in `data/Kodak/`, then run:

```sh
uv run --no-sync python -m compressai.evaluation.batch \
  conf/plan/lalic-mse.yaml --labels mse-l0018 --datasets Kodak --mode both \
  --result results/lalic-kodak.json
```

The model card selects the published checkpoint, operating point, padding and
metric protocol. The evaluator downloads and caches the weights, checks their
size, loads them strictly, and runs actual coding and likelihood estimation. Batch failures are
recorded per point and cause a nonzero exit status after the remaining points run.

Use `--revision <weights-commit>` to pin an evaluation. A downloaded Hub snapshot
can be evaluated offline with `--weights /path/to/snapshot`. `--weights local`
selects the original preparation artifacts for development. The public workflow
uses the released state dictionaries and does not run checkpoint conversion.

For another model, use its card and dependency group from the
[runtime guide](docs/lic-runtime-environments.md). `--max-images 1` is a diagnostic
check. Full-card evaluation runs all selected points and complete datasets.
See the [loading and evaluation guide](docs/getting-started-extend.md).

## Project structure

- `compressai/checkpoints.py`: strict checkpoint loading and manifest-based loading.
- `compressai/model_config.py`: model-card parsing and operating-point selection.
- `compressai/evaluation/`: image evaluation and card batches.
- `tools/checkpoints/`: preparation, tensor-only export and model converters.
- `tools/reproduction/`: source comparisons and integration checks.
- `tools/release/`: release selection, model-card generation and inventory checks.

See the [tool command guide](tools/README.md) for preparation, export and validation.

Published checkpoints contain only the PyTorch state dictionary. Model structure,
operating points and SHA-256 checksums are stored in the release manifest.
Original checkpoints and conversion provenance stay in the local preparation
workflow. See the [weight-release guide](docs/weight-release-layout.md).

## Development checks

```sh
uv sync --locked --no-default-groups --group eval --group test
uv run --no-sync pytest -q tests/test_public_evaluation.py tests/test_hub.py \
  tests/test_private_release_upload.py \
  tests/test_ops.py tests/test_eval_standard.py \
  tests/test_eval_v3.py tests/test_model_zoo_multi_run.py tests/test_source_distribution.py
uv run --no-sync python -m tools.release.inventory --check
```

These are core/contract checks, not a full model-zoo benchmark.
UV is the supported environment manager; dependencies are declared in
`pyproject.toml` and locked in `uv.lock`. See the
[release checklist](docs/release-readiness.md) for remaining acceptance work.

## Attribution and license boundaries

Upstream CompressAI is developed by InterDigital AI Lab; its copyright and
BSD-3-Clause-Clear notice are retained in [LICENSE](LICENSE). Third-party
components retain their own terms, including possible non-commercial limits.
Cite the original model papers as well as CompressAI when using their methods.
See [CONTRIBUTING.md](CONTRIBUTING.md) for contribution requirements.

```bibtex
@article{begaint2020compressai,
  title={CompressAI: a PyTorch library and evaluation platform for end-to-end compression research},
  author={Bégaint, Jean and Racapé, Fabien and Feltman, Simon and Pushparaja, Akshay},
  year={2020},
  journal={arXiv preprint arXiv:2011.03029}
}
```
