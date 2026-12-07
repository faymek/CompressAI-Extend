# CompressAI-Extend

Learned image compression models, Hugging Face weight loading and actual-coding
evaluation, built on [CompressAI](https://github.com/InterDigitalInc/CompressAI).

The release selection contains **202 checkpoints across 41 configurations**, with
**441 operating points**. Methods include LALIC, TinyLIC, TCM, GLIC and CMIC.

Pretrained weights: [faymek/CompressAI-Extend on Hugging Face](https://huggingface.co/faymek/CompressAI-Extend).
See the [release status](docs/public-release-acceptance.md) for validated coverage.

## Model coverage

- [Model coverage, weights and licenses](docs/model-test-coverage.md)
- [Measured parameter counts](docs/model-parameters.md)
- [Evaluation results and reproduction evidence](docs/reproduction-results.md)

## Model gallery

Explore the [model gallery and R-D curves](https://faymek.github.io/CompressAI-Extend/).
To preview locally from a Git checkout:

```sh
uv run --no-sync python -m http.server 8765 --bind 127.0.0.1 --directory website
```

Open <http://127.0.0.1:8765>.

## Install

Use Python 3.12 and a C++17 compiler. From the source checkout or extracted source
release, install the locked CUDA 12.8 evaluation environment:

```sh
uv sync --locked --no-default-groups --group eval
```

The TCM example below uses this environment. For other methods, see the
[model runtime dependencies](docs/lic-runtime-environments.md).

## Load from Hugging Face

```python
from compressai.hub import from_pretrained

model = from_pretrained(
    "faymek/CompressAI-Extend",
    "CVPR23-TCM/small-mse-l025.caext.pth",
    device="cuda",
    revision="weights-v0.1.0-rc1",
)
```

For shared-weight models, select a rate setting with `operating_point`. See the
[loading guide](docs/getting-started-extend.md) for available options and offline use.

## Evaluate

Place Kodak images in `data/Kodak/`, then run actual coding and likelihood estimation:

```sh
uv run --no-sync python -m compressai.evaluation.batch \
  conf/plan/tcm-small.yaml --labels mse-l025 --datasets Kodak --mode both \
  --result results/tcm-kodak.json
```

Omit `--labels` to evaluate the whole curve. The
[evaluation guide](docs/getting-started-extend.md) covers custom image folders and
local weight snapshots.

## Development

See [contributing](CONTRIBUTING.md) for CPU setup and development checks, and the
[tool guide](tools/README.md) for checkpoint preparation and release commands.
The [documentation index](docs/Readme.md) links the user and developer guides.

## Citation and licenses

Cite the original model papers and CompressAI when using their implementations:

```bibtex
@article{begaint2020compressai,
  title={CompressAI: a PyTorch library and evaluation platform for end-to-end compression research},
  author={Bégaint, Jean and Racapé, Fabien and Feltman, Simon and Pushparaja, Akshay},
  year={2020},
  journal={arXiv preprint arXiv:2011.03029}
}
```

Upstream copyright and BSD-3-Clause-Clear terms are retained in [LICENSE](LICENSE).
Third-party code and weights have their own terms; see
[third-party notices](docs/third-party-notices.md).
