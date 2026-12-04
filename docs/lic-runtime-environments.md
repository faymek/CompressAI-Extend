# Model runtime dependencies

Use Python 3.12. The base evaluation environment includes PyTorch, `timm>=1,<2`,
YAML, the Hugging Face client and BD metrics. Model-card evaluation reports PSNR
and MS-SSIM; optional PyIQA metrics use the `perceptual` group.

Install the evaluator and only the additional runtime group listed for your model:

| Model | Additional UV group | Dependencies and native operators |
| --- | --- | --- |
| LALIC | `lic-lalic` | Ninja; packaged BiWKV4 inference CUDA sources compile on first use |
| TinyLIC | `lic-tinylic` | Ninja; packaged author-compatible NATTEN QK/RPB and AV CUDA sources compile on first use |
| GLIC | `lic-glic` | PyWavelets and pytorch_wavelets for Haar transforms |
| AuxT | `lic-auxt` | PyWavelets and pytorch_wavelets for WLS/iWLS Haar transforms |
| CMIC | `lic-cmic` | PyWavelets, mamba-ssm, causal-conv1d and Ninja; Mamba selective scan runs on CUDA |
| MambaIC | `lic-mambaic` | Ninja and VMamba selective-scan core, pinned to revision `5cb8c1428e658eac023513f967d9f202a6687b8e` |
| WeConvene | `lic-weconvene` | PyWavelets supplies Haar filters; transforms run through PyTorch grouped convolutions |
| DeepHQ | `lic-deephq` | torchac 0.9.3 and Ninja; the float-CDF CPU coder compiles on first import and needs a C++ compiler |
| FTIC / FLIC | None | The default batch range coder is built with the CompressAI-Extend package |
| QARV, Entroformer, pWave++, EVC and the other released families | None | Base evaluation environment |

For example, install LALIC and evaluate one operating point on Kodak:

```sh
uv sync --locked --no-default-groups --group eval --group lic-lalic
CUDA_HOME=/usr/local/cuda-12.8 \
uv run --no-sync python -m compressai.evaluation.batch \
  conf/plan/lalic-mse.yaml --labels mse-l0018 --datasets Kodak --mode both \
  --result results/lalic-kodak.json
```

Use the same installation pattern with the group in the table. Models with no
additional group need only `uv sync --locked --no-default-groups --group eval`.
After installation, use `uv run --no-sync` for loading and evaluation.

For DeepHQ actual coding:

```sh
uv sync --locked --no-default-groups --group eval --group lic-deephq
uv run --no-sync python -m compressai.evaluation.batch \
  conf/plan/deephq-phase3-progressive-mse.yaml --labels q0 --datasets Kodak \
  --mode both --result results/deephq-kodak.json
```

## CUDA extensions

Set `CUDA_HOME` to a toolkit matching `torch.version.cuda` when building the
LALIC, TinyLIC, CMIC or MambaIC CUDA extensions. For the locked CUDA 12.8 build,
the usual toolkit path is `/usr/local/cuda-12.8`. Set it during `uv sync` as well
when installing CMIC or MambaIC, whose extensions build during installation.
Compiled JIT operators are cache artifacts; they are not checkpoint files.

For full-resolution MambaIC CLIC evaluation, use the allocator setting from its
accepted protocol:

```sh
CUDA_HOME=/usr/local/cuda-12.8 \
uv sync --locked --no-default-groups --group eval --group lic-mambaic
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
uv run --no-sync python -m compressai.evaluation.batch \
  conf/plan/mambaic-mse.yaml --mode both --result results/mambaic.json
```

Networks run on CUDA; entropy coders retain their documented CPU boundaries.
Card padding and rate-accounting settings remain part of the evaluation protocol.
GLIC uses trailing edge-replicated padding, as specified in its card.

### LALIC hardware scope

BiWKV4 retains the author's fixed `sm_86` cubin target without a PTX fallback.
CUDA inference has been validated on an NVIDIA GeForce RTX 4090 (`sm_89`).
The `sm_86` binary runs on `sm_89` under
[NVIDIA's cubin compatibility rules](https://docs.nvidia.com/cuda/archive/12.9.2/ada-compatibility-guide/index.html#application-compatibility-on-the-nvidia-ada-gpu-architecture).
The current build does not cover `sm_80` or a different major compute capability,
such as `sm_90`; these require a separate build and validation.

## Author-source diagnostics

These optional groups support comparisons with author implementations. They are
not required to load or evaluate the published weights:

| Diagnostic | UV group | Additional dependencies |
| --- | --- | --- |
| Entroformer author `.bin` transport | `lic-entroformer` | torchac and Ninja |
| FLIC author-stream backend | `lic-flic` | range-coder 1.1 |
| pWave++ author MLCodec coder | `lic-pwave` | Ninja; timm is already in the base environment |
| EVC author standalone coder | `lic-evc-legacy` | Ninja; CMake is a host prerequisite |

QARV's author MLP helper uses the base `timm` dependency; no extra installation is
needed. The retained `lic-qarv` group is a compatibility alias. iWave's historical
Torch-1.6 source diagnostic needs its separate legacy environment and has no
current project dependency group.
