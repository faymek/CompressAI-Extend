# LIC runtime environments

Manual LIC integrations may require model-specific native operators or Python
packages. Keep these requirements out of the base environment and select the
matching UV dependency group for the card being executed.

| Card family | UV group | Extra dependency | Native boundary |
|---|---|---|---|
| LALIC | `lic-lalic` | `ninja>=1.11,<2`; `einops` is already a base dependency | JIT-built BiWKV4 forward CUDA operator; inference-only |
| TinyLIC | `lic-tinylic` | `ninja>=1.11,<2` | The author-compatible NATTEN QK/RPB and AV CUDA sources compile lazily into the UV cache; model transforms run on CUDA and native CompressAI rANS remains on its normal CPU boundary |
| QARV | `lic-qarv` | `timm` for fixed author-source diagnostics only | The integrated QARV inference graph contains a local parameter-compatible two-linear-layer MLP and has no runtime third-party compute dependency; CUDA runs the model and standard CompressAI rANS retains its normal CPU boundary |
| GLIC | `lic-glic` | `PyWavelets>=1.4,<2`, `pytorch_wavelets`; `einops` and `numpy` are already base dependencies | No native extension; shared AuxT `WLS` / `iWLS` use the native `DWT2D` / `IDWT2D` wrappers, while model execution stays on CUDA |
| AuxT | `lic-auxt` | `pytorch_wavelets` for target WLS/iWLS; `PyWavelets` and `timm` only for fixed author-source diagnostics | No native extension; TCM-small+AuxT transforms, Haar layers, context analysis, and reconstruction run on CUDA, while standard CompressAI entropy coding retains its normal CPU boundary |
| MambaIC | `lic-mambaic` | pinned VMamba `selective-scan` core revision `5cb8c1428e658eac023513f967d9f202a6687b8e`; `ninja>=1.11,<2` | `selective_scan_cuda_core` runs VMamba v2 scans on CUDA; only its independent recurrence states are scheduled sequentially for full-resolution CLIC memory, while grouped projections, parameters, CDFs, and streams retain the source layout |
| WeConvene | `lic-weconvene` | `PyWavelets>=1.4,<2` | PyWavelets materializes fixed Haar filters; generic grouped-convolution DWT/IDWT, network transforms, and model-local LF→HF three-stream rANS schedule run through the normal CUDA model / CPU entropy-coder boundary |

For LALIC, sync/run with the evaluator and model group together:

```bash
CUDA_HOME=/usr/local/cuda-12.8 \
uv run --group eval --group lic-lalic python my/eval_v3.py \
  conf/plan/lalic-mse.yaml --mode both --result /tmp/lalic-mse.json
```

The CUDA toolkit must match the major/minor CUDA build reported by PyTorch.
The current host's PyTorch build is CUDA 12.8, so the command selects
`/usr/local/cuda-12.8` instead of the system-default CUDA 12.1 toolkit. The
compiled extension is a cache artifact, not a repository or checkpoint asset.

For TinyLIC, load only its isolated group before instantiating the model; its
NATTEN import compiles the author-compatible CUDA kernels on first use:

```bash
CUDA_HOME=/usr/local/cuda-12.8 CUDA_VISIBLE_DEVICES=0 \
uv run --group eval --group lic-tinylic python my/eval_v3.py \
  conf/plan/tinylic-mse.yaml --mode both --result /tmp/tinylic-mse.json
```

The NATTEN kernels are not a base CompressAI dependency and must not be
imported through `compressai.layers.__init__`; TinyLIC imports its private
opt-in layer directly. The model carries tiny state-free DropPath/MLP helpers
locally rather than adding `timm`; the compiled NATTEN modules remain cache
artifacts.

QARV's integrated model uses only the base evaluation environment. The
separate group exists solely when the fixed author release is invoked for a
diagnostic, so `timm` does not become a transitive model-import dependency:

```bash
CUDA_VISIBLE_DEVICES=0 uv run --group eval python my/eval_v3.py \
  conf/plan/qarv-base-mse.yaml --mode both --result /tmp/qarv-base-mse.json
```

For the optional author-source diagnostic, add only `lic-qarv` to that
isolated invocation. It must not be required by `compressai.models.qarv`.

When a later manual model needs an additional compute backend (for example a
scan or linear-attention package), create a separate `lic-<family>` extra and
dependency group, document its compiler/runtime boundary in its model card,
and do not silently add it to the default environment.

For GLIC, use the corresponding isolated group:

```bash
uv run --group eval --group lic-glic python my/eval_v3.py \
  conf/plan/glic-mse.yaml --mode both --result /tmp/glic-mse.json
```

For AuxT, use its separate group even though the target reuses the shared TCM
and AuxT helpers. This keeps the wavelet runtime and author-source-only
diagnostics out of the default environment:

```bash
CUDA_VISIBLE_DEVICES=0 uv run --group eval --group lic-auxt \
  python my/eval_v3.py conf/plan/auxt-tcm-small-mse.yaml --mode both \
  --result /tmp/auxt-tcm-small-mse.json
```

For MambaIC, build the pinned core against the current PyTorch CUDA toolkit,
then run the card through its isolated group:

```bash
CUDA_HOME=/usr/local/cuda-12.8 \
uv sync --group eval --group lic-mambaic

PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0 \
uv run --group eval --group lic-mambaic python my/eval_v3.py \
  conf/plan/mambaic-mse.yaml --mode both --result /tmp/mambaic-mse.json
```

`selective_scan_cuda_core` resolves PyTorch shared libraries after Torch is
loaded; normal MambaIC imports do this before their lazy extension import.
The allocator setting is a process-wide memory policy for the full-resolution
CLIC protocol, not a card/quality-specific cuDNN switch or a CPU fallback.

For WeConvene, only its own group is required; the author source's unused
``timm`` / ``einops`` imports are not target runtime dependencies:

```bash
CUDA_VISIBLE_DEVICES=0 uv run --group eval --group lic-weconvene \
  python my/eval_v3.py conf/plan/weconvene-mse.yaml --mode both \
  --result /tmp/weconvene-mse.json
```

The GLIC card uses the author evaluator's trailing, edge-replicated padding
protocol. `eval.padding_mode: replicate` is a card-level protocol choice; it
does not change the default constant-padding behavior for existing cards.
