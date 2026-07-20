# LIC runtime environments

Manual LIC integrations may require model-specific native operators or Python
packages. Keep these requirements out of the base environment and select the
matching UV dependency group for the card being executed.

| Card family | UV group | Extra dependency | Native boundary |
|---|---|---|---|
| LALIC | `lic-lalic` | `ninja>=1.11,<2`; `einops` is already a base dependency | JIT-built BiWKV4 forward CUDA operator; inference-only |
| GLIC | `lic-glic` | `PyWavelets>=1.4,<2`, `pytorch_wavelets`; `einops` and `numpy` are already base dependencies | No native extension; shared AuxT `WLS` / `iWLS` use the native `DWT2D` / `IDWT2D` wrappers, while model execution stays on CUDA |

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

When a later manual model needs an additional compute backend (for example a
scan or linear-attention package), create a separate `lic-<family>` extra and
dependency group, document its compiler/runtime boundary in its model card,
and do not silently add it to the default environment.

For GLIC, use the corresponding isolated group:

```bash
uv run --group eval --group lic-glic python my/eval_v3.py \
  conf/plan/glic-mse.yaml --mode both --result /tmp/glic-mse.json
```

The GLIC card uses the author evaluator's trailing, edge-replicated padding
protocol. `eval.padding_mode: replicate` is a card-level protocol choice; it
does not change the default constant-padding behavior for existing cards.
