# Model parameter counts

Measured by instantiating the model definitions in `conf/plan/`, including each
operating point that changes the constructor. Counts include all registered
parameters, including frozen parameters. Shared parameters are counted once;
buffers such as entropy-coding tables are excluded. These are counts for the
integrated implementations.

```sh
uv run --no-sync python -m tools.reproduction.count_parameters
```

The command counts architectures without loading checkpoints or running inference.
It writes the exact per-point results to `build/model-parameters.json`.

| Model card | Parameters | Availability |
| --- | ---: | --- |
| [auxt-tcm-small](../conf/plan/auxt-tcm-small-mse.yaml) | 46,184,116 | Release candidate |
| [bmshj2018-hyperprior-msssim](../conf/plan/bmshj2018-hyperprior-msssim.yaml) | q1, q2, q3, q4, q5: 5,075,843; q6, q7, q8: 11,816,323 | Release candidate |
| [bmshj2018-hyperprior](../conf/plan/bmshj2018-hyperprior.yaml) | q1, q2, q3, q4, q5: 5,075,843; q6, q7, q8: 11,816,323 | Release candidate |
| [cca](../conf/plan/cca-mse.yaml) | 97,041,043 | Release candidate |
| [cheng2020-anchor-checkerboard-msssim](../conf/plan/cheng2020-anchor-checkerboard-msssim.yaml) | 11,833,149 | Inventory only; weights unavailable |
| [cheng2020-anchor-checkerboard](../conf/plan/cheng2020-anchor-checkerboard.yaml) | 26,598,956 | Inventory only; weights unavailable |
| [cheng2020-attn-msssim](../conf/plan/cheng2020-attn-msssim.yaml) | q1, q2, q3: 13,183,293; q4, q5, q6: 29,631,788 | Release candidate |
| [cheng2020-attn](../conf/plan/cheng2020-attn.yaml) | q1, q2, q3: 13,183,293; q4, q5, q6: 29,631,788 | Release candidate |
| [cmic](../conf/plan/cmic-mse.yaml) | 69,797,801 | Release candidate |
| [dcae](../conf/plan/dcae-mse.yaml) | 119,400,351 | Release candidate |
| [dcae-msssim](../conf/plan/dcae-msssim.yaml) | 119,400,351 | Release candidate |
| [dcvc-uf-intra](../conf/plan/dcvc-uf-intra-mse.yaml) | 42,179,328 | Release candidate |
| [deephq](../conf/plan/deephq-phase3-progressive-mse.yaml) | 56,633,204 | Release candidate |
| [dpict-mse-progressive](../conf/plan/dpict-mse-progressive.yaml) | 75,416,068 | Release candidate |
| [efficient-pic-progressive](../conf/plan/efficient-pic-progressive-mse.yaml) | 152,137,398 | Release candidate |
| [elic-chandelier](../conf/plan/elic-chandelier.yaml) | 33,792,771 | Release candidate |
| [elic-official-msssim](../conf/plan/elic-official-msssim.yaml) | 32,074,200 | Inventory only; weights unavailable |
| [elic-official](../conf/plan/elic-official.yaml) | 32,074,200 | Inventory only; weights unavailable |
| [entroformer](../conf/plan/entroformer-unidirectional-mse.yaml) | 44,998,147 | Release candidate |
| [evc-ll](../conf/plan/evc-ll-mse.yaml) | 17,381,776 | Release candidate |
| [flashgmm-cheng2020-gmmv2](../conf/plan/flashgmm-cheng2020-gmmv2-mse.yaml) | 27,960,876 | Release candidate |
| [flic](../conf/plan/flic-mse.yaml) | 70,961,036 | Release candidate |
| [glic](../conf/plan/glic-mse.yaml) | 69,367,113 | Release candidate |
| [hpcm-base](../conf/plan/hpcm-base-mse.yaml) | 68,505,299 | Release candidate |
| [hpcm-base](../conf/plan/hpcm-base-msssim.yaml) | 68,505,299 | Release candidate |
| [invcompress](../conf/plan/invcompress-mse.yaml) | q1, q2, q3, q4: 43,264,827; q5, q6, q7, q8: 50,032,618 | Release candidate |
| [iwave](../conf/plan/iwave-mse-affine.yaml) | 19,608,665 | Release candidate |
| [iwave](../conf/plan/iwave-mse-nonaffine.yaml) | 19,179,833 | Release candidate |
| [lalic](../conf/plan/lalic-mse.yaml) | 66,133,045 | Release candidate |
| [mambaic](../conf/plan/mambaic-mse.yaml) | 123,805,667 | Release candidate |
| [mbt2018-msssim](../conf/plan/mbt2018-msssim.yaml) | q1, q2, q3, q4: 14,130,467; q5, q6, q7, q8: 25,504,596 | Release candidate |
| [mbt2018](../conf/plan/mbt2018.yaml) | q1, q2, q3, q4: 14,130,467; q5, q6, q7, q8: 25,504,596 | Release candidate |
| [mlic-msssim](../conf/plan/mlic-msssim.yaml) | 41,885,452 | Inventory only; weights unavailable |
| [mlic](../conf/plan/mlic.yaml) | 41,885,452 | Inventory only; weights unavailable |
| [mlicplus-msssim](../conf/plan/mlicplus-msssim.yaml) | 83,501,408 | Inventory only; weights unavailable |
| [mlicplus](../conf/plan/mlicplus.yaml) | 83,501,408 | Inventory only; weights unavailable |
| [mlicpp-2023-old-msssim](../conf/plan/mlicpp-2023-old-msssim.yaml) | 116,716,928 | Release candidate |
| [mlicpp-2023-old](../conf/plan/mlicpp-2023-old.yaml) | 116,716,928 | Release candidate |
| [mlicpp](../conf/plan/mlicpp-mse-l025.yaml) | 83,501,408 | Release candidate |
| [msinn-vrlic](../conf/plan/msinn-vrlic-anchor8-mse.yaml) | 12,339,317 | Release candidate |
| [pwave-plus-plus](../conf/plan/pwave-plus-plus-mse-variable-rate.yaml) | 31,490,468 | Release candidate |
| [qarv](../conf/plan/qarv-base-mse.yaml) | 93,433,400 | Release candidate |
| [qvrf](../conf/plan/qvrf-cheng2020-discrete-mse.yaml) | 29,631,796 | Release candidate |
| [stf](../conf/plan/stf-mse.yaml) | 99,855,639 | Release candidate |
| [tcm-base](../conf/plan/tcm-base.yaml) | 59,631,506 | Inventory only; weights unavailable |
| [tcm-large](../conf/plan/tcm-large-mse-l05.yaml) | 77,195,604 | Release candidate |
| [tcm-small](../conf/plan/tcm-small.yaml) | 45,585,872 | Release candidate |
| [tinylic](../conf/plan/tinylic-mse.yaml) | 28,338,211 | Release candidate |
| [tinylic](../conf/plan/tinylic-msssim.yaml) | 28,338,211 | Release candidate |
| [weconvene](../conf/plan/weconvene-mse.yaml) | 107,147,148 | Release candidate |

Inventory-only counts describe the declared architecture; they do not establish
checkpoint availability or successful codec evaluation.
