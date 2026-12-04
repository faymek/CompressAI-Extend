# Model test coverage

Reviewed: 2026-11-26. Covers 50 model cards: 41 with selected weights and nine awaiting compatible assets.

The local publication contains **202 checkpoints and 441 operating points**. All files passed fresh strict loading, tensor/metadata preservation checks and SHA-256 verification. Complete-dataset results below come from the recorded preparation-artifact evaluations. Public-format coding checks are listed separately.

## Dataset coverage by configuration

K = Kodak (24 images), C = CLIC20-pro-val (41), T = Tecnick (100). Dataset results use actual coding and likelihood estimation unless marked **actual only**. Each row links its configuration and recorded evidence.

| Model / objective | Files / points | Full-dataset evidence | Official implementation comparison |
|---|---:|---|---|
| [AuxT / TCM Small MSE](../conf/plan/auxt-tcm-small-mse.yaml) | 6 / 6 | K/C/T: 6/6 points ([record](reproduction-results.md#2026-07-21--auxt-tcm-small-mse-λ0001800483)) | Published/protocol reference; no whole-curve source-equivalence claim. |
| [Scale Hyperprior MS-SSIM](../conf/plan/bmshj2018-hyperprior-msssim.yaml) | 8 / 8 | K/C/T: 8/8 points ([record](reproduction-results.md#2026-07-19--scale-hyperprior-ms-ssim-operational-full-curve)) | Pointwise diagnostics; source mismatches/non-finite references remain recorded. |
| [Scale Hyperprior MSE](../conf/plan/bmshj2018-hyperprior.yaml) | 8 / 8 | K/C/T: 8/8 points ([record](reproduction-results.md#2026-07-18--bmshj2018-hyperpriorq3-through-q8)) | All eight points compared with the locked official model-zoo implementation. |
| [CCA MSE](../conf/plan/cca-mse.yaml) | 4 / 4 | K/C/T: 4/4 points ([record](reproduction-results.md#2026-07-19--operational-verdict-correction-for-cca-dcae-and-mbt-q1)) | Current-protocol source mismatch; operational batch recorded separately. |
| [Cheng2020 Attention MS-SSIM](../conf/plan/cheng2020-attn-msssim.yaml) | 6 / 6 | K/C/T: 6/6 points ([record](reproduction-results.md#2026-07-20--mbt-and-cheng2020-attention-full-curve-completion)) | Exact source-equivalence recorded for all six points. |
| [Cheng2020 Attention MSE](../conf/plan/cheng2020-attn.yaml) | 6 / 6 | K/C/T: 6/6 points ([record](reproduction-results.md#2026-07-20--mbt-and-cheng2020-attention-full-curve-completion)) | Exact source-equivalence recorded for all six points. |
| [CMIC MSE](../conf/plan/cmic-mse.yaml) | 7 / 7 | K/C/T: 7/7 points ([record](reproduction-results.md#2026-07-20--cmic-mse-q1q7)) | Patched-source single-image diagnostic at mse-l013 only; published curves qualified by protocol. |
| [DCAE MSE](../conf/plan/dcae-mse.yaml) | 6 / 6 | K/C/T: 6/6 points ([record](reproduction-results.md#2026-07-19--operational-verdict-correction-for-cca-dcae-and-mbt-q1)) | Source mismatches remain diagnostics; no exact-source curve claim. |
| [DCAE MS-SSIM](../conf/plan/dcae-msssim.yaml) | 6 / 6 | K/C/T: 6/6 points ([record](reproduction-results.md#2026-07-19--operational-verdict-correction-for-cca-dcae-and-mbt-q1)) | Source mismatches remain diagnostics; no exact-source curve claim. |
| [DCVC-UF Intra MSE](../conf/plan/dcvc-uf-intra-mse.yaml) | 1 / 4 | K/C/T: 4/4 points ([record](reproduction-results.md#2026-07-27--dcvc-uf-intramse-q00-q63-mse--psnr-curve-integrated)) | Published/default-QP protocol reference; no author CUDA codec equivalence claim. |
| [DeepHQ phase 3 MSE](../conf/plan/deephq-phase3-progressive-mse.yaml) | 1 / 8 | K/C/T: 8/8 points ([record](reproduction-results.md#2026-07-25--deephq-deephqphase3-progressive-mse-mse--psnr-curve)) | Pre-stability patched-source stream diagnostic only. |
| [DPICT progressive MSE](../conf/plan/dpict-mse-progressive.yaml) | 1 / 163 | K/C/T: q03_001 diagnostic; rate gate failed ([record](reproduction-results.md#2026-07-22--dpict-dpict-mse-progressivecvpr2022-mse-progressive-mse--psnr-curve-protocolinterface-correction-running)) | Latent-stream and published-CSV diagnostics; no whole-card equivalence. |
| [Efficient-PIC progressive MSE](../conf/plan/efficient-pic-progressive-mse.yaml) | 1 / 16 | K/C/T: 16/16 points; explicit rate exceptions ([record](reproduction-results.md#2026-07-22--efficient-pic-efficient-picprogressive-mse-mse--psnr-curve-integrated-with-user-accepted-rate-boundary-problem)) | q001/q10 source reconstruction diagnostics; q001 payload agrees. |
| [ELIC Chandelier MSE](../conf/plan/elic-chandelier.yaml) | 6 / 6 | K/C/T: 6/6 points; explicit rate exceptions ([record](reproduction-results.md#2026-07-19--explicit-acceptance-of-near-threshold-rate-gaps)) | Third-party Chandelier diagnostics; paper-author ELIC is a separate unavailable card. |
| [Entroformer unidirectional MSE](../conf/plan/entroformer-unidirectional-mse.yaml) | 9 / 9 | K/C/T: 9/9 points; explicit rate exceptions ([record](reproduction-results.md#2026-07-25--entroformer-entroformerunidirectional-mse-l001-l03-mse--psnr-candidate)) | Fixed small-input source diagnostic at lambda=0.001 only. |
| [EVC LL MSE](../conf/plan/evc-ll-mse.yaml) | 1 / 4 | K/C/T: 4/4 points ([record](reproduction-results.md#2026-07-23--evc-ll-evc-llmse-r0-r3-mse--psnr-curve)) | r0 fixed-input source-forward diagnostic; no whole-curve author-coder equivalence. |
| [FlashGMM Cheng2020 GMMv2 MSE](../conf/plan/flashgmm-cheng2020-gmmv2-mse.yaml) | 5 / 5 | K/C/T: 5/5 points ([record](reproduction-results.md#2026-07-20--flashgmm-cheng2020-gmmv2-mse-λ000180025)) | No source-equivalence run recorded; operational batch is the evidence. |
| [FTIC / FLIC MSE](../conf/plan/flic-mse.yaml) | 6 / 6 | K/C/T: 6/6 points ([record](reproduction-results.md#2026-07-20--flic--ftic-mse-λ0001800483)) | No source-equivalence run recorded; published/protocol comparison only. |
| [GLIC native-wavelets MSE](../conf/plan/glic-mse.yaml) | 6 / 6 | K: 6/6 points ([record](reproduction-results.md#2026-07-20--glic-mse-q1q6)) | Native-backend comparison with retained exact backend; no author byte-identity claim. |
| [HPCM Base MSE](../conf/plan/hpcm-base-mse.yaml) | 6 / 6 | K/C/T: 6/6 points ([record](reproduction-results.md#2026-07-18--hpcm-basemse-l013)) | mse-l013 full-Kodak payload diagnostic only; no whole-curve equivalence claim. |
| [HPCM Base MS-SSIM](../conf/plan/hpcm-base-msssim.yaml) | 6 / 6 | K/C/T: 6/6 points ([record](reproduction-results.md#2026-07-18--hpcm-basemse-l013)) | No author-source equivalence run recorded for this MS-SSIM curve. |
| [InvCompress MSE](../conf/plan/invcompress-mse.yaml) | 8 / 8 | K/C/T: 8/8 points ([record](reproduction-results.md#2026-07-22--invcompress-invcompressmse-q1-q8-mse--psnr-curve)) | Published RD values; no author-source bitstream rerun claim. |
| [iWave++ affine MSE](../conf/plan/iwave-mse-affine.yaml) | 10 / 10 | K/C/T: q3, q4 only; paused ([record](reproduction-results.md#2026-07-26--iwavenonaffine-mse-and-iwaveaffine-mse-paused-candidates)) | No completed source-equivalence diagnostic recorded. |
| [iWave++ non-affine MSE](../conf/plan/iwave-mse-nonaffine.yaml) | 3 / 3 | K/C/T: q0, q1 only; paused ([record](reproduction-results.md#2026-07-26--iwavenonaffine-mse-and-iwaveaffine-mse-paused-candidates)) | No completed source-equivalence diagnostic recorded. |
| [LALIC MSE](../conf/plan/lalic-mse.yaml) | 6 / 6 | K/C/T: 6/6 points ([record](reproduction-results.md#2026-07-20--lalic-mse-q1q6)) | Pre-integration/published-protocol reference; no exact author-source claim. |
| [MambaIC MSE](../conf/plan/mambaic-mse.yaml) | 1 / 1 | K/C/T: 1/1 points; explicit rate exceptions ([record](reproduction-results.md#2026-07-21--mambaicmse-l025-integrated-accepted-known-rate-consistency-problem)) | Fixed kodim01 source state/payload diagnostic. |
| [Joint Autoregressive Hyperprior MS-SSIM](../conf/plan/mbt2018-msssim.yaml) | 8 / 8 | K/C/T: 8/8 points ([record](reproduction-results.md#2026-07-20--mbt-and-cheng2020-attention-full-curve-completion)) | Pointwise source diagnostics; no exact whole-curve equivalence claim. |
| [Joint Autoregressive Hyperprior MSE](../conf/plan/mbt2018.yaml) | 8 / 8 | K/C/T: 8/8 points; explicit rate exceptions ([record](reproduction-results.md#2026-07-20--mbt-and-cheng2020-attention-full-curve-completion)) | Pointwise diagnostics; source failures do not establish exact equivalence. |
| [MLIC++ September 2023 MS-SSIM](../conf/plan/mlicpp-2023-old-msssim.yaml) | 6 / 6 | K/C/T: 6/6 points ([record](reproduction-results.md#2026-07-19--mlicpp-2023-oldms-ssim)) | All six points source-equivalent with native stream-grouping boundary. |
| [MLIC++ September 2023 MSE](../conf/plan/mlicpp-2023-old.yaml) | 6 / 6 | K/C/T: 6/6 points ([record](reproduction-results.md#2026-07-19--mlicpp-2023-oldmse-l0483)) | All six points source-equivalent with native stream-grouping boundary. |
| [MLIC++ updated MSE](../conf/plan/mlicpp-mse-l025.yaml) | 1 / 1 | K/C/T: **actual only** ([record](reproduction-results.md#2026-07-18--mlicppmse-l025-updated)) | Full-Kodak source semantics match; native stream grouping differs. |
| [MSINN-VRLIC anchor8 MSE](../conf/plan/msinn-vrlic-anchor8-mse.yaml) | 1 / 8 | K/C/T: 8/8 points ([record](reproduction-results.md#2026-07-21--msinn-vrlic-msinn-vrlicanchor8-mse-mse--psnr-curve)) | Published author RD arrays; no whole-curve source-equivalence run. |
| [pWave++ MSE](../conf/plan/pwave-plus-plus-mse-variable-rate.yaml) | 1 / 21 | Pending; no completed full-card verdict ([record](reproduction-results.md#2026-07-26--pwave-plus-plusmse-variable-rate-candidate)) | Fixed q10 forward diagnostic only; author container differs. |
| [QARV Base MSE](../conf/plan/qarv-base-mse.yaml) | 1 / 16 | K/C/T: 16/16 points ([record](reproduction-results.md#2026-07-21--qarv-qarvqarv-base-mse--psnr-variable-rate-curve)) | l16 fixed-image source/container diagnostic only. |
| [QVRF Cheng2020 discrete MSE](../conf/plan/qvrf-cheng2020-discrete-mse.yaml) | 1 / 8 | K/C/T: 8/8 points ([record](reproduction-results.md#2026-07-23--qvrf-cheng2020-discrete-mse-q0q7)) | Published Kodak discrete curve; legacy author-source actual rerun not established. |
| [STF MSE](../conf/plan/stf-mse.yaml) | 6 / 6 | K/C/T: 6/6 points ([record](reproduction-results.md#2026-07-18--stfmse-l013)) | All six points source-equivalent with native stream-grouping boundary. |
| [TCM Large MSE](../conf/plan/tcm-large-mse-l05.yaml) | 1 / 1 | K/C/T: 1/1 points ([record](reproduction-results.md#2026-07-18--tcm-small-complete-mse-curve-and-tcm-largemse-l05)) | Full-Kodak source semantics agree at lambda=0.05; group streams differ. |
| [TCM Small MSE](../conf/plan/tcm-small.yaml) | 6 / 6 | K/C/T: 6/6 points ([record](reproduction-results.md#2026-07-18--tcm-small-complete-mse-curve-and-tcm-largemse-l05)) | Full-Kodak source semantics agree at all six points; group streams differ. |
| [TinyLIC MSE](../conf/plan/tinylic-mse.yaml) | 8 / 8 | K/C/T: 8/8 points ([record](reproduction-results.md#2026-07-21--tinylic-mse-q1q8)) | mse-q1/kodim01 author-source diagnostic only; no whole-curve byte identity. |
| [TinyLIC MS-SSIM](../conf/plan/tinylic-msssim.yaml) | 8 / 8 | K/C/T: 8/8 points ([record](reproduction-results.md#2026-07-23--tinylic-ms-ssim-q1q8)) | Author-source actual-coding instability retained as diagnostic; no MSE inheritance. |
| [WeConvene MSE](../conf/plan/weconvene-mse.yaml) | 6 / 6 | K/C/T: 6/6 points ([record](reproduction-results.md#2026-07-21--weconvene-mse-λ00025005)) | mse-l013/kodim01 payload diagnostic; other points have operational evidence. |

## Configuration-specific boundaries

- **Scale Hyperprior MSE:** No separate paper-author implementation claim.
- **CCA MSE:** Earlier cuDNN-off source agreement is a historical protocol.
- **DCVC-UF Intra MSE:** Research payload excludes author container syntax.
- **DeepHQ phase 3 MSE:** Final stable-mask runtime has its own operational batch; old exact streams do not transfer.
- **DPICT progressive MSE:** Corrected q03_001 Kodak rate gap 9.373032% is not accepted; prior zero-gap result is superseded.
- **Efficient-PIC progressive MSE:** Explicit per-point Kodak rate-gap exceptions remain recorded (up to 4.189428%).
- **ELIC Chandelier MSE:** l004 Kodak gap 3.349719% has explicit acceptance.
- **Entroformer unidirectional MSE:** Seven low-rate label/dataset gaps have explicit acceptance (3.591977%–9.740966%).
- **GLIC native-wavelets MSE:** Current native backend: full Kodak only. Older backend CLIC/Tecnick results are not inherited.
- **HPCM Base MS-SSIM:** Independent six-point MS-SSIM batch; no MSE verdict inheritance.
- **iWave++ affine MSE:** Paused. q5–q12 have no complete dataset verdict.
- **iWave++ non-affine MSE:** Paused. q2 has no complete dataset verdict.
- **MambaIC MSE:** CLIC gap 8.950450% and Tecnick gap 4.181856% have explicit acceptance.
- **Joint Autoregressive Hyperprior MSE:** q2 Kodak gap 4.275600% has explicit acceptance.
- **MLIC++ updated MSE:** Three-dataset actual coding and Kodak likelihood/source comparison recorded; no complete three-dataset estimate claim.
- **pWave++ MSE:** q0/q10/q20 Kodak first-image coding recorded; full q0–q20 result is not signed off.
- **QARV Base MSE:** File-container rate; current CLIC20-pro-val is not the author CLIC 2022 test set.

## Public-format checkpoint coding checks

These CUDA checks used the exported state dictionaries on **one Kodak image**. “Export comparison” compares original and exported artifacts in actual and estimate modes; “Regular evaluator” uses the normal published-weight evaluation entry point. Neither column implies a complete-dataset rerun.

| Checkpoint | Export comparison operating points | Regular evaluator operating points |
|---|---|---|
| `ICLR18-ScaleHyperprior/mse-q1.caext.pth` | q1 | Not recorded |
| `ICLR25-AuxT/tcm-small-mse-l0018.caext.pth` | mse-l0018 | Not recorded |
| `CVPR22-DPICT/dpict-mse-progressive.caext.pth` | q00_048, q05_001 | Not recorded |
| `ICLR23-EVC/evc-ll-mse-r0-r3.caext.pth` | r0, r3 | Not recorded |
| `CVPR26-GLIC/native-wavelets/mse-l0017.caext.pth` | mse-l0017 | mse-l0017 |
| `CVPR25-LALIC/mse-l0018.caext.pth` | mse-l0018 | mse-l0018 |
| `TPAMI24-QARV/qarv-base.caext.pth` | l16, l2048 | l16, l2048 |
| `CVPR23-TCM/small-mse-l025.caext.pth` | mse-l025 | mse-l025 |
| `arXiv22-TinyLIC/mse-q1.caext.pth` | mse-q1 | mse-q1 |
| `ICLR26-CMIC/mse-l0017.caext.pth` | mse-l0017 | Not recorded |

The installed wheel also passed TCM Small `mse-l025` actual coding and estimation in a separate virtual environment, from a source archive without original weights. This used the local publication snapshot. **HF download acceptance has not run.**

## Cards without selected checkpoints

These inventory cards contribute no publication files or executable test verdicts.

| Configuration | Status | Missing evidence |
|---|---|---|
| [cheng2020-anchor-checkerboard-msssim](../conf/plan/cheng2020-anchor-checkerboard-msssim.yaml) | waiting-weight | Publicly traceable checkpoints for this exact architecture and MS-SSIM objective. |
| [cheng2020-anchor-checkerboard](../conf/plan/cheng2020-anchor-checkerboard.yaml) | waiting-weight | A publicly traceable checkpoint for this exact architecture and MSE objective. |
| [elic-official-msssim](../conf/plan/elic-official-msssim.yaml) | waiting-weight | Publicly traceable paper-author checkpoints for the reported MS-SSIM curve. |
| [elic-official](../conf/plan/elic-official.yaml) | waiting-weight | A publicly traceable paper-author checkpoint for this exact architecture and MSE objective. |
| [mlic-msssim](../conf/plan/mlic-msssim.yaml) | waiting-author-assets | Publicly traceable checkpoints for the MLIC MS-SSIM curve. |
| [mlic](../conf/plan/mlic.yaml) | waiting-author-assets | Publicly traceable checkpoints for the MLIC MSE curve. |
| [mlicplus-msssim](../conf/plan/mlicplus-msssim.yaml) | waiting-author-assets | Publicly traceable checkpoints for the MLIC+ MS-SSIM curve. |
| [mlicplus](../conf/plan/mlicplus.yaml) | waiting-author-assets | Publicly traceable checkpoints for the MLIC+ MSE curve. |
| [tcm-base](../conf/plan/tcm-base.yaml) | unavailable | A publicly traceable author checkpoint for the N=96 TCM Base architecture. |

## Evidence and updates

The [machine-readable table](model-test-coverage.json) contains the exact selected labels, filenames and evidence sections. Scientific results remain in the [append-only ledger](reproduction-results.md); current card status and protocol remain in `conf/plan/`. Candidate package hashes and its compatible code revision are recorded in the local release receipt and publication manifest.

New results must state configuration, objective, variant, labels, dataset, device and weight format. A new backend or objective needs its own evidence. A successful strict load or single-image check does not complete the full-card dataset verdict.
