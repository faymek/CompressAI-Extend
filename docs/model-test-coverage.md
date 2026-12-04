# Model coverage

Reviewed: 2026-12-05. Covers 50 model cards: 41 with selected weights and nine awaiting compatible assets.

The local publication contains **202 checkpoints and 441 operating points**. All files passed fresh strict loading, tensor/metadata preservation checks and SHA-256 verification. Complete-dataset results below come from the recorded preparation-artifact evaluations. Public-format coding checks are listed separately.

## Weights and redistribution

The author links below identify original releases. The Hugging Face candidate
has not been uploaded. Code-license findings do not automatically license the
checkpoint files; unresolved scopes remain marked for confirmation.

<!-- publication-coverage:start -->

| Method | Checkpoints | Author weights | Code terms | Weight redistribution |
| --- | ---: | --- | --- | --- |
| CVPR20-Cheng2020-Attention | 12 | [Release](https://interdigitalinc.github.io/CompressAI/zoo.html) | BSD-3-Clause-Clear | Scope unconfirmed |
| CVPR22-DPICT | 1 | [Release](https://github.com/jaehanlee-mcl/DPICT/blob/8fc9cc5bd981c7d57f37d18315a1ba6ae64615d7/README.md) | Apache-2.0 in main/post model files; remainder unresolved | Scope unconfirmed |
| CVPR22-ELIC | 6 | [Release](https://github.com/VincentChandelier/ELiC-ReImplemetation/blob/92a9ece1e6e1a188a12dfd7a58f9b51c554f9f2d/README.md) | No license found for the Chandelier reference | Scope unconfirmed |
| CVPR22-STF | 6 | [Release](https://github.com/Googolxx/STF/blob/bbcfe3a48f195eda1e3af4a103ae4d00b5b84331/README.md) | Apache-2.0 | Scope unconfirmed |
| CVPR23-TCM | 7 | [Release](https://github.com/jmliu206/LIC_TCM/blob/6c6d7a364817a4c372bd210dbbcb175f9172caa0/README.md) | MIT | Scope unconfirmed |
| CVPR25-DCAE | 12 | [Release](https://github.com/CVL-UESTC/DCAE/blob/e2525a00467cbc326045674c7e5e0f1d9964604b/README.md) | MIT | Scope unconfirmed |
| CVPR25-LALIC | 6 | [Release](https://github.com/sjtu-medialab/RwkvCompress/blob/d2808464be304a956ff94687b1b0f2c1e68fe8dc/README.md) | MIT; Apache-2.0 for the Vision-RWKV-derived kernel | Scope unconfirmed |
| CVPR25-MambaIC | 1 | [Release](https://huggingface.co/AuroraZengfh/MambaIC/tree/3f584fe262a61b7d0a2b4249f95112e500ee5492) | No license found | Scope unconfirmed |
| CVPR26-DCVC-UF-Intra | 1 | [Release](https://github.com/microsoft/DCVC/blob/54e88645e1b4edac0694228ab2f44ed8818e345b/README.md) | MIT | Scope unconfirmed |
| CVPR26-GLIC | 6 | [Release](https://github.com/UnoC-727/GLIC/blob/53e6d4e3aff5bde6abd0bf19a2c18f3d0877e326/README.md) | MIT | Scope unconfirmed |
| ECCV24-WeConvene | 6 | [Release](https://github.com/fengyurenpingsheng/WeConvene/blob/7fae6c47e6841e17e4a92e7debc84ed350c0093c/README.md) | No license found | Scope unconfirmed |
| ICCV25-HPCM | 12 | [Release](https://github.com/lyq133/LIC-HPCM/blob/d37e2b3dc06f0400f5b0b0527578ef4d78bf5b36/README.md) | MIT | Scope unconfirmed |
| ICIP23-QVRF | 1 | [Release](https://github.com/bytedance/QRAF/blob/7d8da1f7c39a193b26532e39790051b627186cd1/README.md) | BSD-3-Clause-Clear-style | Scope unconfirmed |
| ICIP24-pWave++ | 1 | [Release](https://github.com/FAU-LMS/Learned-pMCTF/blob/829d3ad8bbcab72a1791994928ad3afc3806dd9b/README.md) | BSD-3-Clause | Scope unconfirmed |
| ICLR18-ScaleHyperprior | 16 | [Release](https://interdigitalinc.github.io/CompressAI/zoo.html) | BSD-3-Clause-Clear | Scope unconfirmed |
| ICLR22-Entroformer | 9 | [Release](https://github.com/damo-cv/entroformer/blob/1c359bfdd8b77522bfb8adc2c157f4dfd4298ad6/README.md) | No license found | Scope unconfirmed |
| ICLR23-EVC | 1 | [Release](https://github.com/microsoft/DCVC/blob/75d9d1a8fe801015d630db8e484682afeb0eee60/README.md) | MIT | Scope unconfirmed |
| ICLR24-FTIC | 6 | [Release](https://github.com/qingshi9974/ICLR2024-FTIC/blob/e0d488626d4744cd17bb9c6887ed64a5907fa63a/README.md) | No license found | Scope unconfirmed |
| ICLR25-AuxT | 6 | [Release](https://github.com/qingshi9974/AuxT/blob/11f9c9e2fb8d30840c8927fc36ac29efc2911f2d/README.md) | MIT for AuxT and TCM components | Scope unconfirmed |
| ICLR26-CMIC | 7 | [Release](https://github.com/UnoC-727/CMIC/blob/3b013032928b38403cf2c10f02a764cf4f664fa4/README.md) | No license found | Scope unconfirmed |
| MM21-InvCompress | 8 | [Release](https://github.com/xyq7/InvCompress/blob/cc68eac111a2c13579bf88871508e52de75c1950/README.md) | Apache-2.0 | Scope unconfirmed |
| NeurIPS18-JointAutoregressiveHyperprior | 16 | [Release](https://interdigitalinc.github.io/CompressAI/zoo.html) | BSD-3-Clause-Clear | Scope unconfirmed |
| NeurIPS24-CCA | 4 | [Release](https://github.com/CVL-UESTC/CCA/blob/c7088d297dda5189d0ccc7f911fb60235dfd9cbc/README.md) | MIT | Scope unconfirmed |
| TMM25-MSINN | 1 | [Release](https://github.com/hytu99/MSINN-VRLIC/blob/ed78e3968748f9c444df0b2790f19ffe97a3d9c2/README.md) | No license found | Scope unconfirmed |
| TOMM25-DeepHQ | 1 | [Release](https://github.com/JooyoungLeeETRI/DeepHQ/blob/f90a08946ec7c857eef9873bdedbfcdfcbc6f7f4/README.md) | MIT for TCM; research/noncommercial grant for DeepHQ extensions | Scope unconfirmed |
| TOMM25-MLIC++ | 13 | [Release](https://github.com/JiangWeibeta/MLIC/blob/4aa9d2a512eb9db382172058e6c278fb0d376e17/README.md) | Apache-2.0 | Scope unconfirmed |
| TPAMI22-iWave++ | 13 | [Release](https://gitlab.com/iWave/iwave/-/tree/8a5387fedddbd4418df7b57051918e6ced0f0b9c/model) | IEEE reference BSD-style; MIT for Nayuki arithmetic coding | Conditional: bundled-package terms |
| TPAMI24-QARV | 1 | [Release](https://huggingface.co/duanzh0/my-model-weights/blob/19ae671d16d4d50db3852009a6721ba8dd59dd56/qarv_base-2022-dec-12.pt) | Noncommercial use statement; redistribution not specified | Scope unconfirmed |
| VCIP25-FlashGMM | 5 | [Release](https://github.com/tokkiwa/FlashGMM/releases/tag/weight-release) | BSD-3-Clause-Clear | Scope unconfirmed |
| WACV25-EfficientPIC | 1 | [Release](https://github.com/EIDOSLAB/Efficient-PIC-with-Variance-Aware-Masking/blob/030c416bdbb313422c04be907dd5687fab4052d9/README.md) | MIT | Scope unconfirmed |
| arXiv22-TinyLIC | 16 | [Release](https://github.com/lumingzzz/TinyLIC/blob/b9081f7c4d18fc704babeb50f68c610ccff8791e/README.md) | Apache-2.0 | Scope unconfirmed |

<!-- publication-coverage:end -->

The iWave++ package-scope entry is conditional on the reference-package terms;
it is not a new model-specific author grant. Retained licenses and component
attributions are listed in [third-party notices](third-party-notices.md).
Dataset and coding evidence below retain their original measured scope.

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
| [pWave++ MSE](../conf/plan/pwave-plus-plus-mse-variable-rate.yaml) | 1 / 21 | K/C/T: 21/21 points ([record](reproduction-results.md#2026-12-05--pwave-completed-target-benchmark-review)) | Fixed q10 forward diagnostic only; author container differs. |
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
- **pWave++ MSE:** All 21 points have complete actual/estimate results on K/C/T (6,930 records); all 63 rate checks pass. Author comparison remains a fixed q10 forward diagnostic.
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
