# Reproduction Results

This is the append-only record for integrated model work points.  Each entry
ties a YAML plan ID to an immutable standard checkpoint, the measured result,
and a clearly classified reference.  It is the source of truth for deciding
whether a later integration reproduces its intended implementation.

## Recording rules

- The work-point key is `<id>/<run_id>` from its `conf/plan/*.yaml` file.
- `payload bpp` means entropy-coded payload bytes from `compress()`, divided by
  the unpadded input pixel count.  It is not estimated likelihood bpp.
- `delta = Extend - reference`.  A positive rate delta means Extend emits more
  bits; positive PSNR or MS-SSIM deltas mean higher reconstructed quality.
- Every reference must state whether it is a same-protocol run of the official
  implementation, a published paper/README value, or unavailable.  Do not
  compare numbers across incompatible crop, colour, padding, coder, or
  aggregation protocols as an exact reproduction claim.

## 2026-07-18 — `tcm-small/mse-l025`

### Identity and provenance

| Field | Value |
|---|---|
| Plan ID | `tcm-small/mse-l025` |
| Plan | `conf/plan/tcm-small-mse-l025.yaml` |
| Model config | `conf/model/tcm-small-legacy.yaml` |
| Model | `compressai.models.tcm.TCMLegacy` (`N=64`, `M=320`, MSE `lambda=0.025`) |
| Standard checkpoint | `weights/tcm/small-mse-l025.caext.pth` |
| Standard checkpoint SHA-256 | `2b459586afc909acbbf8a130480b2819c2e75b7dab554a8955ffb13f11c03055` |
| Raw official checkpoint SHA-256 | `ac7c2eb755562ae09418cb876cc7149d32b1148b201bb02d406bf4e935b69b40` (`weights/raw/tcm/0.025.pth.tar`) |
| Official implementation reference | [LIC-TCM commit `6c6d7a364817a4c372bd210dbbcb175f9172caa0`](https://github.com/jmliu206/LIC_TCM/tree/6c6d7a364817a4c372bd210dbbcb175f9172caa0) with the same raw checkpoint |
| Extend implementation revision | `f2cd8a9` |
| Evaluation | `python -m my.eval_standard conf/plan/tcm-small-mse-l025.yaml --dataset <dataset> --mode actual --device cuda` |
| Protocol | RGB inputs; right/bottom zero padding to a multiple of 128 and at least 256 px; crop back before quality metrics; per-image macro average |

The reference below is a local, same-dataset, same-checkpoint run of the
official LIC-TCM implementation, **not** a digitized paper R-D curve.  This is
the appropriate exact baseline for integration fidelity.

| Dataset | Images | Extend payload bpp | Extend PSNR (dB) | Extend MS-SSIM | Official-source payload bpp | Official-source PSNR | Official-source MS-SSIM | Delta bpp | Delta PSNR | Delta MS-SSIM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Kodak | 24 | 0.65344238 | 36.05555356 | 0.98604510 | 0.65296766 | 36.05555356 | 0.98604510 | +0.00047472 | +0.00000000 | +0.00000000 |
| CLIC20-pro-val | 41 | 0.46309265 | 37.06121194 | 0.98577792 | 0.46296169 | 37.06121194 | 0.98577792 | +0.00013096 | +0.00000000 | +0.00000000 |
| Tecnick | 100 | 0.43871022 | 37.12251150 | 0.98654800 | 0.43857733 | 37.12251150 | 0.98654800 | +0.00013289 | +0.00000000 | +0.00000000 |

### Verdict and boundary

`TCMLegacy` reproduces the official implementation's reconstruction under the
same protocol: forward and actual decoded outputs, PSNR, and MS-SSIM match.
The small, stable payload increase is intentional.  The official source places
all five `y` channel groups in one ANS stream; Extend uses CompressAI's native
per-group entropy streams (five `y` streams plus `z`), which adds stream
termination overhead.  Therefore this work point is accepted for numerical
reconstruction fidelity, but does **not** claim byte-identical source
bitstreams.

For rate-estimation bookkeeping, Kodak likelihood bpp is `0.65068255` while
actual payload bpp is `0.65344238` (`+0.00275983`).  That is the expected
continuous-likelihood versus integer-CDF/ANS distinction and is separate from
the official-source delta above.

## 2026-07-18 — `stf/mse-l013`

### Identity and provenance

| Field | Value |
|---|---|
| Plan ID | `stf/mse-l013` |
| Plan | `conf/plan/stf-mse-l013.yaml` |
| Model config | `conf/model/stf-legacy.yaml` |
| Model | `compressai.models.stf.STFLegacy` (MSE `lambda=0.013`) |
| Standard checkpoint | `weights/stf/mse-l013.caext.pth` |
| Standard checkpoint SHA-256 | `43044b5620d97938265962effa17b4d0b0c99e3b784495cef25b41d9175cfd8c` |
| Raw official checkpoint SHA-256 | `d4a70f32bbc4faa2c7b594e8a5168a357fdb4b3c1444b55bb9c6f0a87bac3fe9` (`weights/raw/stf/stf_013_best.pth.tar`) |
| Official implementation reference | [Googolxx/STF commit `bbcfe3a48f195eda1e3af4a103ae4d00b5b84331`](https://github.com/Googolxx/STF/tree/bbcfe3a48f195eda1e3af4a103ae4d00b5b84331), Apache-2.0, with the same raw checkpoint |
| Reference type | Official-source rerun |
| Evaluation | `python -m my.eval_standard conf/plan/stf-mse-l013.yaml --dataset <dataset> --mode actual --device cuda` |
| Protocol | RGB inputs; symmetric zero padding to a multiple of 64 and at least 256 px; crop back before quality metrics; payload divided by original pixels; per-image macro average |

The source-equivalence gate used the complete 24-image Kodak set with the same
checkpoint, CUDA device, RGB tensors, padding, crop, and macro aggregation.
Likelihood estimated bpp matched exactly, and both forward and actual decoded
reconstructions had maximum absolute delta `0.0` over the set.

| Dataset | Images | Extend payload bpp | Extend PSNR (dB) | Extend MS-SSIM | Official-source payload bpp | Official-source PSNR | Official-source MS-SSIM | Delta bpp | Delta PSNR | Delta MS-SSIM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Kodak | 24 | 0.45990668 | 33.98778132 | 0.97857915 | 0.45857069 | 33.98778132 | 0.97857915 | +0.00133599 | +0.00000000 | +0.00000000 |

### Fixed actual-coding benchmark

| Dataset | Images | Actual payload bpp | PSNR (dB) | MS-SSIM |
|---|---:|---:|---:|---:|
| Kodak | 24 | 0.45990668 | 33.98778132 | 0.97857915 |
| CLIC20-pro-val | 41 | 0.33063864 | 35.28104733 | 0.98003408 |
| Tecnick | 100 | 0.31992844 | 35.39244853 | 0.98155918 |

### Verdict and boundary

Status: **integrated, accepted with a coder boundary**. `STFLegacy` keeps the
default `SymmetricalTransFormer` unchanged and only restores the released
source implementation's Swin arithmetic order. This is necessary because the
mathematically equivalent timm execution order caused small floating-point
differences and, on two Kodak images, crossed entropy-symbol boundaries. The
independently named compatibility class eliminates that mismatch.

The official source places all 12 `y` channel slices in one ANS stream. Extend
uses CompressAI's native per-group streams (12 `y` streams plus `z`). On Kodak
this adds `65.67` bytes per image on average (range `60–76` bytes), or
`+0.00133599` bpp, while reconstruction, PSNR, and MS-SSIM remain identical.
Therefore the work point is source-equivalent for probability/reconstruction
semantics and accepted for actual coding, but it does not claim byte-identical
source bitstreams. Integer-CDF implied rate and final file/container bpp are
unavailable in the current evaluator and are not inferred from payload bpp.

## 2026-07-18 — `dcae/mse-l013`

### Identity and provenance

| Field | Value |
|---|---|
| Plan ID | `dcae/mse-l013` |
| Plan | `conf/plan/dcae-mse-l013.yaml` |
| Model config | `conf/model/dcae-legacy.yaml` |
| Model | `compressai.models.dcae.DCAELegacy` (`N=192`, `M=320`, 5 slices, MSE `lambda=0.013`) |
| Standard checkpoint | `weights/dcae/mse-l013.caext.pth` |
| Standard checkpoint SHA-256 | `ba23e0944fca51d09d9f0b6f9a736fbdbef3a82a1268e80a1b506de9e2a7c3a0` |
| Raw official checkpoint SHA-256 | `aec3992a15648195e44d5b6bc3d971a19b272335086878cf1b7c6de5b411a4c1` (`weights/raw/dcae/0.013checkpoint_best.pth.tar`, downloaded 2026-07-18) |
| Official implementation reference | [CVL-UESTC/DCAE commit `e2525a00467cbc326045674c7e5e0f1d9964604b`](https://github.com/CVL-UESTC/DCAE/tree/e2525a00467cbc326045674c7e5e0f1d9964604b), MIT, with the same raw checkpoint |
| Reference type | Official-source rerun |
| Evaluation | `python -m my.eval_standard conf/plan/dcae-mse-l013.yaml --dataset <dataset> --mode actual --device cuda` |
| Protocol | RGB inputs; symmetric zero padding to a multiple of 128 and at least 256 px; cuDNN disabled as required by the official evaluation entry points; crop back before quality metrics; payload divided by original pixels; per-image macro average |

The source-equivalence gate used the complete 24-image Kodak set with the same
checkpoint, CUDA device, RGB tensors, padding, crop, aggregation, and official
`torch.backends.cudnn.enabled = False` setting. Likelihood estimated bpp,
forward reconstruction, and actual decoded reconstruction all had maximum
absolute delta `0.0` over the set. Before the official cuDNN condition was
restored, ConvTranspose2d selected a different numerical path and seven images
crossed entropy-symbol boundaries; those candidate observations were rejected
and are not benchmark results.

| Dataset | Images | Extend payload bpp | Extend PSNR (dB) | Extend MS-SSIM | Official-source payload bpp | Official-source PSNR | Official-source MS-SSIM | Delta bpp | Delta PSNR | Delta MS-SSIM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Kodak | 24 | 0.42827691 | 34.40778836 | 0.97978667 | 0.42777846 | 34.40778836 | 0.97978667 | +0.00049845 | +0.00000000 | +0.00000000 |

### Fixed actual-coding benchmark

| Dataset | Images | Actual payload bpp | PSNR (dB) | MS-SSIM |
|---|---:|---:|---:|---:|
| Kodak | 24 | 0.42827691 | 34.40778836 | 0.97978667 |
| CLIC20-pro-val | 41 | 0.30698906 | 35.71317496 | 0.98093740 |
| Tecnick | 100 | 0.29261622 | 35.90419793 | 0.98245190 |

### Verdict and boundary

Status: **integrated, accepted with a coder boundary**. `DCAELegacy` leaves the
default `DCAE` class unchanged and preserves the released implementation's
W-MSA arithmetic and `[scales, means]` entropy-context channel order. The
legacy converter correspondingly retains the upstream first-layer weight
order; normalizing both input and weight order was algebraically equivalent
but did not preserve the floating-point accumulation path needed at entropy
quantization boundaries.

The official source places all five `y` channel slices in one ANS stream.
Extend uses CompressAI's native five `y` streams plus `z`. On Kodak this adds
`24.5` bytes per image on average (range `16–28` bytes), or `+0.00049845` bpp,
while rate-estimation and reconstruction semantics remain identical. The work
point therefore does not claim byte-identical source bitstreams. Integer-CDF
implied rate and final file/container bpp remain unavailable and are not
inferred from payload bpp.

## 2026-07-18 — `mlicpp/mse-l025-updated`

### Identity and provenance

| Field | Value |
|---|---|
| Plan ID | `mlicpp/mse-l025-updated` |
| Plan | `conf/plan/mlicpp-mse-l025.yaml` |
| Model config | `conf/model/mlicpp-legacy.yaml` |
| Model | `compressai.models.mlic.MLICPlusPlusLegacy` (`N=192`, `M=320`, 10 slices, MSE `lambda=0.025`) |
| Standard checkpoint | `weights/mlicpp/mse-l025-updated.caext.pth` |
| Standard checkpoint SHA-256 | `6eeca1dcd89b7a5ad643dd477806a9a624a88585a4c6b49d2e3fc9e50f6cf423` |
| Raw official checkpoint SHA-256 | `67af8c950a4e8ae03da9bc95b87d13fd7831063ad12b7df1f872154e0082c559` (`weights/raw/mlicpp/updated-mse-l025.pth.tar`, downloaded 2026-07-18) |
| Official implementation reference | [JiangWeibeta/MLIC commit `4aa9d2a512eb9db382172058e6c278fb0d376e17`](https://github.com/JiangWeibeta/MLIC/tree/4aa9d2a512eb9db382172058e6c278fb0d376e17), Apache-2.0, with the author-maintained corrected checkpoint published 2024-04-08 |
| Reference type | Official-source rerun |
| Evaluation | `python -m my.eval_standard conf/plan/mlicpp-mse-l025.yaml --dataset <dataset> --mode actual --device cuda` |
| Protocol | RGB inputs; right/bottom zero padding to a multiple of 64; crop back before quality metrics; payload divided by original pixels; per-image macro average |

The source-equivalence gate used the complete 24-image Kodak set with the same
checkpoint, CUDA device, input tensors, padding, crop, and aggregation.
Likelihood estimated bpp, forward reconstruction, and actual decoded
reconstruction all had maximum absolute delta `0.0`. An earlier candidate used
the library's packed half-width entropy-parameter path: it strict-loaded and
matched forward inference, but six portrait Kodak images crossed coding-symbol
boundaries. That candidate was rejected and none of its observations are
reported as benchmark results.

| Dataset | Images | Extend payload bpp | Extend PSNR (dB) | Extend MS-SSIM | Official-source payload bpp | Official-source PSNR | Official-source MS-SSIM | Delta bpp | Delta PSNR | Delta MS-SSIM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Kodak | 24 | 0.60546197 | 36.03753915 | 0.98594482 | 0.60314263 | 36.03753915 | 0.98594482 | +0.00231934 | +0.00000000 | +0.00000000 |

### Fixed actual-coding benchmark

| Dataset | Images | Actual payload bpp | PSNR (dB) | MS-SSIM |
|---|---:|---:|---:|---:|
| Kodak | 24 | 0.60546197 | 36.03753915 | 0.98594482 |
| CLIC20-pro-val | 41 | 0.44256272 | 37.06043067 | 0.98566520 |
| Tecnick | 100 | 0.41024711 | 37.15375752 | 0.98638499 |

### Verdict and boundary

Status: **integrated, accepted with a coder boundary**. `MLICPlusPlusLegacy`
leaves the default `MLICPlusPlus` unchanged. It restores the released decoder's
unclamped return value and preserves the author's full sparse checkerboard-grid
arithmetic in the actual entropy-parameter path. The packed half-width form is
algebraically equivalent, but changes CUDA `1x1` convolution accumulation order
enough to affect quantized symbols on portrait inputs.

The official source places the ten anchor and ten non-anchor groups in one `y`
ANS stream. Extend keeps its native 20 `y` streams plus `z`. On Kodak this adds
`114.0` bytes per image on average (range `100–128` bytes), or `+0.00231934`
bpp, while rate-estimation and reconstruction semantics remain identical. The
work point therefore does not claim byte-identical source bitstreams. Integer-
CDF implied rate and final file/container bpp remain unavailable and are not
inferred from payload bpp.

## 2026-07-18 — `cca/beta-03`

### Identity and provenance

| Field | Value |
|---|---|
| Plan ID | `cca/beta-03` |
| Plan | `conf/plan/cca-beta-03.yaml` |
| Model config | `conf/model/cca-legacy.yaml` |
| Model | `compressai.models.cca.CCAModelLegacy` (`M=320`, `N=192`, slice sizes `8/28/56/92/136`, code `beta=0.3`, paper `lambda=0.3`) |
| Standard checkpoint | `weights/cca/beta-03.caext.pth` |
| Standard checkpoint SHA-256 | `ea906c1228135fafb8a64676f2b1758c2b8172cec33c5b0a304db2d03a8c8a85` |
| Raw official checkpoint SHA-256 | `50ea70e77d9db871c8330c733d4306579fbf7e0079613b726f3adbc245a63313` (`weights/raw/cca/checkpoint_lambda_0.3.pth.tar`, downloaded 2026-07-18) |
| Official implementation reference | [LabShuHangGU/CCA commit `c7088d297dda5189d0ccc7f911fb60235dfd9cbc`](https://github.com/LabShuHangGU/CCA/tree/c7088d297dda5189d0ccc7f911fb60235dfd9cbc), MIT, with the same author-linked checkpoint |
| Reference type | Official-source rerun |
| Evaluation | `python -m my.eval_standard conf/plan/cca-beta-03.yaml --dataset <dataset> --mode actual --device cuda` |
| Protocol | RGB inputs; symmetric zero padding to a multiple of 128; cuDNN disabled as in the official evaluator; crop back before quality metrics; payload divided by original pixels; per-image macro average |

The source-equivalence gate used the complete 24-image Kodak set. Estimated
bpp, forward reconstruction, and actual decoded reconstruction all had maximum
absolute delta `0.0`. The initial default-model candidate strict-loaded and
round-tripped, but timm's equivalent NHWC LayerNorm kernel produced non-zero
latent, likelihood, and reconstruction deltas. It was rejected before formal
benchmarking. `CCAModelLegacy` restores the released source's explicit channel
mean/variance arithmetic while preserving the state-dict layout.

| Dataset | Images | Extend payload bpp | Extend PSNR (dB) | Extend MS-SSIM | Official-source payload bpp | Official-source PSNR | Official-source MS-SSIM | Delta bpp | Delta PSNR | Delta MS-SSIM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Kodak | 24 | 0.74427965 | 37.19806468 | 0.98918785 | 0.74380154 | 37.19806468 | 0.98918785 | +0.00047811 | +0.00000000 | +0.00000000 |

### Fixed actual-coding benchmark

| Dataset | Images | Actual payload bpp | PSNR (dB) | MS-SSIM |
|---|---:|---:|---:|---:|
| Kodak | 24 | 0.74427965 | 37.19806468 | 0.98918785 |
| CLIC20-pro-val | 41 | 0.53885466 | 38.00988914 | 0.98842320 |
| Tecnick | 100 | 0.50638933 | 38.10324904 | 0.98884783 |

### Verdict and boundary

Status: **integrated, accepted with a coder boundary**. The auxiliary CCA
likelihood branch is retained for strict checkpoint provenance but is inactive
during actual coding; the deployed stream graph is the main codec only. The
release README explicitly states that the code argument `beta` corresponds to
`lambda` in the paper, and only four pretrained points are currently linked,
so this entry makes no full-curve coverage claim.

The official source places all five variable-width `y` slices in one ANS
stream. Extend keeps its native five `y` streams plus `z`. On Kodak this adds
`23.5` bytes per image on average (range `20–28` bytes), or `+0.00047811` bpp,
while rate-estimation and reconstruction semantics remain identical. The work
point therefore does not claim byte-identical source bitstreams. Integer-CDF
implied rate and final file/container bpp remain unavailable and are not
inferred from payload bpp.

## 2026-07-18 — `hpcm-base/mse-l013`

### Identity and provenance

| Field | Value |
|---|---|
| Plan ID | `hpcm-base/mse-l013` |
| Plan | `conf/plan/hpcm-base-mse-l013.yaml` |
| Model config | `conf/model/hpcm-base.yaml` |
| Model | `compressai.models.hpcm.HPCMBase` (`M=320`, `N=256`, MSE `lambda=0.013`) |
| Standard checkpoint | `weights/hpcm/base-mse-l013.caext.pth` |
| Standard checkpoint SHA-256 | `bb56da15b88fdbce0ee8dbd5d30af52335c8b5947ab426fba5c29bbdcfb4eb87` |
| Raw official checkpoint SHA-256 | `e5482944f70d7ed75109f291ac0af782670c513733acda97f813ffef7fca247d` (`weights/raw/hpcm/base-mse-l013.pth.tar`, downloaded 2026-07-18) |
| Official implementation reference | [lyq133/LIC-HPCM release-era commit `d37e2b3dc06f0400f5b0b0527578ef4d78bf5b36`](https://github.com/lyq133/LIC-HPCM/tree/d37e2b3dc06f0400f5b0b0527578ef4d78bf5b36), MIT, with the author-linked Base `lambda=0.013` checkpoint |
| Reference type | Official-source rerun |
| Evaluation | `python -m my.eval_standard conf/plan/hpcm-base-mse-l013.yaml --dataset <dataset> --mode actual --device cuda` |
| Protocol | RGB inputs; symmetric zero padding to a multiple of 256; crop back before quality metrics; payload divided by original pixels; per-image macro average; cuDNN enabled |

The source-equivalence gate used all 24 Kodak images with the same raw
checkpoint, CUDA device, source scale table (`0.12` to `64`, 60 logarithmic
levels), padding, crop, and metric protocol. Estimated `y` and `z` bpp each had
maximum absolute delta `0.0`. Forward reconstruction had maximum absolute
delta `2.3841858e-7`, and actual decoded reconstruction had maximum absolute
delta `1.1920929e-7`. Both the progressive `y` stream and `z` stream were
byte-identical for every image, including their lengths and ordering.

| Dataset | Images | Extend payload bpp | Extend PSNR (dB) | Extend MS-SSIM | Official-source payload bpp | Official-source PSNR | Official-source MS-SSIM | Delta bpp | Delta PSNR | Delta MS-SSIM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Kodak | 24 | 0.41259087 | 34.22222270 | 0.97815031 | 0.41259087 | 34.22222279 | 0.97815029 | +0.00000000 | -0.00000009 | +0.00000002 |

### Fixed actual-coding benchmark

| Dataset | Images | Actual payload bpp | PSNR (dB) | MS-SSIM |
|---|---:|---:|---:|---:|
| Kodak | 24 | 0.41259087 | 34.22222270 | 0.97815031 |
| CLIC20-pro-val | 41 | 0.29624866 | 35.52790926 | 0.97959415 |
| Tecnick | 100 | 0.28125622 | 35.64618086 | 0.98108742 |

### Verdict and boundary

Status: **integrated and source-equivalent** for the Base MSE
`lambda=0.013` work point. The released source creates ten all-one progressive
fusion tensors as unregistered list Parameters, so they are absent from the
official checkpoint. Upstream commit `bfd3514be8e755e33d01ce40d6365d3e0a5e6c3c`
later registered the same values in a `ParameterList` as a DataParallel fix.
The model-specific converter materializes exactly these ten deterministic
all-one tensors in the standard artifact; no learned checkpoint value is
invented or discarded.

The official prebuilt entropy extension targets Python 3.8. The integrated
runtime retains the released HPCM model and hierarchical 2/4/8-step schedule,
but replaces that wrapper with CompressAI's native rANS binding. A controlled
multi-chunk cross-decode probe showed byte identity between the two bindings,
and the full Kodak gate confirmed byte-identical model streams. The vendored
MIT source is isolated under `_hpcm_legacy`; the temporary official clone,
compiled probe extensions, raw/standard weights, and oracle artifacts are not
runtime or Git dependencies. Integer-CDF implied rate and final file/container
bpp remain unavailable and are not inferred from payload bpp.

## Entry template

Copy this section for each newly integrated work point; leave a metric as
`unavailable` rather than inferring it.

```markdown
## YYYY-MM-DD — `<id>/<run_id>`

| Field | Value |
|---|---|
| Plan | `conf/plan/...yaml` |
| Model config / type | |
| Standard checkpoint SHA-256 | |
| Raw checkpoint and source revision | |
| Extend revision | |
| Evaluation command and protocol | |

| Dataset | Images | Extend payload bpp | Extend PSNR | Extend MS-SSIM | Reference type/source | Reference metrics | Delta | Verdict |
|---|---:|---:|---:|---:|---|---|---|---|

### Boundary / explanation
```
