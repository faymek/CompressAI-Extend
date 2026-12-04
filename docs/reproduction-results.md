# Reproduction Results

This is the append-only record for integrated model work points.  Each entry
ties a YAML plan ID to an immutable standard checkpoint, the measured result,
and a clearly classified reference.  It is the source of truth for deciding
whether a later integration reproduces its intended implementation.

## Recording rules

- The work-point key is `<id>/<run_id>` from its `conf/plan/*.yaml` file.
- `payload bpp` normally means entropy-coded payload bytes from `compress()`,
  divided by the unpadded input pixel count.  A card that explicitly declares
  `eval.actual_coding_protocol: file-container` instead counts every byte of
  that documented author container.  It is not estimated likelihood bpp.
- `delta = Extend - reference`.  A positive rate delta means Extend emits more
  bits; positive PSNR or MS-SSIM deltas mean higher reconstructed quality.
- Complete-dataset estimated/actual rate consistency uses
  `abs(estimated_bpp - actual_payload_bpp) / actual_payload_bpp * 100%`; each
  fixed dataset must be at most `3%`. Actual coding and per-image finite checks
  are required for the operational verdict. Source-equivalence is recorded on
  a separate diagnostic axis and does not block a finite standard-only batch.
- Run the normal batch evaluator for all declared labels and datasets. It records
  coding failures, checks metric finiteness and returns nonzero when execution
  fails. Rate gaps remain visible in the result and are interpreted using the
  card's recorded scientific boundaries.
- Historical entries below mention the result validators used at evaluation
  time. Those standalone commands have since been removed; the entries remain
  unchanged as provenance records.
- Every reference must state whether it is a same-protocol run of the official
  implementation, a published paper/README value, or unavailable.  Do not
  compare numbers across incompatible crop, colour, padding, coder, or
  aggregation protocols as an exact reproduction claim.
- Operational reporting first answers whether the converted standard artifacts
  load and complete the full card batch. When available, compare aggregate
  actual bpp, PSNR and MS-SSIM with the pre-integration implementation using
  the same checkpoint and protocol; use paper/README values only as a
  protocol-qualified fallback. Tensorwise maximum deltas and byte identity are
  diagnostics, not standalone reasons to call a standard batch unusable.

## 2026-07-18 — `tcm-small/mse-l025`

### Identity and provenance

| Field | Value |
|---|---|
| Plan ID | `tcm-small/mse-l025` |
| Plan | `conf/plan/tcm-small.yaml` (`curve.default: mse-l025`) |
| Model declaration | Inline in `conf/plan/tcm-small.yaml` |
| Model | `compressai.models.tcm.TCMLegacy` (`N=64`, `M=320`, MSE `lambda=0.025`) |
| Standard checkpoint | `weights/tcm/small-mse-l025.caext.pth` |
| Standard checkpoint SHA-256 | `2b459586afc909acbbf8a130480b2819c2e75b7dab554a8955ffb13f11c03055` |
| Raw official checkpoint SHA-256 | `ac7c2eb755562ae09418cb876cc7149d32b1148b201bb02d406bf4e935b69b40` (`weights/raw/tcm/0.025.pth.tar`) |
| Official implementation reference | [LIC-TCM commit `6c6d7a364817a4c372bd210dbbcb175f9172caa0`](https://github.com/jmliu206/LIC_TCM/tree/6c6d7a364817a4c372bd210dbbcb175f9172caa0) with the same raw checkpoint |
| Extend implementation revision | `f2cd8a9` |
| Evaluation | `python -m compressai.evaluation.image conf/plan/tcm-small.yaml --dataset <dataset> --mode actual --device cuda` |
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

## 2026-07-18 — `tcm-small` complete MSE curve and `tcm-large/mse-l05`

All six TCM Small release points and the independent TCM Large release point
were prepared as standard artifacts, fresh strict-loaded, compared against
LIC-TCM commit `6c6d7a364817a4c372bd210dbbcb175f9172caa0` on all 24 Kodak
images, and evaluated on CUDA with the standard-only batch card. For every
point, author and Extend forward reconstruction, likelihood tensors, and
actual decoded reconstruction had maximum absolute delta `0.0`. Extend keeps
native per-group streams, so byte identity is not expected; the mean Kodak
payload overhead was 23.33–24.83 bytes/image for Small and 25.33 bytes/image
for Large.

| Point | Raw SHA-256 | Standard SHA-256 |
|---|---|---|
| Small l0.0025 | `9a3602a7…3f0d` | `f83c1ad5…da3a` |
| Small l0.0035 | `2bdb3abf…220d` | `0b7053cb…dd07` |
| Small l0.0067 | `3aa66883…2807` | `cc428e0c…fb50` |
| Small l0.013 | `5256ab3c…e8dc` | `f4377a04…d96` |
| Small l0.025 | `ac7c2eb7…b40` | `2b459586…055` |
| Small l0.05 | `0ddd432a…248b` | `42722007…443` |
| Large l0.05 | `7405d025…a894` | `48da0bf9…686` |

| Point | Dataset | Actual bpp | Estimated bpp | Gap | PSNR | MS-SSIM |
|---|---|---:|---:|---:|---:|---:|
| Small l0.0025 | Kodak / CLIC / Tecnick | 0.162238 / 0.118819 / 0.128021 | 0.161105 / 0.118264 / 0.127448 | 0.699% / 0.467% / 0.448% | 30.0419 / 31.9007 / 32.0704 | 0.943301 / 0.955967 / 0.962625 |
| Small l0.0035 | Kodak / CLIC / Tecnick | 0.204956 / 0.148537 / 0.155356 | 0.203485 / 0.147755 / 0.154602 | 0.718% / 0.526% / 0.485% | 30.8568 / 32.6531 / 32.8240 | 0.953349 / 0.962905 / 0.967953 |
| Small l0.0067 | Kodak / CLIC / Tecnick | 0.312534 / 0.222901 / 0.222185 | 0.310759 / 0.221928 / 0.221312 | 0.568% / 0.436% / 0.393% | 32.5334 / 34.1177 / 34.2749 | 0.968767 / 0.973367 / 0.976099 |
| Small l0.013 | Kodak / CLIC / Tecnick | 0.455855 / 0.320366 / 0.309942 | 0.453820 / 0.319391 / 0.309119 | 0.446% / 0.304% / 0.265% | 34.1344 / 35.4703 / 35.5981 | 0.979258 / 0.980532 / 0.982006 |
| Small l0.025 | Kodak / CLIC / Tecnick | 0.653442 / 0.463093 / 0.438710 | 0.650683 / 0.461472 / 0.437347 | 0.422% / 0.350% / 0.311% | 36.0556 / 37.0612 / 37.1225 | 0.986045 / 0.985778 / 0.986548 |
| Small l0.05 | Kodak / CLIC / Tecnick | 0.899811 / 0.656162 / 0.613649 | 0.896477 / 0.654062 / 0.611975 | 0.370% / 0.320% / 0.273% | 37.9774 / 38.6857 / 38.6707 | 0.990714 / 0.989934 / 0.990094 |
| Large l0.05 | Kodak / CLIC / Tecnick | 0.872504 / 0.637450 / 0.592564 | 0.869092 / 0.635332 / 0.590680 | 0.391% / 0.332% / 0.318% | 38.0440 / 38.7518 / 38.7390 | 0.990780 / 0.989971 / 0.990073 |

Verdict: TCM Small MSE is a fully integrated six-point curve; TCM Large
l0.05 is independently integrated. Both are accepted with the documented
native group-stream boundary. TCM Base remains architecture-only because no
official N=96 checkpoint is available.

## 2026-07-18 — `stf/mse-l013`

### Identity and provenance

| Field | Value |
|---|---|
| Plan ID | `stf/mse-l013` |
| Plan | `conf/plan/stf-mse.yaml` |
| Model declaration | Inline in `conf/plan/stf-mse.yaml` |
| Model | `compressai.models.stf.STFLegacy` (MSE `lambda=0.013`) |
| Standard checkpoint | `weights/stf/mse-l013.caext.pth` |
| Standard checkpoint SHA-256 | `43044b5620d97938265962effa17b4d0b0c99e3b784495cef25b41d9175cfd8c` |
| Raw official checkpoint SHA-256 | `d4a70f32bbc4faa2c7b594e8a5168a357fdb4b3c1444b55bb9c6f0a87bac3fe9` (`weights/raw/stf/stf_013_best.pth.tar`) |
| Official implementation reference | [Googolxx/STF commit `bbcfe3a48f195eda1e3af4a103ae4d00b5b84331`](https://github.com/Googolxx/STF/tree/bbcfe3a48f195eda1e3af4a103ae4d00b5b84331), Apache-2.0, with the same raw checkpoint |
| Reference type | Official-source rerun |
| Evaluation | `python -m compressai.evaluation.batch conf/plan/stf-mse.yaml --labels mse-l013 --datasets <dataset> --mode both` |
| Protocol | RGB inputs; symmetric zero padding to a multiple of 64 and at least 256 px; crop back before quality metrics; payload divided by original pixels; per-image macro average |

The source-equivalence gate used the complete 24-image Kodak set with the same
checkpoint, CUDA device, RGB tensors, padding, crop, and macro aggregation.
Likelihood estimated bpp matched exactly, and both forward and actual decoded
reconstructions had maximum absolute delta `0.0` over the set.

| Dataset | Images | Extend payload bpp | Extend PSNR (dB) | Extend MS-SSIM | Official-source payload bpp | Official-source PSNR | Official-source MS-SSIM | Delta bpp | Delta PSNR | Delta MS-SSIM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Kodak | 24 | 0.45990668 | 33.98778132 | 0.97857915 | 0.45857069 | 33.98778132 | 0.97857915 | +0.00133599 | +0.00000000 | +0.00000000 |

### Fixed actual-coding benchmark

| Dataset | Images | Actual bpp | Estimated bpp | Gap | PSNR | MS-SSIM |
|---|---:|---:|---:|---:|---:|---:|
| Kodak | 24 | 0.45990668 | 0.45637768 | 0.767330% | 33.98778132 | 0.97857915 |
| CLIC20-pro-val | 41 | 0.33063864 | 0.32839039 | 0.679970% | 35.28104733 | 0.98003408 |
| Tecnick | 100 | 0.31992844 | 0.31793163 | 0.624143% | 35.39244853 | 0.98155918 |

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

### 2026-07-19 full MSE curve completion

The remaining five labels were run together after their own full-Kodak CUDA
author-source gates. The author checkout at
`bbcfe3a48f195eda1e3af4a103ae4d00b5b84331` was clean; existing standard
artifacts were metadata-validated and fresh strict-loaded. Every point had
`0.0` maximum delta for forward, likelihood, and actual reconstruction over 24
finite images.

| Label | Raw SHA-256 | Standard SHA-256 | Standard-author bytes/image (mean; range) |
|---|---|---|---:|
| mse-l0018 | `a21e000c855892a07829ec065cc9e46610bd3a9948fd54935f3d63bb5e40f12b` | `a070ab0cb49c2d44a9caf4318d4cf77047210cf727c19d92d83baad0f9c77ecb` | 67.3333; 60–72 |
| mse-l0035 | `aa41d3b18db966c811d4f700de09ea359b84308f1eb346f32001df1cede80d25` | `921c80286dfb9f67c865155bdd9a3040f1e895885b6076181976f5f3c5b3e33e` | 68.6667; 64–80 |
| mse-l0067 | `31417ab73d95188e2cb1c98b6ee680fc83dffe87cc993eebed91e59b4a9b89d2` | `808d38a9b836f460ff53f909cea40c86461a805c09d9c4627d5eda7532261a1c` | 67.6667; 56–76 |
| mse-l025 | `332c4ce421ce9778a8da3afd364496a2db13396d8ab10a5f95c72073b6ac199a` | `1c7f64d8ab1ce4983417ae6698d2c884bf69fda3c5fa3c7bb1862cea7b5b0ffc` | 66.1667; 60–72 |
| mse-l0483 | `34972da47d7a8a1526a60026c013b142282178a14462798379127c7eb3d66a85` | `5d06c749b99db58873327c8920c60df7da052c0edca728cb1f7e3d145ae720c3` | 65.3333; 52–76 |

| Label | Dataset | Images | Actual bpp | Estimated bpp | Gap | PSNR | MS-SSIM |
|---|---|---:|---:|---:|---:|---:|---:|
| l0018 | Kodak | 24 | 0.11675686 | 0.11518844 | 1.343328% | 28.89489029 | 0.92737627 |
| l0018 | CLIC20-pro-val | 41 | 0.09232734 | 0.09243529 | 0.116915% | 30.78387083 | 0.94437656 |
| l0018 | Tecnick | 100 | 0.10486689 | 0.10556556 | 0.666244% | 30.94571087 | 0.95361576 |
| l0035 | Kodak | 24 | 0.18595717 | 0.18420363 | 0.942979% | 30.38550101 | 0.95035291 |
| l0035 | CLIC20-pro-val | 41 | 0.14139665 | 0.14164558 | 0.176046% | 32.19169126 | 0.96034351 |
| l0035 | Tecnick | 100 | 0.15086533 | 0.15149126 | 0.414890% | 32.38839900 | 0.96591165 |
| l0067 | Kodak | 24 | 0.30161879 | 0.29899854 | 0.868728% | 32.13383441 | 0.96757047 |
| l0067 | CLIC20-pro-val | 41 | 0.22485694 | 0.22492729 | 0.031286% | 33.69993914 | 0.97187955 |
| l0067 | Tecnick | 100 | 0.22168800 | 0.22145920 | 0.103210% | 33.85249465 | 0.97486195 |
| l025 | Kodak | 24 | 0.64434814 | 0.64056339 | 0.587378% | 35.80763359 | 0.98545994 |
| l025 | CLIC20-pro-val | 41 | 0.46324837 | 0.46112842 | 0.457628% | 36.78242589 | 0.98516350 |
| l025 | Tecnick | 100 | 0.44362489 | 0.44312971 | 0.111621% | 36.84473150 | 0.98599496 |
| l0483 | Kodak | 24 | 0.90434435 | 0.90016097 | 0.462587% | 37.70897557 | 0.99017060 |
| l0483 | CLIC20-pro-val | 41 | 0.66255661 | 0.66018066 | 0.358603% | 38.39175492 | 0.98939035 |
| l0483 | Tecnick | 100 | 0.62243511 | 0.62126525 | 0.187949% | 38.36598912 | 0.98963671 |

All actual and estimate modes contain complete finite 24/41/100 records and
all dataset-level gaps pass 3%. Together with the independently rechecked
l0.013 point above, the six-point STF MSE card is now **fully integrated**;
no label inherits another label's verdict.

## 2026-07-18 — `dcae/mse-l013`

> Historical protocol record only. This run explicitly disabled cuDNN to
> match the author's evaluation entry point. Point-level backend switches have
> since been removed from the unified CUDA protocol, so this section does not
> establish a current `integrated` verdict. All six DCAE MSE points, including
> `mse-l013`, require a new author-source gate under the current unified
> CUDA/cuDNN
> protocol before any point can be marked integrated.

### Identity and provenance

| Field | Value |
|---|---|
| Plan ID | `dcae/mse-l013` |
| Plan | `conf/plan/dcae-mse.yaml` |
| Model declaration | Inline in `conf/plan/dcae-mse.yaml` |
| Model | `compressai.models.dcae.DCAELegacy` (`N=192`, `M=320`, 5 slices, MSE `lambda=0.013`) |
| Standard checkpoint | `weights/dcae/mse-l013.caext.pth` |
| Standard checkpoint SHA-256 | `ba23e0944fca51d09d9f0b6f9a736fbdbef3a82a1268e80a1b506de9e2a7c3a0` |
| Raw official checkpoint SHA-256 | `aec3992a15648195e44d5b6bc3d971a19b272335086878cf1b7c6de5b411a4c1` (`weights/raw/dcae/0.013checkpoint_best.pth.tar`, downloaded 2026-07-18) |
| Official implementation reference | [CVL-UESTC/DCAE commit `e2525a00467cbc326045674c7e5e0f1d9964604b`](https://github.com/CVL-UESTC/DCAE/tree/e2525a00467cbc326045674c7e5e0f1d9964604b), MIT, with the same raw checkpoint |
| Reference type | Official-source rerun |
| Evaluation | `python -m compressai.evaluation.batch conf/plan/dcae-mse.yaml --labels mse-l013 --datasets <dataset> --mode both` |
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

Historical status: **accepted with a coder boundary under the retired
cuDNN-off protocol**. Current status: **rejected under the unified CUDA
protocol; not integrated**.
`DCAELegacy` leaves the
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

### Current unified CUDA source-gate results

The author checkout was locked at commit
`e2525a00467cbc326045674c7e5e0f1d9964604b` with no source modifications.
All six MSE labels were independently metadata-validated and fresh
strict-loaded, then completed all 24 Kodak images with finite tensors.

| Label | Raw SHA-256 | Standard SHA-256 | Forward max abs | Likelihood max abs | Actual max abs | Extend minus author bytes/image |
|---|---|---|---:|---:|---:|---:|
| l0.0018 | `373a7483f0fc2b8b8923e84756bf15f3bf5f8757f55c749004605b8f7a6910f8` | `0900e6f18d076b29a95c0c81378c8670c63b7306880f4f10d9c24a1263a4acaa` | 0.19670463 | 0.97990596 | 1.0 | 24.8333 |
| l0.0035 | `e18178596cf83124158045a8f0c114cede9a02202fc7489929fddefd2b396966` | `b277fc642899d54d1884b90cefcabb9823b44e8bbc5ace4659a6e61f4f0eef77` | 0.12886977 | 0.99630511 | 1.0 | 24.8333 |
| l0.0067 | `9c8896b7f86286dbf5492fa7335b706657672817a7949b05263f681164177584` | `30a1acdd2169fb8b1ba36bb0861301b789136e96ee829059cae420fecd23f3f4` | 0.12428838 | 0.99101156 | 1.0 | 24.5000 |
| l0.013 | `aec3992a15648195e44d5b6bc3d971a19b272335086878cf1b7c6de5b411a4c1` | `ba23e0944fca51d09d9f0b6f9a736fbdbef3a82a1268e80a1b506de9e2a7c3a0` | 0.08568352 | 0.99978977 | 1.0 | 24.3333 |
| l0.025 | `fea42668bc91d5e319fbd73d257cca5a1b5b01d3a6854978d36fa43dbe2ebfa9` | `baae3c8c48a67a7515b16412ce5db87497b826e65c39828f3734ec7870696e38` | 0.07788429 | 0.98902589 | 1.0 | 22.8333 |
| l0.05 | `e9a19cde948bd366562a066a8f187ab9bfaf13339588a5754e4689f4ec31614f` | `7b3f5629a19e6e0b85d985c97458bd0e2fce4154ef8384268ff90e0ab72449a2` | 0.06932634 | 0.99778754 | 1.0 | 23.6667 |

The byte overhead is the expected one-author-stream versus five-Extend-stream
coder boundary. It cannot explain the large reconstruction and likelihood
deltas. Consequently every MSE point is rejected, none enters the current
post-source three-dataset batch, `integrated_points` is empty, and the card has
no remaining MSE labels. The MS-SSIM curve remains a separate card and inherits
none of these verdicts.

## 2026-07-19 — `dcae` MS-SSIM full-curve source rejection

The separate MS-SSIM card used the same locked, unchanged author checkout and
ran all six objective-specific checkpoints independently. Every point was
metadata-validated, fresh strict-loaded, and completed all 24 finite Kodak
comparisons.

| Label | Raw SHA-256 | Standard SHA-256 | Forward max abs | Likelihood max abs | Actual max abs | Extend minus author bytes/image |
|---|---|---|---:|---:|---:|---:|
| l2.4 | `28ba49f6d3a2122ac8f105a37d46731fa1cd07af4303575572b132bcf4d813c7` | `75399378c50ff5e161c11593a5f376dc85e15e33fe7a49fadfd2d41a68b813f1` | 0.17864341 | 0.99278522 | 1.0 | 24.0000 |
| l4.58 | `6a5acfbbbf9e2acd3457a37afe8ba90d45864e42a6242a763cf6c0b294e05e8c` | `cff464209e45b38cb87887eb9bf0c77e312871c4b51e92907559e3ee66812be3` | 0.14352131 | 0.83918089 | 1.0 | 24.0000 |
| l8.73 | `ce47ba2de590f8f703196adecf5c6e0bdc6f03f3482485bfba7b3056c7daeb51` | `7fa70221d19df108e89a46280854c094cb448e2325a682036c2e7580cd3dfe58` | 0.16705912 | 0.95893061 | 1.0 | 23.8333 |
| l16.64 | `65b30f798061521f350f237d2ea4bb766c5eb146b4b8479972533fb56e8b46a8` | `d4a409a4516978f7f3cb82e09343f325e689106cd0242e869a8490c8ddfc40b7` | 0.24601227 | 0.99645787 | 1.0 | 25.3333 |
| l31.73 | `185877e8c14fdafffb50850746f5a120a4b9f562197a120f9a358662fcd8d4a5` | `9ddc893d61502776a093a5f114a2568939b1fa64acbdb3a5adf3162ec9637431` | 0.21252978 | 0.97793305 | 1.0 | 24.3333 |
| l60.5 | `f809d240472046e12d9e18610397187a1913590bf835e54b2cfc1a4317dcebe8` | `56ff045661b05afb88f88e2a3f25b76b3bd605cf6675df698a6d4bc8633fd468` | 0.17076576 | 0.98560458 | 1.0 | 25.0000 |

The expected one-stream versus five-group-stream overhead remains only a coder
boundary; it does not explain these semantic deltas. All six MS-SSIM points
are therefore rejected under the current protocol, none proceeds to the
post-source three-dataset batch, and the MSE card contributes no verdict.

## 2026-07-18 — `mlicpp/mse-l025-updated`

### Identity and provenance

| Field | Value |
|---|---|
| Plan ID | `mlicpp/mse-l025-updated` |
| Plan | `conf/plan/mlicpp-mse-l025.yaml` |
| Model declaration | Inline in `conf/plan/mlicpp-mse-l025.yaml` |
| Model | `compressai.models.mlic.MLICPlusPlusLegacy` (`N=192`, `M=320`, 10 slices, MSE `lambda=0.025`) |
| Standard checkpoint | `weights/mlicpp/mse-l025-updated.caext.pth` |
| Standard checkpoint SHA-256 | `6eeca1dcd89b7a5ad643dd477806a9a624a88585a4c6b49d2e3fc9e50f6cf423` |
| Raw official checkpoint SHA-256 | `67af8c950a4e8ae03da9bc95b87d13fd7831063ad12b7df1f872154e0082c559` (`weights/raw/mlicpp/updated-mse-l025.pth.tar`, downloaded 2026-07-18) |
| Official implementation reference | [JiangWeibeta/MLIC commit `4aa9d2a512eb9db382172058e6c278fb0d376e17`](https://github.com/JiangWeibeta/MLIC/tree/4aa9d2a512eb9db382172058e6c278fb0d376e17), Apache-2.0, with the author-maintained corrected checkpoint published 2024-04-08 |
| Reference type | Official-source rerun |
| Evaluation | `python -m compressai.evaluation.image conf/plan/mlicpp-mse-l025.yaml --dataset <dataset> --mode actual --device cuda` |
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

## 2026-07-18 — `cca/beta-03` (historical cuDNN-off protocol)

### Identity and provenance

| Field | Value |
|---|---|
| Plan ID | `cca/beta-03` |
| Plan | `conf/plan/cca-mse.yaml` |
| Model declaration | Inline in `conf/plan/cca-mse.yaml` |
| Model | `compressai.models.cca.CCAModelLegacy` (`M=320`, `N=192`, slice sizes `8/28/56/92/136`, code `beta=0.3`, paper `lambda=0.3`) |
| Standard checkpoint | `weights/cca/beta-03.caext.pth` |
| Standard checkpoint SHA-256 | `ea906c1228135fafb8a64676f2b1758c2b8172cec33c5b0a304db2d03a8c8a85` |
| Raw official checkpoint SHA-256 | `50ea70e77d9db871c8330c733d4306579fbf7e0079613b726f3adbc245a63313` (`weights/raw/cca/checkpoint_lambda_0.3.pth.tar`, downloaded 2026-07-18) |
| Official implementation reference | [LabShuHangGU/CCA commit `c7088d297dda5189d0ccc7f911fb60235dfd9cbc`](https://github.com/LabShuHangGU/CCA/tree/c7088d297dda5189d0ccc7f911fb60235dfd9cbc), MIT, with the same author-linked checkpoint |
| Reference type | Official-source rerun |
| Evaluation | Historical evaluator with the now-removed cuDNN-off condition |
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

### Current uniform CUDA protocol verdict

The model-card-level cuDNN-off condition was removed by user decision. Under
the current uniform CUDA/cuDNN protocol, all four prepared points fail the
complete Kodak author-source gate and therefore do not proceed to a new
three-dataset formal benchmark:

| Point | Standard SHA-256 | Forward max abs | Likelihood max abs | Actual reconstruction max abs | Current status |
|---|---|---:|---:|---:|---|
| beta=0.3 | `ea906c12…a85` | 0.07743162 | 0.99999088 | 1.0 | rejected |
| beta=0.85 | `86c2fb75…877` | 0.07540989 | 0.99903578 | 1.0 | rejected |
| beta=1.8 | `75c7074b…6a7` | 0.09504268 | 0.99805140 | 1.0 | rejected |
| beta=3.5 | `b22bce6a…2cfa` | 0.11165816 | 0.99723268 | 1.0 | rejected |

The earlier beta=0.3 numbers remain historical evidence for the explicitly
different backend protocol; they are not the current card's integrated
verdict, and no point-level backend switch is restored.

## 2026-07-18 — `hpcm-base/mse-l013`

### Identity and provenance

| Field | Value |
|---|---|
| Plan ID | `hpcm-base/mse-l013` |
| Plan | `conf/plan/hpcm-base-mse.yaml` (the self-contained six-point MSE card; this historical result is its `mse-l013` point) |
| Model declaration | Inline in `conf/plan/hpcm-base-mse.yaml` |
| Model | `compressai.models.hpcm.HPCMBase` (`M=320`, `N=256`, MSE `lambda=0.013`) |
| Standard checkpoint | `weights/hpcm/base-mse-l013.caext.pth` |
| Standard checkpoint SHA-256 | `bb56da15b88fdbce0ee8dbd5d30af52335c8b5947ab426fba5c29bbdcfb4eb87` |
| Raw official checkpoint SHA-256 | `e5482944f70d7ed75109f291ac0af782670c513733acda97f813ffef7fca247d` (`weights/raw/hpcm/base-mse-l013.pth.tar`, downloaded 2026-07-18) |
| Official implementation reference | [lyq133/LIC-HPCM release-era commit `d37e2b3dc06f0400f5b0b0527578ef4d78bf5b36`](https://github.com/lyq133/LIC-HPCM/tree/d37e2b3dc06f0400f5b0b0527578ef4d78bf5b36), MIT, with the author-linked Base `lambda=0.013` checkpoint |
| Reference type | Official-source rerun |
| Evaluation | `uv run --group eval python -m compressai.evaluation.image conf/plan/hpcm-base-mse.yaml --dataset <dataset> --mode actual --device cuda` |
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

### 2026-07-21 — complete HPCM Base MSE curve

The old mixed-objective plan was replaced by the self-contained
`conf/plan/hpcm-base-mse.yaml`. It contains only the six Base MSE labels
(`lambda=0.0018, 0.0035, 0.0067, 0.013, 0.025, 0.0483`); the released
MS-SSIM curve is deliberately not represented or implied by this card.

Every label uses an author-released raw checkpoint, the same minimal converter
for the ten deterministic unregistered fusion tensors, a fresh strict load of
the resulting standard artifact, and the uniform CUDA protocol. The complete
batch result is `results/hpcm-base-mse.json` (SHA-256
`a39e0d234b996cd8f4613e60c8168e238a334e95b800edd7005586ac54f3dae2`).
`compressai/evaluation/validation.py` verified all
`6 × 3 × 2 × (24 + 41 + 100) = 1,980` actual/estimate records, file coverage,
finite values, live artifact hashes, and every estimated/actual rate gap.

| Label | Dataset | Images | Actual payload bpp | Estimated bpp | Gap | PSNR (dB) | MS-SSIM |
|---|---|---:|---:|---:|---:|---:|---:|
| mse-l0018 | Kodak | 24 | 0.12125312 | 0.12064014 | 0.505538% | 29.4044 | 0.930710 |
| mse-l0018 | CLIC20-pro-val | 41 | 0.09157773 | 0.09126189 | 0.344888% | 31.2240 | 0.946217 |
| mse-l0018 | Tecnick | 100 | 0.09926067 | 0.09892944 | 0.333694% | 31.3791 | 0.954813 |
| mse-l0035 | Kodak | 24 | 0.17588976 | 0.17521021 | 0.386349% | 30.7629 | 0.951066 |
| mse-l0035 | CLIC20-pro-val | 41 | 0.13090501 | 0.13051084 | 0.301108% | 32.5234 | 0.960658 |
| mse-l0035 | Tecnick | 100 | 0.13593956 | 0.13554021 | 0.293770% | 32.7161 | 0.966284 |
| mse-l0067 | Kodak | 24 | 0.27289836 | 0.27195749 | 0.344769% | 32.4073 | 0.966632 |
| mse-l0067 | CLIC20-pro-val | 41 | 0.19837930 | 0.19786112 | 0.261206% | 33.9914 | 0.971491 |
| mse-l0067 | Tecnick | 100 | 0.19550178 | 0.19498540 | 0.264129% | 34.1584 | 0.974793 |
| mse-l013 | Kodak | 24 | 0.41259087 | 0.41147714 | 0.269936% | 34.2222 | 0.978150 |
| mse-l013 | CLIC20-pro-val | 41 | 0.29624866 | 0.29555768 | 0.233242% | 35.5279 | 0.979594 |
| mse-l013 | Tecnick | 100 | 0.28125622 | 0.28060913 | 0.230074% | 35.6461 | 0.981087 |
| mse-l025 | Kodak | 24 | 0.58999634 | 0.58848481 | 0.256192% | 36.0362 | 0.985489 |
| mse-l025 | CLIC20-pro-val | 41 | 0.42358189 | 0.42264816 | 0.220437% | 37.0324 | 0.985021 |
| mse-l025 | Tecnick | 100 | 0.39426489 | 0.39346154 | 0.203758% | 37.0835 | 0.985830 |
| mse-l0483 | Kodak | 24 | 0.82090251 | 0.81886966 | 0.247635% | 37.7871 | 0.990199 |
| mse-l0483 | CLIC20-pro-val | 41 | 0.60297636 | 0.60169548 | 0.212427% | 38.4992 | 0.989371 |
| mse-l0483 | Tecnick | 100 | 0.56069022 | 0.55950201 | 0.211920% | 38.4695 | 0.989505 |

All 18 dataset-level gaps are below the card-local 3% tolerance
(`0.203758%`–`0.505538%`). The author-source rerun remains an exact
payload/stream diagnostic for `mse-l013` only; its historical actual bpp is
reproduced above. The other five labels are accepted on the standard-artifact
operational protocol, without claiming inherited source equivalence or a
published same-protocol tensor comparison.

### 2026-07-22 — complete HPCM Base MS-SSIM curve

`conf/plan/hpcm-base-msssim.yaml` is a separate six-point MS-SSIM card for
author lambdas `2.4, 4.58, 8.73, 16.64, 31.73, 60.5`. It shares the declared
HPCM Base architecture and deterministic ten-fusion-scale prepare converter
with the MSE implementation, but inherits neither that card's source diagnostic
nor any loading or rate verdict. Every author raw checkpoint was SHA-pinned,
converted only to materialize the ten fixed all-one scales, CDF-updated, saved
as a standard artifact, and fresh metadata-validated plus strict-loaded.

The complete CUDA result is `results/hpcm-base-msssim.json` (SHA-256
`4224c9a728b6668697f00cc98f8df81871164ace246ddd105e0cccc6d0d3f27f`).
`compressai/evaluation/validation.py` verified the full
`6 × 3 × 2 × (24 + 41 + 100) = 1,980` actual/estimate records, original-file
coverage and order, finite values, aggregate consistency, live artifact hashes,
and all 18 dataset-average rate gaps. The author checkpoints / published curve
are the reference family; no fresh author-source rerun is claimed for this
separate objective.

| Label | Dataset | Images | Actual payload bpp | Estimated bpp | Gap | PSNR (dB) | MS-SSIM |
|---|---|---:|---:|---:|---:|---:|---:|
| msssim-l24 | Kodak | 24 | 0.09735786 | 0.09689604 | 0.474346% | 25.9844 | 0.950986 |
| msssim-l24 | CLIC20-pro-val | 41 | 0.08189200 | 0.08163987 | 0.307879% | 29.6686 | 0.961194 |
| msssim-l24 | Tecnick | 100 | 0.08034400 | 0.08010362 | 0.299185% | 29.4572 | 0.964812 |
| msssim-l458 | Kodak | 24 | 0.14467367 | 0.14414375 | 0.366284% | 27.0030 | 0.966308 |
| msssim-l458 | CLIC20-pro-val | 41 | 0.11633858 | 0.11601674 | 0.276644% | 30.7656 | 0.971408 |
| msssim-l458 | Tecnick | 100 | 0.11222756 | 0.11192681 | 0.267978% | 30.6585 | 0.974118 |
| msssim-l873 | Kodak | 24 | 0.21250407 | 0.21186938 | 0.298673% | 27.9329 | 0.977450 |
| msssim-l873 | CLIC20-pro-val | 41 | 0.17059144 | 0.17021704 | 0.219472% | 31.8419 | 0.979563 |
| msssim-l873 | Tecnick | 100 | 0.16247378 | 0.16210494 | 0.227011% | 31.8731 | 0.981496 |
| msssim-l1664 | Kodak | 24 | 0.29570177 | 0.29490864 | 0.268219% | 29.0685 | 0.984483 |
| msssim-l1664 | CLIC20-pro-val | 41 | 0.24011930 | 0.23963432 | 0.201974% | 32.8292 | 0.985006 |
| msssim-l1664 | Tecnick | 100 | 0.23185622 | 0.23135127 | 0.217788% | 33.0480 | 0.986750 |
| msssim-l3173 | Kodak | 24 | 0.40831841 | 0.40739298 | 0.226646% | 30.1433 | 0.989262 |
| msssim-l3173 | CLIC20-pro-val | 41 | 0.34111276 | 0.34042953 | 0.200293% | 33.8639 | 0.989144 |
| msssim-l3173 | Tecnick | 100 | 0.33216711 | 0.33151303 | 0.196914% | 34.1564 | 0.990694 |
| msssim-l605 | Kodak | 24 | 0.57256063 | 0.57135373 | 0.210790% | 31.3969 | 0.992787 |
| msssim-l605 | CLIC20-pro-val | 41 | 0.48727883 | 0.48632293 | 0.196170% | 35.0604 | 0.992233 |
| msssim-l605 | Tecnick | 100 | 0.48121289 | 0.48030031 | 0.189642% | 35.3541 | 0.993636 |

All 18 gaps pass the card-local 3% tolerance (`0.189642%`–`0.474346%`).
Status: **integrated under the standard-artifact operational criterion**. This
does not claim source equivalence, does not round-trip a verdict from HPCM MSE,
and does not imply a paper-number comparison with a different protocol.

## 2026-07-18 — `bmshj2018-hyperprior/q1`

### Identity and provenance

| Field | Value |
|---|---|
| Plan ID | `bmshj2018-hyperprior/q1` |
| Plan | `conf/plan/bmshj2018-hyperprior.yaml` |
| Model declaration | Inline in the plan; `compressai.models.google.ScaleHyperprior` (`N=128`, `M=192`) |
| Standard checkpoint | `weights/bmshj2018-hyperprior/mse-q1.caext.pth` |
| Standard checkpoint SHA-256 | `41b178d4ebf4801934ac024608c4cf433c73b890a07d585cbe08760ff3b67112` |
| Raw official checkpoint SHA-256 | `7eb97409f2dcdd46afdd3cab13d288b76aa787dc74cfc4794988aa7504bb71fe` (`bmshj2018-hyperprior-1-7eb97409.pth.tar`, downloaded 2026-07-18) |
| Official implementation reference | CompressAI model zoo revision `1c9e3eee83a8f4c8162d38b52f78f5b0c40de175`, BSD-3-Clause, using the official S3 checkpoint |
| Reference type | Official-source rerun |
| Evaluation | `python -m compressai.evaluation.image conf/plan/bmshj2018-hyperprior.yaml --dataset <dataset> --mode actual --device cuda` |
| Protocol | RGB; symmetric zero padding to a multiple of 64; crop before metrics; actual payload divided by original pixels; 8-bit round before PSNR/MS-SSIM; per-image macro average |

The source-equivalence gate used all 24 Kodak images with the same raw
checkpoint, official `load_pretrained` key conversion, CUDA device, input,
padding, crop, and CDF refresh. State-dict tensors, forward reconstruction,
`y/z` likelihoods, and actual decoded reconstruction all had maximum absolute
delta `0.0`. Both `y` and `z` streams and their shape fields were byte-identical
for every image.

| Dataset | Images | Extend payload bpp | Extend PSNR (dB) | Extend MS-SSIM | Official-source payload bpp | Official-source PSNR | Official-source MS-SSIM | Delta bpp | Delta PSNR | Delta MS-SSIM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Kodak | 24 | 0.13130358 | 27.57794225 | 0.91728697 | 0.13130358 | 27.57794225 | 0.91728697 | +0.00000000 | +0.00000000 | +0.00000000 |

### Fixed actual-coding benchmark

| Dataset | Images | Actual payload bpp | PSNR (dB) | MS-SSIM |
|---|---:|---:|---:|---:|
| Kodak | 24 | 0.13130358 | 27.57794225 | 0.91728697 |
| CLIC20-pro-val | 41 | 0.10714378 | 29.44113665 | 0.93604993 |
| Tecnick | 100 | 0.12132178 | 29.40559062 | 0.94495739 |

### Verdict and boundary

Status: **integrated and source-equivalent** for MSE quality 1. Runtime uses
only the strict-loaded standard artifact; the raw checkpoint and converter are
prepare-time dependencies. Re-loading an existing standard artifact validates
metadata and strict-loads without rerunning preparation.

This single MSE card covers q1-q8. Its base model is `N=128/M=192`; q6-q8 use
explicit per-label `multi_run.model` overrides to `N=192/M=320`. The q6 raw
checkpoint strict-loaded into the resolved override model, confirming the
configuration boundary, but this structural check is not a reproduction
verdict. Only q1 is integrated; q2-q8 retain pointwise-required status.
Integer-CDF implied rate and final file/container bpp remain unavailable and
are not inferred from payload bpp.

## 2026-07-18 — `mbt2018/q1`

### Identity and provenance

| Field | Value |
|---|---|
| Plan ID | `mbt2018/q1` |
| Plan | `conf/plan/mbt2018.yaml` |
| Model declaration | Inline in the plan; `compressai.models.google.JointAutoregressiveHierarchicalPriors` (`N=192`, `M=192`) |
| Standard checkpoint | `weights/mbt2018/mse-q1.caext.pth` |
| Standard checkpoint SHA-256 | `dc2098ed197f9e051996451f34486157fd773b67aea44fe0b2f0ad4f44e28ad3` |
| Raw official checkpoint SHA-256 | `3f36cd7707f1367140dd9945797451c9b189e8c1a6a4aa04a8989e21425d08b0` (`mbt2018-1-3f36cd77.pth.tar`, downloaded 2026-07-18) |
| Official implementation reference | CompressAI model zoo revision `1c9e3eee83a8f4c8162d38b52f78f5b0c40de175`, BSD-3-Clause, using the official S3 checkpoint |
| Reference type | Current CUDA `official-model-zoo` source gate rejected; historical CPU source-exact retained |
| Evaluation | Current standard benchmark: `python -m compressai.evaluation.batch conf/plan/mbt2018.yaml --labels q1 ... --mode both` on CUDA |
| Protocol | Current: CUDA network tensors with CompressAI internal CPU entropy coding; RGB; symmetric padding to 64; crop before metrics; original-pixel payload denominator; 8-bit metric rounding; macro average |

The historical source-equivalence gate used all 24 Kodak images on CPU with the same
raw checkpoint, official `load_pretrained` key conversion, inputs, padding,
crop, and refreshed CDFs. State-dict tensors, forward reconstructions, `y/z`
likelihoods, and actual decoded reconstructions all had maximum absolute delta
`0.0`; both entropy streams and shape fields were byte-identical for every
image. All compared tensors and metrics were explicitly checked for finite
values.

| Dataset | Images | Extend payload bpp | Extend PSNR (dB) | Extend MS-SSIM | Official-source payload bpp | Official-source PSNR | Official-source MS-SSIM | Delta bpp | Delta PSNR | Delta MS-SSIM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Kodak | 24 | 0.11053467 | 28.08453983 | 0.92061484 | 0.11053467 | 28.08453983 | 0.92061484 | +0.00000000 | +0.00000000 | +0.00000000 |

### Historical CPU actual-coding benchmark

| Dataset | Images | Actual payload bpp | PSNR (dB) | MS-SSIM | Encode (s/image) | Decode (s/image) |
|---|---:|---:|---:|---:|---:|---:|
| Kodak | 24 | 0.11053467 | 28.08453983 | 0.92061484 | 2.54795460 | 8.16354569 |
| CLIC20-pro-val | 41 | 0.08275775 | 30.04273205 | 0.93845143 | 18.90728721 | 49.19895683 |
| Tecnick | 100 | 0.09480422 | 29.99327349 | 0.94763333 | 13.81748016 | 32.50008558 |

### Verdict and boundary

Status under the current protocol: **rejected; CUDA source gate non-finite**.
The CPU source-exact result above is retained as historical evidence only.
Runtime uses only the strict-loaded standard artifact; raw provenance and
conversion remain under `prepare`. If that artifact exists, loading validates
its metadata and strict-loads it without rerunning preparation.

This single MSE card covers q1-q8. Its base model is `N=192/M=192`; q5-q8 use
per-label `multi_run.model` overrides to `M=320`, so the architecture change
does not require a second card. The current integrated set is empty; every
point remains pointwise and inherits no verdict.

The formal current CUDA `official-model-zoo` source gate again failed because
the official raw-source model produced a non-finite actual reconstruction at
`kodim09.png`. The finite check ran before delta aggregation, so this run has
no accepted reconstruction, stream, or shape verdict. A dependency-closure
diff separately confirmed the MBT implementation is code-identical to locked
revision `1c9e3eee83a8f4c8162d38b52f78f5b0c40de175`.

A current CUDA standard-only q1 diagnostic batch is finite over all three
datasets and passes the rate gate: Kodak
`0.11053128 / 0.11021926 / 0.282288%`, CLIC20-pro-val
`0.08276644 / 0.08219866 / 0.686012%`, and Tecnick
`0.09477556 / 0.09404410 / 0.771780%` for actual bpp / estimated bpp / gap.
These results cannot waive the failed source gate. Integer-CDF implied rate
and final file/container bpp remain unavailable.

## 2026-07-19 — `mbt2018/q2` rejected rate gate

| Field | Value |
|---|---|
| Plan | `conf/plan/mbt2018.yaml`, label `q2`, `N=192`, `M=192` |
| Standard checkpoint SHA-256 | `7d0508001158d685a872f1f1c5cba6162244e9e0f9cbf83e8544d97fce333174` |
| Raw checkpoint SHA-256 | `43b70cddea10ee308fdcfae7d7c29376d866ceb97fd4ed90cff3743c2d3002b2` |
| Reference | Source gate not promoted after the independent hard rate-gate rejection |

The standard-only CUDA batch completed actual coding and likelihood estimation
for every image in all three datasets. All records are finite and record counts
match the dataset sizes. Kodak was independently run twice and produced the
same aggregate values both times.

| Dataset | Images | Actual bpp | Estimated bpp | Relative gap | PSNR | MS-SSIM | Verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| Kodak | 24 | 0.18705241 | 0.19505002 | **4.275600%** | 29.64157345 | 0.94310698 | rejected |
| CLIC20-pro-val | 41 | 0.13514923 | 0.13895793 | 2.818148% | 31.47703586 | 0.95476147 | passed |
| Tecnick | 100 | 0.14577578 | 0.14886160 | 2.116829% | 31.53987876 | 0.96098202 | passed |

Status: **rejected under the current 3% rate-consistency protocol**. No source
result can waive the Kodak failure, and q1 or q3-q8 do not inherit this
verdict.

## 2026-07-19 — `mbt2018/q3-q8` rejected source gates

Each point below was independently metadata-validated and fresh strict-loaded
from its standard artifact, then compared on CUDA against the official
CompressAI model-zoo source model. An independent dependency-closure diff
confirmed that the local MBT implementation matches locked revision
`1c9e3eee83a8f4c8162d38b52f78f5b0c40de175`.

| Label | Model override | Raw SHA-256 | Standard SHA-256 | First failing evidence | Verdict |
|---|---|---|---|---|---|
| q3 | `N=192, M=192` | `22901978ef5dca33908d7d65006c3dcaa8b268ebe11ce6414118d82f3755983a` | `9258237f4551bb5693e0082753cc0eff99afd2422abb4ca09f3d7f3c2987dd57` | official source actual `x_hat` non-finite at `kodim09.png` | rejected |
| q4 | `N=192, M=192` | `456e2af96301ba33e6014d80396c3c7d621f217b958cf3e9d8c879800d94f84b` | `d333f3a5a8d96c59b6d4825ef2e4aad87a10ecef84efd93c38b3770fc7e5096b` | official source actual `x_hat` non-finite at `kodim04.png` | rejected |
| q5 | `N=192, M=320` | `b4a046dd6cc1c0e77ffab33aebfbc2ca1a644e905a5b9efc574a588fac92d66c` | `8d21e99205b1a89f8e3f70adbea8613796c400e9aeac05db6a7fb187136f6c0f` | standard actual `x_hat` non-finite at `kodim04.png` | rejected |
| q6 | `N=192, M=320` | `7052e5ea23d4bd40eb9af70cb79cfdabdb1620b99b14709071c42bd47ddcf6a0` | `02df98f10659211d5e1d52a870ba89b4fb62bb76012bfa8184e95a203f1c6fc4` | official source actual `x_hat` non-finite at `kodim04.png` | rejected |
| q7 | `N=192, M=320` | `8ba2bf822a6366a1f8b0ac5948849bdf261e22461741fed8cc8d7f6f146ee6fa` | `4e3dbfd1755474fbeb38086323db7efd121a566ec8b23c3e7fb0225e463094b5` | official source actual `x_hat` non-finite at `kodim04.png` | rejected |
| q8 | `N=192, M=320` | `dd0097aa7c259b81877e05ca8fffe3bcbd9022c62bc65ae13f5d6aa06068f5c9` | `37a7f6643715062441736e809a8c999f915cae6fa419e8aaf7fecc144e0bb333` | official source actual `x_hat` non-finite at `kodim04.png` | rejected |

Finite-value validation runs before equivalence acceptance, so none of these
points has a complete 24-image source gate. They therefore do not enter the
post-source three-dataset batch, and no point inherits another label's
verdict. Detailed evidence is kept in the corresponding Wiki records.

The MSE card is now closed under the current protocol: all eight labels have
independent verdicts, `integrated_points` is empty, and `remaining_points` is
empty. The separately defined MS-SSIM card is unaffected.

## 2026-07-19 — `mbt2018` MS-SSIM q1-q8 source rejection

The objective-specific MS-SSIM card independently metadata-validated and fresh
strict-loaded its standard artifacts, then compared them on CUDA with the
official model-zoo models from the same locked implementation revision.

| Label | Raw SHA-256 | Standard SHA-256 | First failing evidence | Verdict |
|---|---|---|---|---|
| q1 | `2878436b060522d307f07676074a9deeb62bc1f5e96e6383fbd2f51788cdc13f` | `52ba0621f4111b6eaea6ca0392b84ac3a3f628ed4838257719a612ff421a7998` | standard actual `x_hat` non-finite at `kodim04.png` | rejected |
| q2 | `c41cb208ae44c4ba794384ecfc4efb70fc547b113d35758386a0f6ba6b6e4a99` | `490e8e34144163bd37590f2b9949cc23173b86310fd422ef409359ab694e8453` | official source actual `x_hat` non-finite at `kodim09.png` | rejected |
| q3 | `d0dd64e876bcabf756f65f1f5b2990af107a33d94d9f072d7fc3b5a4e894fb71` | `9dc381b5c119b2747990ac3555468cfb6ea497ba3f5cc32c311513e124dfe4f5` | official source actual `x_hat` non-finite at `kodim19.png` | rejected |
| q4 | `a120e037fccda3cdbd2c751094a65b94d62405593958db686fbeceb02c9299e1` | `578afb984c8ff4b6383213216dcb8202183f4efe3c2fddd0657a515cf6da2e80` | standard actual `x_hat` non-finite at `kodim04.png` | rejected |
| q5 | `9b30e3b7ef5eb1bb8f325c66e887d033b258f8f247fdc82b4bfa06796560b756` | `2d40edc8196e713605e6018f5637c74a0ed4d79db84cab17cc0ebc931aa9df58` | standard actual `x_hat` non-finite at `kodim04.png` | rejected |
| q6 | `f8b3626f5dfb08c3fe66aadc189fbfd2144510ee2d35da091df75b4577d720a5` | `5e967e45d548fe733ffc2e6365d5a3be69eeec2b1becff1ec22a4474124dcf0d` | official source actual `x_hat` non-finite at `kodim04.png` | rejected |
| q7 | `16e6ff508a5a17bfd6d9bed5eddd77ebd850ed274d359c6201be2b9e159edc58` | `1f1d42a02b292ea15b7141a139c1953c2cfbe51e6682e20a6b5dc7f8deb560f2` | official source actual `x_hat` non-finite at `kodim04.png` | rejected |
| q8 | `0cb49d438732eb8dff738433105a7a15a8b831cd3dbf526eb0fdc127f98da734` | `026cfe9e004c4c32d173d9f1ca1d2d07aac7783c02a29775a488e3913a03bb1f` | official source actual `x_hat` non-finite at `kodim04.png` | rejected |

None of these points has a complete 24-image source gate or enters post-source
three-dataset evaluation. The MSE curve contributes no verdict. The MS-SSIM
card is closed with an empty `integrated_points` set and no remaining labels.

## 2026-07-18 — `cheng2020-attn/q1`

### Identity and provenance

| Field | Value |
|---|---|
| Plan ID | `cheng2020-attn/q1` |
| Plan | `conf/plan/cheng2020-attn.yaml` |
| Model declaration | Inline in the plan; `compressai.models.waseda.Cheng2020Attention` (`N=128`) |
| Standard checkpoint | `weights/cheng2020-attn/mse-q1.caext.pth` |
| Standard checkpoint SHA-256 | `1cc0d4dad18f3ea988eeb078ce26b69290a892a1b231767e183cab47474b0bcb` |
| Raw official checkpoint SHA-256 | `465f2b649c3fa5c67cf19f337306fc53efc4a91b6ac465e5506278b5fc997955` (`cheng2020_attn-mse-1-465f2b64.pth.tar`, downloaded 2026-07-18) |
| Official implementation reference | CompressAI model zoo revision `1c9e3eee83a8f4c8162d38b52f78f5b0c40de175`, BSD-3-Clause, using the official S3 checkpoint |
| Reference type | Official-source rerun |
| Evaluation | `uv run python -m compressai.evaluation.batch conf/plan/cheng2020-attn.yaml --labels q1 q2 q3 q4 q5 q6 --datasets Kodak CLIC20-pro-val Tecnick --mode both` |
| Current protocol | CUDA network execution; RGB; symmetric zero padding to a multiple of 64; crop before metrics; actual payload divided by original pixels; 8-bit round before PSNR/MS-SSIM; per-image macro average |

The formal CUDA source-equivalence batch now covers all 24 Kodak images for
each of q1-q6. Every point has exact state tensors, zero stream/shape
mismatches, and `0.0` maximum deltas for forward reconstruction, likelihoods,
and actual decoded reconstruction. The older CPU run is historical only and
is not used by the current verdict.

| Dataset | Images | Extend payload bpp | Extend PSNR (dB) | Extend MS-SSIM | Official-source payload bpp | Official-source PSNR | Official-source MS-SSIM | Delta bpp | Delta PSNR | Delta MS-SSIM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Kodak | 24 | 0.11557685 | 28.42670202 | 0.92381739 | 0.11557685 | 28.42670202 | 0.92381739 | +0.00000000 | +0.00000000 | +0.00000000 |

### CUDA actual/estimated-rate benchmark

| Dataset | Images | Actual payload bpp | Estimated bpp | Relative gap | Gate |
|---|---:|---:|---:|---:|---|
| Kodak | 24 | 0.11563110 | 0.11416834 | 1.265023% | passed |
| CLIC20-pro-val | 41 | 0.08740144 | 0.08608716 | 1.503737% | passed |
| Tecnick | 100 | 0.09742467 | 0.09609217 | 1.367718% | passed |

### Verdict and boundary

Status: **source-equivalent; post-source three-dataset rerun in progress** for
the q1-q6 MSE curve. The table above is the earlier complete CUDA q1 diagnostic;
the formal batched post-source result will replace it when all six labels have
finished. No label is integrated before its own 24/41/100 actual+estimate
records are complete, finite, and within the 3% macro-average rate gate.

One MSE card covers q1-q6. Its base constructor is `N=128` for q1-q3; q4-q6
use per-label `multi_run.model` overrides to `N=192`. MS-SSIM remains a
separate card. No quality point currently has an integrated verdict; no label
inherits another label's pending or eventual verdict. The plan requires CUDA
for network tensors while the
entropy-coder internals may execute on CPU. Integer-CDF implied rate and final
file/container bpp remain unavailable and are not inferred from payload bpp.

## 2026-07-18 — `bmshj2018-hyperprior/q2`

### Identity and provenance

| Field | Value |
|---|---|
| Plan ID | `bmshj2018-hyperprior/q2` |
| Plan | `conf/plan/bmshj2018-hyperprior.yaml` (`multi_run.q2`) |
| Model declaration | Inline in the plan; `compressai.models.google.ScaleHyperprior` (`N=128`, `M=192`) |
| Standard checkpoint | `weights/bmshj2018-hyperprior/mse-q2.caext.pth` |
| Standard checkpoint SHA-256 | `c5848b143e59e972bc17502bebfafd93c5c0cf5e9fc5d94cce8fd5627bda5ef9` |
| Raw official checkpoint SHA-256 | `9367723108465d5dc3b5471fd3436a39eef8eca15e9329589afa9b6d272bb98f` (`bmshj2018-hyperprior-2-93677231.pth.tar`) |
| Official implementation reference | CompressAI model zoo revision `1c9e3eee83a8f4c8162d38b52f78f5b0c40de175`, BSD-3-Clause, official S3 checkpoint |
| Reference type | Official-source rerun |
| Evaluation | `python -m compressai.evaluation.image conf/plan/bmshj2018-hyperprior.yaml --run-label q2 --dataset <dataset> --mode <actual|estimate> --device cuda` |
| Protocol | CUDA; RGB; symmetric zero padding to a multiple of 64; crop before metrics; payload divided by original pixels; 8-bit round before PSNR/MS-SSIM; per-image macro average |

The complete 24-image Kodak source gate used the same raw q2 checkpoint and
protocol for the official-source and standard-artifact models. State tensors
matched exactly. Both entropy streams and shape fields were byte-identical for
all images. The maximum source/standard deltas were `2.38418579e-7` for forward
and actual reconstructions, `9.29832458e-6` for `y` likelihood, and `0.0` for
`z` likelihood. A same-model CUDA repeat control produced deltas up to
`2.38418579e-7` and `6.42538071e-5`, respectively, so the observed numerical
differences are bounded by CUDA self-repeat noise rather than a conversion or
model mismatch. All compared tensors and per-image results were finite.

### Fixed actual-coding benchmark

| Dataset | Images | Actual payload bpp | PSNR (dB) | MS-SSIM | Encode (s/image) | Decode (s/image) | Peak memory (bytes) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Kodak | 24 | 0.20888943 | 29.19162602 | 0.94198549 | 0.04402361 | 0.02990343 | 185832960 |
| CLIC20-pro-val | 41 | 0.16154588 | 30.97384797 | 0.95339546 | 0.14897607 | 0.14929679 | 988917323 |
| Tecnick | 100 | 0.17491533 | 31.01433448 | 0.95935646 | 0.08357954 | 0.09592003 | 637552128 |

### Estimated-versus-actual rate consistency

The relative gap is `abs(estimated - actual) / actual * 100%`, computed from
the complete dataset macro averages. The acceptance tolerance is `3%`.

| Dataset | Estimated likelihood bpp | Actual payload bpp | Relative gap |
|---|---:|---:|---:|
| Kodak | 0.20870005 | 0.20888943 | 0.09066316% |
| CLIC20-pro-val | 0.16136895 | 0.16154588 | 0.10952348% |
| Tecnick | 0.17471817 | 0.17491533 | 0.11271691% |

### Verdict and boundary

Status: **integrated and source-equivalent** for Scale Hyperprior MSE quality
2. The standard artifact fresh strict-loads and existing artifacts bypass
prepare after metadata validation. Source and standard streams are
byte-identical; tensor comparisons are finite and within measured CUDA
self-repeat noise. All three actual-coding datasets and their independent
estimate runs pass the fixed protocol, and every dataset-average rate gap is
well below `3%`. The tolerance does not replace actual coding or the source
gate. Only q1 and q2 are integrated; q3-q8 inherit no verdict.

## 2026-07-18 — `bmshj2018-hyperprior/q3` through `q8`

### Batch identity and provenance

All six remaining points were expanded from the single self-contained
`conf/plan/bmshj2018-hyperprior.yaml` MSE card. The card-native
`compressai/evaluation/batch.py` batch evaluator loaded only standard artifacts, kept the
network on CUDA, used CompressAI's internal CPU entropy coder, and retained
the original evaluator's deterministic cuDNN setting. q3-q5 resolve to
`N=128, M=192`; q6-q8 use their per-label `model` override to
`N=192, M=320`.

| Point | Raw SHA-256 | Standard SHA-256 |
|---|---|---|
| q3 | `6d87be32fcd1b2649edf01b6112acfcbb40a9b17088ed5030d0a310de58c430c` | `5943d52bb492fce072906d6a3059f5095955f854ea60e3fd27e49c8365cf5b86` |
| q4 | `de1b779c71f3e8ebe761ab61a5cf2365d5f85d65da9bfb2bbc1e129eb233a1a2` | `043bf1c92881d2809a4343666ab20dba624171d86149a54867ec6605babb2719` |
| q5 | `f8b614e1147c05d4f09cf73eb21d151af5c90747f53648ef78384461d83c395b` | `6218f5399c634b5047e346fb60836c94dfc84ed85a2358ea79c9d2dec0043d04` |
| q6 | `1ab9c41ea828a64fe41d4571e8b1c2ae2ee53aa0ba369244935208038c43a585` | `20b86365e707fff2c1f693c5af7318567fdca786baad9339ee06f06560bd2aec` |
| q7 | `3804dcbd32610b7eecf0579e1010e75b2b2981f14fedbd01be7d8e8ab576124a` | `38c3ded1ec41c79be392f392e879f146b650766da67831981225e450ac16a845` |
| q8 | `a583f0cf0318a34f59abf09c6b5a0ab00835abae07e9b16d69135bc5b72dcf3c` | `7ee4e962a597f01650ff3985f4ac7dcf38b4b0b12f5090c7574823bb1a8f0e1e` |

The one-time source gate independently compared each raw point with its
standard artifact over all 24 Kodak images. For every q3-q8 point, actual
stream, coded shape, actual reconstruction, likelihood, and forward
reconstruction mismatches were all zero; payload bpp, estimated bpp, PSNR,
and MS-SSIM maximum absolute deltas were all `0.0`. This source-only oracle is
not part of the standard-only model-card evaluator.

### Fixed actual-coding benchmark

| Point | Dataset | Images | Actual bpp | PSNR (dB) | MS-SSIM | Encode s/image | Decode s/image |
|---|---|---:|---:|---:|---:|---:|---:|
| q3 | Kodak | 24 | 0.31985474 | 30.96383032 | 0.96096974 | 0.04836733 | 0.03519082 |
| q3 | CLIC20-pro-val | 41 | 0.23953227 | 32.56683155 | 0.96622786 | 0.13791378 | 0.15830646 |
| q3 | Tecnick | 100 | 0.24829511 | 32.60647939 | 0.96994165 | 0.08796265 | 0.10520005 |
| q4 | Kodak | 24 | 0.47835965 | 32.82694106 | 0.97479196 | 0.02842286 | 0.03362562 |
| q4 | CLIC20-pro-val | 41 | 0.35116761 | 34.20151349 | 0.97654497 | 0.12930792 | 0.15619615 |
| q4 | Tecnick | 100 | 0.35034889 | 34.27747616 | 0.97853777 | 0.08605342 | 0.10482216 |
| q5 | Kodak | 24 | 0.66867744 | 34.50883693 | 0.98347911 | 0.02867160 | 0.03265416 |
| q5 | CLIC20-pro-val | 41 | 0.49252026 | 35.62203510 | 0.98340306 | 0.13405202 | 0.16283579 |
| q5 | Tecnick | 100 | 0.48260267 | 35.67299262 | 0.98430095 | 0.08340735 | 0.10460966 |
| q6 | Kodak | 24 | 0.93879191 | 36.71620677 | 0.98917164 | 0.04254098 | 0.05005716 |
| q6 | CLIC20-pro-val | 41 | 0.70626037 | 37.46292746 | 0.98824364 | 0.22421008 | 0.26336067 |
| q6 | Tecnick | 100 | 0.66921311 | 37.37529912 | 0.98842656 | 0.12979604 | 0.16556007 |
| q7 | Kodak | 24 | 1.25913493 | 38.54136560 | 0.99278014 | 0.04116419 | 0.04963049 |
| q7 | CLIC20-pro-val | 41 | 0.98286077 | 38.94342911 | 0.99132249 | 0.21356493 | 0.25630413 |
| q7 | Tecnick | 100 | 0.93039044 | 38.80414541 | 0.99111944 | 0.12783428 | 0.16612536 |
| q8 | Kodak | 24 | 1.66020033 | 40.49317966 | 0.99541087 | 0.04030180 | 0.05020181 |
| q8 | CLIC20-pro-val | 41 | 1.33687442 | 40.73843403 | 0.99441500 | 0.21478583 | 0.26464083 |
| q8 | Tecnick | 100 | 1.27529956 | 40.66362189 | 0.99426106 | 0.12889729 | 0.16999323 |

### Estimated-versus-actual rate consistency

| Point | Kodak estimate / gap | CLIC estimate / gap | Tecnick estimate / gap |
|---|---|---|---|
| q3 | 0.31948420 / 0.115847% | 0.23927566 / 0.107129% | 0.24807124 / 0.090161% |
| q4 | 0.47765188 / 0.147956% | 0.35056082 / 0.172792% | 0.34976838 / 0.165694% |
| q5 | 0.66715456 / 0.227744% | 0.49146323 / 0.214616% | 0.48162232 / 0.203137% |
| q6 | 0.93722846 / 0.166538% | 0.70490047 / 0.192549% | 0.66788071 / 0.199100% |
| q7 | 1.25658015 / 0.202899% | 0.98077940 / 0.211766% | 0.92873145 / 0.178312% |
| q8 | 1.65632773 / 0.233261% | 1.33377309 / 0.231983% | 1.27271982 / 0.202285% |

### Verdict and boundary

Status: **integrated and source-equivalent** independently for q3, q4, q5,
q6, q7, and q8. Every point has its own raw and standard hashes, complete
Kodak source gate, three-dataset actual coding, and dataset-average
estimated/actual gap below `3%`. Together with the earlier q1 and q2 records,
the official Scale Hyperprior MSE q1-q8 curve is fully integrated. No point's
verdict is inherited from another point.

## 2026-07-19 — Scale Hyperprior MS-SSIM q6-q8 source rejection

The three `N=192/M=320` labels were independently metadata-validated and fresh
strict-loaded before comparison with the official model-zoo source. q6 failed
when the official source actual reconstruction became non-finite at
`kodim09.png`; q7 failed on the standard actual reconstruction at the same
image; q8 failed on official source actual reconstruction at `kodim19.png`.

| Label | Raw SHA-256 | Standard SHA-256 | Verdict |
|---|---|---|---|
| q6 | `3a6d8229567f2bcf2e0e3f60c772d3855eb0da4916d1ff2566d19659e2a86855` | `1cceedb0e4b244fd851a3518d848eb024f1e062b0104816b66c9d3cb9eb997c4` | rejected |
| q7 | `8747d3bc40d3e5541bfa13e60af21d912d8f508fb0bc33bb5ab87319c0088ad7` | `d0fa7e8735ea1925d2617c7f821f5b7855965f0ce51914f94ef16aa4f0c95144` | rejected |
| q8 | `cc15b5f38ce3ecb98c9a90c6940aa5a9d445d5a0b0dd23c695e83440d3cb6a95` | `9b8a1570cbd85348f868a355fc92dbfc1613c610e22986ed262c263a88adfd6c` | rejected |

Finite validation precedes numerical equivalence, so the optional same-model
CUDA repeat bound cannot waive these failures.

The repeat-bound rerun separately rejected q1 and q3. q1 completed 24 finite
images with exact state/streams/shapes, but its likelihood source delta
`1.8203259e-4` exceeded the same-standard likelihood repeat bound `0.0`. q3's
formal rerun produced a non-finite standard actual reconstruction at
`kodim17.png`. q2, q4, and q5 passed source adjudication with exact structural
and repeated-stream checks. q2 and q4 also completed their three-dataset rate
gates; q5 remains pending.

| Label | Dataset | Images | Actual bpp | Estimated bpp | Gap | PSNR | MS-SSIM |
|---|---|---:|---:|---:|---:|---:|---:|
| q2 | Kodak | 24 | 0.16694132 | 0.16662617 | 0.188779% | 25.98267336 | 0.95499641 |
| q2 | CLIC20-pro-val | 41 | 0.13940703 | 0.13929592 | 0.079702% | 28.98314067 | 0.96259387 |
| q2 | Tecnick | 100 | 0.14281978 | 0.14275242 | 0.047160% | 28.79789495 | 0.96648286 |
| q4 | Kodak | 24 | 0.34956190 | 0.34859100 | 0.277750% | 28.10921805 | 0.98054524 |
| q4 | CLIC20-pro-val | 41 | 0.28411444 | 0.28353542 | 0.203800% | 31.60496974 | 0.98112964 |
| q4 | Tecnick | 100 | 0.27975133 | 0.27920406 | 0.195630% | 31.74441646 | 0.98297186 |

q2 and q4 are **integrated and source-equivalent within their measured CUDA
self-repeat bounds**. Their state, source streams, source shapes, repeated
standard streams, and repeated standard shapes are exact; every rate gap is
below 3%. The verdicts remain pointwise.

q5 independently passed the same structural/repeat requirements. Its source
and same-standard forward/likelihood/actual maxima were both
`2.3841858e-7 / 0 / 2.3841858e-7`.

| Dataset | Images | Actual bpp | Estimated bpp | Gap | PSNR | MS-SSIM |
|---|---:|---:|---:|---:|---:|---:|
| Kodak | 24 | 0.47353448 | 0.47254641 | 0.208658% | 28.98762655 | 0.98652156 |
| CLIC20-pro-val | 41 | 0.39113770 | 0.39037012 | 0.196243% | 32.64859962 | 0.98613933 |
| Tecnick | 100 | 0.38837644 | 0.38767063 | 0.181734% | 32.91220041 | 0.98789085 |

q5 is also **integrated within the CUDA self-repeat boundary**. The MS-SSIM
card is closed with q2/q4/q5 integrated and q1/q3/q6/q7/q8 rejected; no point
inherits another point's verdict.

## 2026-07-19 — `mlicpp-2023-old/mse-l0018`

The September 2023 release is isolated from the corrected 2024 checkpoint and
uses `MLICPlusPlus2023Legacy` with the author's old synthesis and latent
residual prediction paths. The raw checkpoint SHA-256 is
`2823b3d9abd29eab97dc9aa0c3d1e5053b26a7f59dc8773cc794653a3b53d906`;
the metadata-validated, fresh strict-loaded standard artifact SHA-256 is
`272ad75b7185cf3514d8554e52aba95877f320aca01b27bf589e8d979759ab3a`.

The corrected v2 author-source gate completed all 24 finite Kodak images with
forward reconstruction, likelihood, and actual decoded reconstruction maximum
absolute deltas all `0.0`. Extend's grouped stream representation adds `113.0`
bytes/image on average (range `104–120`) relative to the author stream layout;
therefore numerical semantics are exact but stream byte identity is not
claimed.

| Dataset | Images | Actual bpp | Estimated bpp | Relative gap | PSNR | MS-SSIM | Encode s/image | Decode s/image |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Kodak | 24 | 0.10926988 | 0.10647635 | 2.556545% | 29.18110689 | 0.92783743 | 0.34139717 | 0.20560612 |
| CLIC20-pro-val | 41 | 0.08037945 | 0.07951558 | 1.074738% | 31.10331002 | 0.94481167 | 0.71757134 | 0.44171920 |
| Tecnick | 100 | 0.08985733 | 0.08898210 | 0.974029% | 31.31317694 | 0.95462564 | 0.51001271 | 0.33343673 |

Status: **integrated and source-equivalent with a stream-grouping boundary**.
All actual/estimate records are present and finite, and every dataset-average
rate gap is within `3%`. No later MSE point, corrected-release point, or
MS-SSIM point inherits this verdict.

## 2026-07-19 — `mlicpp-2023-old/mse-l0035`

The raw / standard SHA-256 pair is
`5577dcccc7d154c07b9cc14f222606717cac12ac263f569cba11b012994e9fde` /
`e90308a57a7ef480b199e27889ea8d58afa7bab287b8255b9644dd0e48932484`.
The existing standard was metadata-validated and fresh strict-loaded. All 24
finite Kodak author-source comparisons had `0.0` maximum delta for forward,
likelihood, and actual decoded reconstruction. The grouped-stream boundary
adds `112.5` bytes/image on average (range `100–124`).

| Dataset | Images | Actual bpp | Estimated bpp | Relative gap | PSNR | MS-SSIM | Encode s/image | Decode s/image |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Kodak | 24 | 0.17639160 | 0.17351665 | 1.629869% | 30.74467901 | 0.95123154 | 0.31520690 | 0.20691057 |
| CLIC20-pro-val | 41 | 0.12852263 | 0.12765117 | 0.678063% | 32.55581145 | 0.96093787 | 0.67005812 | 0.44334102 |
| Tecnick | 100 | 0.13371356 | 0.13282865 | 0.661793% | 32.77303082 | 0.96679506 | 0.50871987 | 0.33545164 |

Status: **integrated and source-equivalent with a stream-grouping boundary**.
All records are present and finite and all three macro-average gaps pass 3%.
No adjacent point inherits this verdict.

## 2026-07-19 — `mlicpp-2023-old/mse-l0067`

Raw / standard SHA-256 are
`605731cbb6b153f7c64564763291b21f16866dbf65d6bd2b4a0cedbe85591ce7` /
`ba9985845a316d3c088b6853240dbd47eae1e3d183b2dbe2aa200e8f0a8844ae`.
The 24-image finite author-source gate was exact for forward, likelihood, and
actual reconstruction. Extend's grouped streams add `114.5` bytes/image on
average (range `108–124`).

| Dataset | Images | Actual bpp | Estimated bpp | Relative gap | PSNR | MS-SSIM | Encode s/image | Decode s/image |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Kodak | 24 | 0.27388509 | 0.27070926 | 1.159549% | 32.37617742 | 0.96739509 | 0.31485563 | 0.20728733 |
| CLIC20-pro-val | 41 | 0.19590904 | 0.19492635 | 0.501604% | 33.98367966 | 0.97203827 | 0.66711136 | 0.44281281 |
| Tecnick | 100 | 0.19350133 | 0.19257976 | 0.476260% | 34.16855066 | 0.97517229 | 0.50705089 | 0.33435148 |

Status: **integrated and source-equivalent with a stream-grouping boundary**.
All records are finite and complete and all macro-average gaps pass 3%.

## 2026-07-19 — `mlicpp-2023-old/mse-l013`

Raw / standard SHA-256 are
`32b9be7434545b5414e0ce3509bc0820e550c770178de6a70df8249dbaf3ac4a` /
`eec7d19fcab23f43e94d149d8d18ed0f3ca4b969f4ddc1fa09bcde3a2fecc05f`.
The 24-image source gate was exact for forward, likelihood, and actual
reconstruction. Grouped streams add `114.1667` bytes/image on average (range
`104–120`).

| Dataset | Images | Actual bpp | Estimated bpp | Relative gap | PSNR | MS-SSIM | Encode s/image | Decode s/image |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Kodak | 24 | 0.41469998 | 0.41072579 | 0.958329% | 34.23501400 | 0.97887920 | 0.31305306 | 0.20518252 |
| CLIC20-pro-val | 41 | 0.30418090 | 0.30291304 | 0.416810% | 35.55630075 | 0.98013274 | 0.66771105 | 0.44347340 |
| Tecnick | 100 | 0.28743400 | 0.28619545 | 0.430898% | 35.71442246 | 0.98171162 | 0.50881123 | 0.33497883 |

Status: **integrated and source-equivalent with a stream-grouping boundary**.
All records are complete and finite and all gaps pass 3%.

## 2026-07-19 — `mlicpp-2023-old/mse-l025`

This is separate from the corrected 2024 l0.025 release. Raw / standard
SHA-256 are
`9c282c7b5827d66a2750b6f9c2aa54639e636c5c2b625bc2a84f37dc03e3399e` /
`d3251b750a8b662f50b3fa4f3b6863e692a2f5372e4b32ac218459233ac66f82`.
The 24-image source gate was finite and exact; grouped streams add `114.0`
bytes/image on average (range `104–128`).

| Dataset | Images | Actual bpp | Estimated bpp | Relative gap | PSNR | MS-SSIM | Encode s/image | Decode s/image |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Kodak | 24 | 0.59407891 | 0.58953410 | 0.765019% | 35.91194755 | 0.98581567 | 0.30988734 | 0.20276066 |
| CLIC20-pro-val | 41 | 0.42777874 | 0.42554518 | 0.522129% | 36.93995311 | 0.98553315 | 0.66665000 | 0.44346230 |
| Tecnick | 100 | 0.39917178 | 0.39717933 | 0.499145% | 37.03983843 | 0.98627391 | 0.50822179 | 0.33447493 |

Status: **integrated and source-equivalent with a stream-grouping boundary**.
All records are complete/finite and every macro-average gap passes 3%.

## 2026-07-19 — `mlicpp-2023-old/mse-l0483`

Raw / standard SHA-256 are
`79d5b8f5101fbcccf6c4de8882fd80340f86423a3db8f64d1b55757f2903d42f` /
`a089c7fffa69be6e27cceeba4a6d648d5f901d6e82cde717d410decdf5dc2e05`.
The 24-image source gate was finite and exact. Grouped streams add `112.3333`
bytes/image on average (range `104–120`).

| Dataset | Images | Actual bpp | Estimated bpp | Relative gap | PSNR | MS-SSIM | Encode s/image | Decode s/image |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Kodak | 24 | 0.80421278 | 0.79938842 | 0.599886% | 37.45822706 | 0.99021175 | 0.31081182 | 0.20374716 |
| CLIC20-pro-val | 41 | 0.58837676 | 0.58653778 | 0.312550% | 38.25666466 | 0.98946215 | 0.67106448 | 0.44624125 |
| Tecnick | 100 | 0.54733889 | 0.54546296 | 0.342736% | 38.34986373 | 0.98969131 | 0.52229795 | 0.34424046 |

Status: **integrated and source-equivalent with a stream-grouping boundary**.
All records are complete/finite and all gaps pass 3%. The September 2023 MSE
card is now fully integrated across all six independently verified labels.

## 2026-07-19 — `mlicpp-2023-old/ms-ssim`

The September 2023 MS-SSIM release uses the separate
`mlicpp-2023-old-msssim.yaml` card and does not inherit any MSE or corrected
release verdict. Existing standard artifacts were metadata-validated and fresh
strict-loaded; the author checkout at
`4aa9d2a512eb9db382172058e6c278fb0d376e17` was clean. All six points completed
24 finite Kodak author-source comparisons with forward, likelihood, and actual
reconstruction maximum absolute deltas exactly `0.0`.

| Label | Raw SHA-256 | Standard SHA-256 | Standard-author bytes/image (mean; range) |
|---|---|---|---:|
| msssim-l24 | `e53694d616d3014dc7111aa89d4002320a99a7529cb55f9c3cfd563a87a5d9bc` | `2438e54dab08f72665775c7793f6a43651951bdabfbc79b6898546f34cbc8f89` | 117.1667; 108–128 |
| msssim-l458 | `8d9321d499601d0fd2276f8289781508b110f2fe3e2dc16b7e1653276d74ace0` | `8f94237647395f9b509a22bff43a7b55b37bf03d9bcb53eb0bce075cc2466863` | 114.0000; 100–124 |
| msssim-l873 | `90c1a6b9b24e64550ea144cc55a602f570377a82d3fa2ce784ddd3f8d61ee11a` | `704966133c3c33b551ce545810bcd88b389ba63e57ed19ce647c7271af585cd5` | 114.1667; 104–124 |
| msssim-l1664 | `a00150d3801eb693a350d3c56e957bcd75dc3d7e6b8124231541c9045fad6994` | `04b4393be69c1b3539418b18b908172c997de71700a5dad57b928f324b96c73d` | 116.6667; 108–132 |
| msssim-l3173 | `b45c90913fe61072524cbd631246e9ed7e4751b0ffdd366ac9f7a0f43a591329` | `c1581e16fed78f170daa24ba179f8c3b2249149b43e39ad318745be6e5428c16` | 113.5000; 104–128 |
| msssim-l605 | `ccf24b110a01ca066e854780e2ec3b5af781a98f37d210d0fbb8763677bf2631` | `e773ae30d85a75e4538d563671a8b663dc0644434c546bc5277b445c41456852` | 114.1667; 104–124 |

The positive byte deltas are the accepted native grouped-stream container
boundary; semantic source equivalence is exact and byte identity across the
different stream layouts is not claimed.

| Label | Dataset | Images | Actual bpp | Estimated bpp | Gap | PSNR | MS-SSIM |
|---|---|---:|---:|---:|---:|---:|---:|
| l24 | Kodak | 24 | 0.09638808 | 0.09351869 | 2.976911% | 26.13033696 | 0.95143591 |
| l24 | CLIC20-pro-val | 41 | 0.07471926 | 0.07377496 | 1.263803% | 29.60756564 | 0.95961894 |
| l24 | Tecnick | 100 | 0.07248089 | 0.07155704 | 1.274608% | 29.37252346 | 0.96450567 |
| l458 | Kodak | 24 | 0.14718967 | 0.14426112 | 1.989644% | 27.09141952 | 0.96694175 |
| l458 | CLIC20-pro-val | 41 | 0.11312871 | 0.11216157 | 0.854904% | 30.77750515 | 0.97025366 |
| l458 | Tecnick | 100 | 0.10735822 | 0.10638830 | 0.903447% | 30.63407776 | 0.97437285 |
| l873 | Kodak | 24 | 0.21294149 | 0.20983435 | 1.459151% | 28.05278100 | 0.97734722 |
| l873 | CLIC20-pro-val | 41 | 0.16641886 | 0.16561309 | 0.484182% | 31.81327345 | 0.97780841 |
| l873 | Tecnick | 100 | 0.15660244 | 0.15560283 | 0.638313% | 31.86111727 | 0.98144565 |
| l1664 | Kodak | 24 | 0.30274116 | 0.29897604 | 1.243675% | 29.37287786 | 0.98456088 |
| l1664 | CLIC20-pro-val | 41 | 0.24591338 | 0.24410101 | 0.736993% | 32.89700436 | 0.98355459 |
| l1664 | Tecnick | 100 | 0.23482222 | 0.23305304 | 0.753413% | 33.08872167 | 0.98700678 |
| l3173 | Kodak | 24 | 0.43848334 | 0.43407704 | 1.004897% | 30.57119078 | 0.98946687 |
| l3173 | CLIC20-pro-val | 41 | 0.36634596 | 0.36375753 | 0.706552% | 33.98620855 | 0.98816711 |
| l3173 | Tecnick | 100 | 0.35477444 | 0.35217422 | 0.732924% | 34.22235808 | 0.99090637 |
| l605 | Kodak | 24 | 0.60289849 | 0.59844553 | 0.738592% | 31.83083480 | 0.99282461 |
| l605 | CLIC20-pro-val | 41 | 0.52112335 | 0.52006533 | 0.203028% | 35.13082039 | 0.99142794 |
| l605 | Tecnick | 100 | 0.50580111 | 0.50403286 | 0.349594% | 35.37754805 | 0.99367309 |

Status: **fully integrated and source-equivalent with a stream-grouping
boundary**. Every point independently has complete finite 24/41/100
actual+estimate records and all 18 dataset-level macro-average gaps pass 3%.
The lowest-rate Kodak point is closest to the boundary at `2.976911%`.

## 2026-07-19 — ELIC Chandelier third-party MSE curve

This card is the public Vincent Chandelier reimplementation at revision
`92a9ece1e6e1a188a12dfd7a58f9b51c554f9f2d`. It is not the unavailable ELIC
paper-author implementation, and no verdict crosses that boundary. The
checkout was source-clean apart from runtime caches. Every standard artifact
was metadata-validated and fresh strict-loaded; all six labels completed 24
finite Kodak author-source comparisons on CUDA.

| Label | Raw SHA-256 | Standard SHA-256 | Forward max abs | Likelihood max abs | Actual max abs | Standard-author bytes/image |
|---|---|---|---:|---:|---:|---:|
| l0.004 | `c56d4c1a03ed24cea371e7b6abbf90ec417eec3e49625284fbb685a757dac792` | `660d4672c264986d1bbe6410d66103da9b40b37f4f12ba0a328874b1fd3aaf81` | 2.3841858e-7 | 0.0 | 0.09688097 | 0.0000 |
| l0.008 | `4660eefab6243a7df02f1028e1f153401a594f4afeb0bbe35e74fbac895dab25` | `bb5cfa18dd9469a480ab528844157c3d8a0463d54d7fd821636820d9052731fe` | 0.16275886 | 0.92012513 | 1.0 | -0.1667 |
| l0.016 | `22ac80a2f72ffb37924fe19ecc3fc8bfbede3138fdbcc164f820bf7c3331a322` | `4ee05e03a0be14d897b9e93217832a96249a06d2d06e38ca77d26749c107ab88` | 0.20360407 | 0.99946392 | 1.0 | -0.1667 |
| l0.032 | `1ecd4eac804b84850fd3479c7d9a47f850a7e32bca2849406e58fbc809b31044` | `49deb19b2d221efc8fdd56fc7eeb5e139c390f5d9262c5d9eea1c14ddbd40a3e` | 0.10513759 | 0.99824828 | 0.09346923 | +0.3333 |
| l0.15 | `4ae38a952a4505e47eed831ecf1fa7370aa66e1dc69a00861f7943feb5590871` | `93b5f7bf4cfbd51f355da52f3a41902b958fd571b2077db47d3de885d7ff21f6` | 0.06262204 | 0.98606485 | 0.07850552 | +0.1667 |
| l0.45 | `9a1ac35d806d441d04546ec49b3e849a62bfa410718d0623487c234d21fa4be8` | `dc1aafce382c744c67155660b359cec45b8dbb0794f27e4abb7f4e4d729d5632` | 0.03949419 | 0.99972326 | 1.0 | 0.0000 |

All six points are rejected under the current protocol. In particular, l0.004
has byte-identical payload sizes and near-exact forward inference but still
fails actual decoded reconstruction equivalence. None enters post-source
three-dataset evaluation; `integrated_points` and `remaining_points` are empty.

## 2026-07-19 — `cheng2020-anchor-checkerboard` MSE asset boundary

`conf/plan/cheng2020-anchor-checkerboard.yaml` is a self-contained
`waiting-weight` card for the MSE curve reported by the CVPR 2021 paper. It
locks `compressai.models.sensetime.Cheng2020AnchorCheckerboard` with `N=192`
and the standard CUDA/Kodak→CLIC20-pro-val→Tecnick protocol, but deliberately
contains no `load`, `multi_run`, or `prepare` recipe because no compatible
author or CompressAI model-zoo checkpoint is publicly available.

The CompressAI class is a paper-derived mechanism implementation introduced at
revision `cdac4678f6917c028402aaaf0997a5481bf2b2be`, not an official model-zoo
release. FlashGMM's public `Cheng2020AnchorCheckerboardGMMv2` weights are not a
substitute: that model adds a Gaussian-mixture entropy model and is not
architecture-compatible. Status: **waiting-weight; no reproduction verdict**.

The separate `conf/plan/cheng2020-anchor-checkerboard-msssim.yaml` card records
the six MS-SSIM points published in the official supplementary material:
lambda `1/3/16` use `N=128`, while `40/120/360` use `N=192`. These are reported
curve identities only, not executable `multi_run` labels, because no compatible
checkpoint is available. Its status is also **waiting-weight; no reproduction
verdict**.

Both cards use the non-executable native-card schema: checkpoint status is
explicitly `unavailable`, source-equivalence and actual coding are
`not-run-no-checkpoint`, and parameter count/MACs/FLOPs are retained as
`pending` inventory fields. They intentionally declare no `load`, `multi_run`,
or `prepare` section.

## 2026-07-19 — `elic-official` MSE asset boundary

`conf/plan/elic-official.yaml` is a separate self-contained `waiting-weight`
card for the paper-author ELIC MSE curve. It locks CompressAI
`Elic2022Official` at `N=192`, `M=320`, and groups
`[16, 16, 32, 64, 192]`, together with the standard CUDA three-dataset
protocol. The class is a paper-derived implementation introduced at revision
`4c33f0e3537f1aa9a5b5ad1ac2c74661b840fead`; it is not backed by an author or
CompressAI model-zoo checkpoint, so the card deliberately has no
`load`/`multi_run`/`prepare` entries.

Vincent Chandelier's public checkpoints belong only to the separately named
`Elic2022Chandelier` implementation and its rejected source-gate verdict is not
inherited in either direction. Status: **waiting-weight; no reproduction
verdict**.

The official supplementary material also reports a distinct MS-SSIM-optimized
ELIC curve at lambda `3/12/40/120`. It is preserved in the separate
`conf/plan/elic-official-msssim.yaml` card, with no executable labels or
inherited Chandelier verdict. Status: **waiting-weight; no reproduction
verdict**.

Both official-architecture cards also retain `pending` parameter-count,
MACs, and FLOPs fields without running complexity measurement in this pass.
Their source and three-dataset result fields are explicitly
`not-run-no-checkpoint`, not zero-valued measurements.

## 2026-07-19 — MLIC / MLIC+ reported-curve asset boundary

Four self-contained non-executable cards now preserve the distinct paper
curves without pretending that published result JSON is a checkpoint:

| Plan | Architecture | Objective | Reported lambdas | Status |
|---|---|---|---|---|
| `conf/plan/mlic.yaml` | `MLIC` (N=192, M=192, 6 slices) | MSE | 0.0018, 0.0035, 0.0067, 0.013, 0.025, 0.0483 | waiting-author-assets |
| `conf/plan/mlic-msssim.yaml` | `MLIC` (N=192, M=192, 6 slices) | MS-SSIM | 2.4, 4.58, 8.73, 16.64, 31.73, 60.5 | waiting-author-assets |
| `conf/plan/mlicplus.yaml` | `MLICPlus` (N=192, M=320, 10 slices) | MSE | 0.0018, 0.0035, 0.0067, 0.013, 0.025, 0.0483 | waiting-author-assets |
| `conf/plan/mlicplus-msssim.yaml` | `MLICPlus` (N=192, M=320, 10 slices) | MS-SSIM | 2.4, 4.58, 8.73, 16.64, 31.73, 60.5 | waiting-author-assets |

The implementations are the CompressAI adaptations introduced at revision
`6aec9508c6bf5b593957f037e96430c65df1ea42`. The public author repository's
available implementation/checkpoint history is for MLIC++, while the older
MLIC/MLIC+ release leaves only published result data. Consequently these cards
contain no `load`, `multi_run`, or `prepare` keys and inherit no MLIC++ verdict.
Status: **waiting-author-assets; no reproduction verdict for any reported
point**.

All four cards now share the same non-executable inventory contract. Each
declares the missing checkpoint, keeps parameter count/MACs/FLOPs as `pending`,
and records source-equivalence and actual coding as `not-run-no-checkpoint`.
None contains `load`, `multi_run`, or `prepare`, so published result JSON cannot
accidentally become an executable checkpoint label.

## 2026-07-19 — operational verdict correction for CCA, DCAE, and MBT q1

The acceptance target now asks whether the converted standard artifacts can
complete their full CUDA card batch with finite actual coding and estimation,
with each dataset-average estimated/actual rate gap at most `3%`. Exact
source-tensor and source-bitstream equivalence remains diagnostic. Therefore
the older source-first rejections below remain provenance evidence but no
longer describe standard-model usability.

| Card | Points | Full datasets | Rate-gap range | Aggregate reference comparison | Operational verdict |
|---|---:|---|---:|---|---|
| `cca-mse.yaml` | 4 | 24 / 41 / 100 | 0.347%–0.513% | author bpp delta −0.468%–+0.567%; PSNR delta −0.0075–+0.0043 dB | fully integrated |
| `dcae-mse.yaml` | 6 | 24 / 41 / 100 | 0.267%–1.106% | author bpp delta +0.076%–+1.507%; PSNR delta −0.0145–+0.0045 dB | fully integrated |
| `dcae-msssim.yaml` | 6 | 24 / 41 / 100 | 0.313%–0.949% | Kodak author bpp delta +0.43%–+1.11%; MS-SSIM-dB delta −0.07–−0.20 dB | fully integrated |
| `mbt2018.yaml` q1 | 1 | 24 / 41 / 100 | 0.282%–0.772% | actual bpp differs from the earlier same-checkpoint run by at most 0.031% | operationally integrated |

The authoritative batch artifacts are
`/tmp/cca-mse-standard-only-full-cuda.json`,
`/tmp/dcae-mse-standard-only-full-cuda.json`, and
`/tmp/dcae-msssim-standard-only-full-cuda.json`, each independently checked by
`compressai/evaluation/validation.py`. MBT q1 is retained in the existing
`/tmp/mbt2018-q1-q8-full-cuda.json` batch. MBT q2 remains unresolved because
its repeatable Kodak rate gap is `4.275600%`; q3–q8 await the new whole-card
standard batch.

No whole-model CPU evaluation and no point-level cuDNN override is used in
these operational verdicts. Network execution is CUDA; entropy-coder CPU
internals remain the normal CompressAI boundary.

## 2026-07-19 — Scale Hyperprior MS-SSIM operational full curve

`conf/plan/bmshj2018-hyperprior-msssim.yaml` completed one CUDA q1–q8 batch
over Kodak, CLIC20-pro-val, and Tecnick in actual+estimate mode. The complete
result `/tmp/bmshj2018-hyperprior-msssim-q1-q8-operational-full-cuda.json`
passed `compressai/evaluation/validation.py`: every label has 24/41/100 finite
records, live artifact hashes and resolved per-label model overrides match the
card, and all estimated/actual rate gaps pass `3%`.

| Point | Kodak gap | CLIC20-pro-val gap | Tecnick gap | Verdict |
|---|---:|---:|---:|---|
| q1 | 0.279267% | 0.126902% | 0.076199% | integrated |
| q2 | 0.188779% | 0.079702% | 0.047160% | integrated |
| q3 | 0.383866% | 0.348066% | 0.299983% | integrated |
| q4 | 0.277750% | 0.203800% | 0.195630% | integrated |
| q5 | 0.208658% | 0.196243% | 0.181734% | integrated |
| q6 | 0.361844% | 0.345882% | 0.344284% | integrated |
| q7 | 0.112122% | 0.129472% | 0.113485% | integrated |
| q8 | 0.209503% | 0.234199% | 0.170500% | integrated |

The card is now **fully integrated** under the standard-only operational
criterion. Earlier q1/q3/q6–q8 source diagnostics remain recorded and are not
rewritten as exact source-equivalence claims. q6–q8 continue to use their
per-label `N=192/M=320` model override in the same card.

## 2026-07-19 — explicit acceptance of near-threshold rate gaps

The default `3%` dataset-average estimated/actual gap remains an automatic
review threshold, not a claim that a stable result slightly above it is
unusable. The user explicitly accepted `mbt2018/q2` Kodak `4.275600%` and
`elic-chandelier/l004` Kodak `3.349719%` after reviewing their complete finite
three-dataset runs. Both values remain recorded exactly and are not rewritten
as `<=3%`; the acceptance is point-specific and does not change unrelated
labels.

ELIC Chandelier completed all six labels over 24/41/100 images. l008–l45 pass
the default threshold, while l004 is accepted by the explicit boundary above.
The third-party MSE card is therefore **fully operationally integrated**; its
older Chandelier-source mismatches remain diagnostics and no verdict is
transferred to the unavailable paper-author ELIC cards.

## 2026-07-19 — non-executable native-card inventory contract

Missing weights do not prevent creation of a complete model card. The native
inventory cards for Checkerboard MSE/MS-SSIM, official ELIC MSE/MS-SSIM,
MLIC/MLIC+ MSE/MS-SSIM, and TCM Base all preserve architecture identity,
objective, provenance and the common CUDA evaluation protocol. They use:

- top-level `waiting-weight`, `waiting-author-assets`, or `unavailable` status;
- `card.checkpoint.status: unavailable` with the concrete asset boundary;
- explicit `not-run-no-checkpoint` source and actual-coding states; and
- no `load`, `multi_run`, or `prepare` section until a traceable compatible
  checkpoint exists.

These cards are complete inventory artifacts but are not integrated models.
WeConvene is a separate manual architecture and is outside this native pass.
Model-profile and BD-rate fields are included only when measurements are available.

## 2026-07-20 — MBT and Cheng2020 Attention full-curve completion

Four remaining official curves completed one-card, multi-label CUDA batches in
actual+estimate mode over Kodak / CLIC20-pro-val / Tecnick (24 / 41 / 100
images). Every dataset record is complete and finite, every standard artifact
fresh strict-loads, and the result metadata resolves the label-specific model
overrides from the card.

| Card | Points | Kodak gap by point (%) | CLIC gap by point (%) | Tecnick gap by point (%) | Verdict |
|---|---:|---|---|---|---|
| `mbt2018.yaml` | q1–q8 | 0.282, **4.276**, 0.204, 0.508, 0.735, 0.370, 0.341, 0.220 | 0.686, 2.818, 0.080, 0.616, 0.941, 0.473, 0.452, 0.238 | 0.772, 2.117, 0.174, 0.745, 0.681, 0.361, 0.293, 0.233 | fully integrated; q2 explicit acceptance |
| `mbt2018-msssim.yaml` | q1–q8 | 0.922, 0.823, 0.406, 0.326, 0.130, 0.077, 0.098, 0.122 | 1.536, 1.057, 0.712, 0.464, 0.190, 0.017, 0.163, 0.034 | 0.864, 0.663, 0.412, 0.334, 0.058, 0.069, 0.068, 0.065 | fully integrated |
| `cheng2020-attn.yaml` | q1–q6 | 1.265, 0.863, 0.542, 0.517, 0.340, 0.217 | 1.504, 1.114, 0.733, 0.724, 0.536, 0.320 | 1.368, 0.854, 0.515, 0.486, 0.416, 0.204 | fully integrated; source exact |
| `cheng2020-attn-msssim.yaml` | q1–q6 | 2.000, 1.150, 0.881, 0.610, 0.317, 0.269 | 2.394, 1.540, 1.030, 0.756, 0.304, 0.553 | 2.333, 1.643, 1.052, 0.727, 0.344, 0.394 | fully integrated; source exact |

The MBT q2 Kodak gap remains recorded as `4.275600%` and is accepted only by
the explicit point-level user decision documented above. All other points in
these four curves pass the default `3%` automatic threshold. MBT's older
non-finite official-source diagnostics are retained as provenance diagnostics;
they do not invalidate the complete finite standard-artifact batches. Both
Cheng2020 curves additionally passed exact source-equivalence at every point.

Authoritative batch results:

- `/tmp/mbt2018-mse-q1-q8-operational-full-cuda.json`
- `/tmp/mbt2018-msssim-q1-q8-operational-full-cuda-gpu0.json`
- `/tmp/cheng2020-attn-mse-q1-q6-post-source-full-cuda.json`
- `/tmp/cheng2020-attn-msssim-q1-q6-full-cuda-v2.json`

## 2026-07-20 — LALIC MSE q1–q6

`conf/plan/lalic-mse.yaml` integrates the official Bi-RWKV4 MSE curve from
`sjtu-medialab/RwkvCompress` at revision
`d2808464be304a956ff94687b1b0f2c1e68fe8dc`. The self-contained card uses the
isolated `lic-lalic` UV group and its private, inference-only
`caext_lalic_biwkv4` CUDA operator. Its packaged C++/CUDA sources live in
`compressai/ops/_lalic_biwkv4`, not in `compressai.models`: this is a
model-private operation boundary and is deliberately not a public `ops`
export. Lazy loading leaves strict checkpoint loading free of JIT side effects.

The card now omits `prepare.converter`. All six raw author checkpoints
strict-load directly through the current `CompressionModel` compatibility
path; after `update(force=True)`, each direct-loaded state dict exactly equals
its existing standard artifact (1,623 tensors per point). A fresh q1 standard
artifact made through the no-converter prepare branch has
`meta.converter = {"kind": "none"}` and the same state dict as the retained
artifact. The old converter therefore was redundant and was removed without
rewriting the established artifact hashes or the accepted batch result.

| Label | Raw SHA-256 | Standard SHA-256 |
|---|---|---|
| mse-l0018 | `7ee052024ae70dec61f14f1b480706797e7855952818170aa560e20536f20584` | `ed078f1bde7e4f9c73a050974fea4c1b0110c40b8e689d5617a5f27169413110` |
| mse-l0035 | `371c4467ef4e26e9c0f9ea9c298653cf9322c49dffc0be7fccbe708d0eff4f7a` | `bc93d1f31371e12e308cdd063bd69ebf6a03eb16c6fa42a077dcc6d55a8f11b9` |
| mse-l0067 | `2684fbb8ebc5f9aec2d3f6aab927e409e09609cdf64a90aa8cbc044889586252` | `da3932816e326e0442ba4376612373ed09619a1e2f0160eb707b5e8653c2aa23` |
| mse-l013 | `aafcc2a0be7c9dfe1ee2d88c558d47784582bf1a18ffea7caf957b1577827364` | `6c8bc2afa5357e84fe12973b1998f820c41512b12a18a4bdd564d2b96bace4d9` |
| mse-l025 | `1c98570750143e896d490836988d94d1f5549db9d42eb9d0c6e259602c335489` | `24380029a683516a08139516a8c2e5708834289886564edfc0396f5fa3080e24` |
| mse-l0483 | `cd2a1a9967229e67f61e476700b7fc9bb4c4fce6dca3cf9a9951d7b7ca224589` | `225389ff9d1595f142c7175b325039d8d857c4d1b5836184d103ca6b86c715a3` |

One CUDA batch (`/tmp/lalic-mse-full.json`) completed actual+estimate coding
for every point on Kodak / CLIC20-pro-val / Tecnick (24 / 41 / 100 images),
with per-image macro averaging and original-pixel payload denominators. It
passes `compressai/evaluation/validation.py`; all 1,980 image-mode records are
finite and every dataset-level estimated/actual gap is below 3%.

| Label | Kodak actual / estimate / gap | CLIC20-pro-val actual / estimate / gap | Tecnick actual / estimate / gap |
|---|---|---|---|
| mse-l0018 | 0.114909 / 0.113090 / 1.583073% | 0.089222 / 0.088549 / 0.753937% | 0.099334 / 0.098595 / 0.744324% |
| mse-l0035 | 0.186086 / 0.184149 / 1.041093% | 0.140846 / 0.140297 / 0.389871% | 0.146327 / 0.145800 / 0.360012% |
| mse-l0067 | 0.285702 / 0.283496 / 0.772067% | 0.206882 / 0.205875 / 0.487175% | 0.204064 / 0.203079 / 0.482260% |
| mse-l013 | 0.425629 / 0.423059 / 0.603842% | 0.304702 / 0.303382 / 0.433074% | 0.291036 / 0.289801 / 0.424157% |
| mse-l025 | 0.601437 / 0.598413 / 0.502855% | 0.431737 / 0.430166 / 0.363855% | 0.405297 / 0.403993 / 0.321743% |
| mse-l0483 | 0.830638 / 0.826507 / 0.497270% | 0.607829 / 0.605495 / 0.383966% | 0.565070 / 0.562888 / 0.386283% |

The comparison reference is the preserved pre-integration author-source
actual-coding result, not a fresh source-tensor equivalence gate. Its same
dataset MSE values differ by at most `0.000136` bpp and `0.001515` dB from the
integrated batch. Status: **fully integrated under the standard-artifact
operational criterion**; fresh source equivalence remains `not-run` diagnostic
evidence rather than an inherited verdict.

## 2026-07-20 — GLIC MSE q1–q6

`conf/plan/glic-mse.yaml` integrates the six-point official MSE curve from
`UnoC-727/GLIC` revision `53e6d4e3aff5bde6abd0bf19a2c18f3d0877e326`.
The self-contained card uses the isolated `lic-glic` UV group for
`PyWavelets` and `pytorch_wavelets`; graph construction, network execution
and actual coding run on CUDA. The card preserves the author evaluator's
trailing edge-replicated padding to a multiple of 128.

The current model reuses CompressAI's shared AuxT `WLS` / `iWLS` with the
native `DWT2D` / `IDWT2D` wrappers. This intentionally changes the author
state layout: `tools/checkpoints/converters/glic.py` renames `.OLP.` to
`.olp.` and drops only the deterministic author wavelet-filter buffers, which
the native modules reconstruct. The new standard artifacts live under
`weights/glic/native-wavelets/`; the older exact-backend artifacts remain
untouched for historical audit. The independent legacy-hyperprior wrapper is
still necessary for forward and actual coding.

The backend change was accepted under the user's requested final-Kodak
criterion rather than a bit-exact gate. A complete six-label CUDA
actual+estimate Kodak run (`6 × 2 × 24 = 288` finite records) passed every
rate-gap check. Relative to the retained exact PyWavelets backend, the largest
absolute delta is `0.000064426` actual bpp, `0.000099301` estimated bpp,
`0.002751708 dB` PSNR, and `0.000020541` MS-SSIM. All native-backend
estimated/actual gaps remain below 3%.

The preceding exact-backend maintenance lineage first removed redundant
conversion, shared the original PyWavelets layer arithmetic, and then shared
the AuxT block logic. The native-backend migration deliberately supersedes its
direct-raw/no-converter runtime path while retaining the historical artifacts
and three-dataset benchmark for audit.

### Current native-wavelet artifacts and Kodak validation

| Label | Raw SHA-256 | Native standard SHA-256 | Actual bpp | Estimate bpp | Gap | Actual PSNR | Actual MS-SSIM |
|---|---|---|---:|---:|---:|---:|---:|
| mse-l0017 | `260959c0ee47703d443b4bdef98a3bf95febc4eaf3a2641db08433c80224bf84` | `12c599b2b5c53a4f38e67b23e4d94e5101936e2bd4f6f8755a43456eb8473daa` | 0.111507840 | 0.109804051 | 1.527954% | 29.231110 | 0.928970233 |
| mse-l0035 | `2ce467fd8921b05382a7666ac5be86ae5fa4c918900f93d42e3245ea88c66f50` | `5beddc48c282dde2557a9d9c22876b5c99c4189f05f7a6d3dedc7de80d941185` | 0.186353895 | 0.184434648 | 1.029894% | 30.978551 | 0.953409282 |
| mse-l0067 | `9821ce85172bbe5fa3683cc1832aa64cba71bb8f50b106c13e3c46f6b7f9919f` | `80d05de834a9a8d209db6ea95c26d0f4014c338f028bec790e5c553bbaf83985` | 0.283070882 | 0.280800379 | 0.802097% | 32.663066 | 0.968876697 |
| mse-l013 | `8f9c6bdbdd75f16e94f9ae850944b8b86a21db25ee42fa80038a5361b8a4cf88` | `785db5506ae5a7b27786d17e78b53c5a9a0da1da42402a2b3ff3cf88b02252f6` | 0.416680230 | 0.413928797 | 0.660322% | 34.423007 | 0.979376870 |
| mse-l025 | `bd5668c330373dcbfea6ca84807f7f5f66c117153bdcd6eb3e6d9c5673733295` | `bf1a419977609bfd39c11844c54a696e5fcb1d07ed6be9032e7d676fc356b3aa` | 0.587809245 | 0.584598079 | 0.546294% | 36.204869 | 0.986154079 |
| mse-l05 | `a15f6a1d3bebd8eddc68a3e5f3d5f8ca3e28972b429e10bdfbe01b3a7d45f225` | `27b5f1a5d11904f680ae6495b4de9e4f055988f49720c1c978ce1c4f768cc7fb` | 0.821400960 | 0.817466678 | 0.478972% | 38.122310 | 0.990807272 |

### Historical exact-backend artifacts

| Label | Raw SHA-256 | Standard SHA-256 |
|---|---|---|
| mse-l0017 | `260959c0ee47703d443b4bdef98a3bf95febc4eaf3a2641db08433c80224bf84` | `f2feb8917f5820dcffe6e32be9cca75d52d2bd8828ceb6e35eec8f9330e676bd` |
| mse-l0035 | `2ce467fd8921b05382a7666ac5be86ae5fa4c918900f93d42e3245ea88c66f50` | `ce69460574013007b0f8b9d3ab83b1fefcaa2c99629761f7b76b666744ea1370` |
| mse-l0067 | `9821ce85172bbe5fa3683cc1832aa64cba71bb8f50b106c13e3c46f6b7f9919f` | `7b1da4595cf5132e3293f84ea709149d21ce47fca456ebf59ccb4fe369d5d101` |
| mse-l013 | `8f9c6bdbdd75f16e94f9ae850944b8b86a21db25ee42fa80038a5361b8a4cf88` | `a5ae181f64fa19e9ae4fcc4cc84ef256d01619e866302e35dfe6d338cfabfd4f` |
| mse-l025 | `bd5668c330373dcbfea6ca84807f7f5f66c117153bdcd6eb3e6d9c5673733295` | `2dd7d520ec0f990d3aa20d424d561d181d83dbd016111f486a73257aa0e73693` |
| mse-l05 | `a15f6a1d3bebd8eddc68a3e5f3d5f8ca3e28972b429e10bdfbe01b3a7d45f225` | `7b536d193873b0867cadfb6c14e3cda8b6ddc488f6bd019b89d439f620295c3c` |

All six historical exact-backend standard artifacts were metadata-validated and
fresh strict-loaded before the CUDA batch. One historical batch
(`/tmp/glic-mse-full.json`) completed actual+estimate coding for every label
on Kodak / CLIC20-pro-val / Tecnick (24 / 41 / 100 images), with per-image
macro averaging and original-pixel payload denominators.
`compressai/evaluation/validation.py` passed: all `1,980` image-mode records are
complete and finite, live artifact hashes match the card, and every
dataset-average rate gap is below 3%.

| Label | Dataset | Images | Actual bpp | Estimate bpp | Gap | Actual PSNR | Actual MS-SSIM |
|---|---|---:|---:|---:|---:|---:|---:|
| mse-l0017 | Kodak | 24 | 0.111467150 | 0.109770888 | 1.521759% | 29.231391 | 0.928979931 |
| mse-l0017 | CLIC20-pro-val | 41 | 0.084551886 | 0.083888944 | 0.784066% | 31.134900 | 0.945694718 |
| mse-l0017 | Tecnick | 100 | 0.094447111 | 0.093749733 | 0.738379% | 31.409749 | 0.955326599 |
| mse-l0035 | Kodak | 24 | 0.186323378 | 0.184404079 | 1.030090% | 30.977665 | 0.953388741 |
| mse-l0035 | CLIC20-pro-val | 41 | 0.138369411 | 0.137482438 | 0.641018% | 32.756108 | 0.962630547 |
| mse-l0035 | Tecnick | 100 | 0.143905111 | 0.143022916 | 0.613039% | 33.040152 | 0.968073577 |
| mse-l0067 | Kodak | 24 | 0.283104791 | 0.280809885 | 0.810621% | 32.660314 | 0.968859784 |
| mse-l0067 | CLIC20-pro-val | 41 | 0.206886548 | 0.205748806 | 0.549935% | 34.241114 | 0.973250649 |
| mse-l0067 | Tecnick | 100 | 0.204928222 | 0.203807941 | 0.546670% | 34.507206 | 0.976197972 |
| mse-l013 | Kodak | 24 | 0.416710748 | 0.413909099 | 0.672324% | 34.422889 | 0.979368215 |
| mse-l013 | CLIC20-pro-val | 41 | 0.301037452 | 0.299501478 | 0.510227% | 35.744196 | 0.980620249 |
| mse-l013 | Tecnick | 100 | 0.288882000 | 0.287452838 | 0.494722% | 35.962113 | 0.982201830 |
| mse-l025 | Kodak | 24 | 0.587761773 | 0.584586846 | 0.540172% | 36.206634 | 0.986154435 |
| mse-l025 | CLIC20-pro-val | 41 | 0.427565045 | 0.425741796 | 0.426426% | 37.253586 | 0.985939805 |
| mse-l025 | Tecnick | 100 | 0.401048444 | 0.399374178 | 0.417472% | 37.386382 | 0.986627868 |
| mse-l05 | Kodak | 24 | 0.821465386 | 0.817565979 | 0.474689% | 38.122461 | 0.990804461 |
| mse-l05 | CLIC20-pro-val | 41 | 0.611298449 | 0.608852514 | 0.400121% | 38.869359 | 0.990031870 |
| mse-l05 | Tecnick | 100 | 0.566214667 | 0.564046621 | 0.382902% | 38.892205 | 0.990106354 |

The author README's public R-D arrays are the reference, with an important
protocol qualification: they do not identify whether their displayed bpp is
the forward estimate or coded payload, although the released `test.py` reports
both. The historical exact-backend **estimated** bpp values match those arrays
most closely:
the largest absolute delta is `0.002204079` bpp (mse-l0035 / Kodak), and the
largest PSNR delta is `0.022300` dB (mse-l0017 / CLIC20-pro-val). Actual bpp is
expectedly higher because of finite bitstream payloads; its largest absolute
delta to the README bpp is `0.004123378`.

For the historical source diagnostic, the original author model was run with only its
release-era `HyperpriorLatentCodec` constructor replaced by the local legacy
wrapper required by the current CompressAI ABI. On `kodim01.png` at mse-l013,
the patched source and standard artifact had zero maximum difference for
forward reconstruction, y/z likelihoods and actual reconstruction, and both
emitted 36,308 payload bytes. This is diagnostic evidence, not a substituted
full-dataset source-equivalence claim.

Status: **integrated under the standard-artifact operational criterion**. The
current native-wavelet artifacts have the user-authorized complete Kodak
actual+estimate validation above; the historical exact-backend three-dataset
batch remains separately recorded rather than being presented as bit-exact
native-backend evidence. No point inherits source equivalence from another
rate; the historical mse-l013 one-image probe remains diagnostic only.

## 2026-07-20 — CMIC MSE q1–q7

`conf/plan/cmic-mse.yaml` integrates the seven-point MSE curve released with
CMIC_AuxT from `UnoC-727/CMIC` revision
`3b013032928b38403cf2c10f02a764cf4f664fa4`. The audited author revision has
no license file; that provenance is recorded on the card and is not used as a
technical gate.

The self-contained card uses the isolated `lic-cmic` UV group for the Mamba
selective-scan CUDA extension, `causal-conv1d`, PyWavelets, and Ninja. It does
not add BasicSR: the author code uses only `to_2tuple` and `trunc_normal_`,
which the compatibility implementation obtains from local Torch helpers. The
model reuses the generic PyWavelets Haar wrappers and the shared AuxT `OLP`
primitive, while preserving the author PascalCase state namespace and the
legacy hyperprior protocol. This permits direct raw strict-load; `prepare`
only verifies provenance, updates CDF state, and writes standard artifacts—no
converter is present.

| Label | Raw SHA-256 | Standard SHA-256 |
|---|---|---|
| mse-l0017 | `a01fc06bb2df608e96b19ac2b6d86693af3634f12eb5d884852122a04f0d2e4b` | `3249b9c45d51195fa4640869bcd5b6a2550a636e9a539677abd264c174cae828` |
| mse-l0025 | `286dbc21cbab0c98559cc9b1e1f4c395ac108e5dfa1bdafcfc3179ca47b11879` | `07d8e54ea026e8ede328a671424725e327cbcc7c3cf0a6529a98d20b8200c969` |
| mse-l0035 | `e60e80812075cc2474a4e97e4415d595622a7e001cd3b7fe354f7d24038751f3` | `609ce94954798ff80979b414615061f63af68abc280426855081a7f60645ae36` |
| mse-l0067 | `794fbc594109e9a23803944063087a72ca4780e5a9c9eb00dc58a40ea839a95e` | `9b996b870e592d9fcc744bec3a515411d26eef47cae9a2d1ab660f4bcc1f1bf9` |
| mse-l013 | `d6af6bd4e0e399f8f7110f9ec53450f9fd90139630e8d08ef559f71f7bc1c6b0` | `935a51dee9ca3c925098046eb2e3fcf788b58c7e3a415bbc0ae835b1de254cb0` |
| mse-l025 | `4770a793ce26f1a746b1d2925f355be337647617c9c879c68b2dfddae58b1866` | `0aa7c0ba2983013f667420a6a0aaf0bc9126fa6a41dd0e4eeb6e58479e54d2df` |
| mse-l05 | `3dfa647467521b6c1dfe5a6e035cd46a74b412206ba1b6772b630642409818d3` | `1026bbc7a788e03aa8c65e58c1535215c3a2349741ac2c61817fec32ab919ee5` |

The standard-artifact batch used CUDA for all transforms, selective scans,
analysis and reconstruction; CompressAI's entropy coder used its normal CPU
boundary. The author evaluator's trailing replicate padding to multiples of
64, original-pixel payload denominator, and per-image macro averaging were
kept. `compressai/evaluation/validation.py` passed `7 × 3 × 2 × (24 + 41 + 100) =
2,310` finite image-mode records, confirmed every label's fresh strict-loaded
artifact hash, and verified full Kodak / CLIC20-pro-val / Tecnick file
coverage. All dataset-average estimated/actual gaps are below 3%.

| Label | Dataset | Images | Actual bpp | Estimate bpp | Gap | Actual PSNR | Actual MS-SSIM |
|---|---|---:|---:|---:|---:|---:|---:|
| mse-l0017 | Kodak | 24 | 0.108486599 | 0.106753698 | 1.597341% | 29.175655 | 0.928176358 |
| mse-l0017 | CLIC20-pro-val | 41 | 0.082542602 | 0.081852705 | 0.835807% | 31.134745 | 0.945938109 |
| mse-l0017 | Tecnick | 100 | 0.090160222 | 0.089444390 | 0.793955% | 31.375958 | 0.955238971 |
| mse-l0025 | Kodak | 24 | 0.143476698 | 0.141680277 | 1.252065% | 30.086365 | 0.942232713 |
| mse-l0025 | CLIC20-pro-val | 41 | 0.107890253 | 0.107118428 | 0.715379% | 31.979046 | 0.955567944 |
| mse-l0025 | Tecnick | 100 | 0.113238889 | 0.112479397 | 0.670699% | 32.233752 | 0.962527358 |
| mse-l0035 | Kodak | 24 | 0.182111952 | 0.180110490 | 1.099028% | 30.909807 | 0.952734247 |
| mse-l0035 | CLIC20-pro-val | 41 | 0.135549036 | 0.134642322 | 0.668920% | 32.727643 | 0.962616846 |
| mse-l0035 | Tecnick | 100 | 0.137589111 | 0.136715274 | 0.635106% | 32.985308 | 0.967879004 |
| mse-l0067 | Kodak | 24 | 0.281236437 | 0.278892480 | 0.833447% | 32.582886 | 0.968427233 |
| mse-l0067 | CLIC20-pro-val | 41 | 0.204428991 | 0.203251848 | 0.575820% | 34.199125 | 0.973118706 |
| mse-l0067 | Tecnick | 100 | 0.198119778 | 0.197019796 | 0.555210% | 34.435692 | 0.975998151 |
| mse-l013 | Kodak | 24 | 0.417432997 | 0.414609888 | 0.676302% | 34.367653 | 0.979113003 |
| mse-l013 | CLIC20-pro-val | 41 | 0.299018667 | 0.297517888 | 0.501902% | 35.707041 | 0.980522007 |
| mse-l013 | Tecnick | 100 | 0.281749556 | 0.280408642 | 0.475924% | 35.900122 | 0.982057968 |
| mse-l025 | Kodak | 24 | 0.591545953 | 0.588288141 | 0.550728% | 36.168908 | 0.985983327 |
| mse-l025 | CLIC20-pro-val | 41 | 0.426318476 | 0.424386625 | 0.453147% | 37.213547 | 0.985825370 |
| mse-l025 | Tecnick | 100 | 0.394037556 | 0.392377044 | 0.421409% | 37.336504 | 0.986553506 |
| mse-l05 | Kodak | 24 | 0.826680501 | 0.822679436 | 0.483992% | 38.099826 | 0.990736651 |
| mse-l05 | CLIC20-pro-val | 41 | 0.610133782 | 0.607568522 | 0.420442% | 38.840827 | 0.990002149 |
| mse-l05 | Tecnick | 100 | 0.558400889 | 0.556178779 | 0.397942% | 38.863941 | 0.990091029 |

The author README R-D arrays are the reference evidence. They do not say
whether their displayed bpp is an actual payload or a forward estimate, so
both are reported above rather than forcing an interpretation: the largest
absolute difference is `0.002633782` bpp for actual payload and `0.003320564`
bpp for the estimate; the largest actual-PSNR difference is `0.004345` dB.

For one explicitly bounded source diagnostic, the author source at mse-l013
was run on `kodim01.png` after only replacing its two BasicSR helper imports
with equivalent Torch helpers and adapting its release-era hyperprior
constructor to the current CompressAI ABI. It and the standard artifact
emitted identical 36,452-byte payloads and shape, with zero maximum difference
in forward reconstruction, y/z likelihoods, and actual reconstruction. This
is diagnostic evidence for that one point only; it is not inherited by the
other labels and is not the completion gate.

Status: **integrated under the standard-artifact operational criterion**. Each
label earned its own complete CUDA actual+estimate result; no source result,
adjacent rate, or other objective supplies its verdict.

## 2026-07-20 — FLIC / FTIC MSE λ=0.0018–0.0483

`conf/plan/flic-mse.yaml` integrates the six-point MSE curve released with
the official FTIC / FLIC implementation at
[`qingshi9974/ICLR2024-FTIC` revision
`e0d488626d4744cd17bb9c6887ed64a5907fa63a`](https://github.com/qingshi9974/ICLR2024-FTIC/tree/e0d488626d4744cd17bb9c6887ed64a5907fa63a).
The audited repository declares no license.  The original evaluator's RGB,
symmetric-zero-pad-to-256, crop-back, original-pixel denominator, and
per-image macro-average protocol is retained.

The self-contained card performs direct raw strict loads; `prepare` only
verifies provenance, updates CDF state, and emits the standard artifact.  It
has no converter.  The isolated `lic-flic` UV group holds `range-coder==1.1`
solely for an author-stream diagnostic.  The default actual-coding path uses
the bundled `_flic_range` extension: CUDA constructs its fixed-precision
dynamic CDF rows, and the normal CPU entropy-coder boundary consumes them.

| Label | Raw SHA-256 | Standard SHA-256 |
|---|---|---|
| mse-l0018 | `555bd8131d6cfd3fc39354b02976a8382dcf62235aebf00cd37067cb5ced2bf1` | `f17e090161ac9a9e84b53ae81812d56996d3ecc837bcc969ec9e10562760b9b1` |
| mse-l0035 | `b71e74a14aecac9dbcb14cc4b7fcf1cccf27c9d7e16242c66907b6966acfe42b` | `099725bb7d86f2dd72c5f8ffe44b57bdeede7f4a923a7d3d3298da73ce51201a` |
| mse-l0067 | `9d393209e3a31e7e8d4c47fce36aa31bf7bab248ea5286596a8de743df5664ef` | `65c8763bbb7a17c061d5ef2cd7c6734ad03089b01b4385f8b8faf17932d4c511` |
| mse-l013 | `f65f9eb7b7a7403dadd0340b383ade3593bdb9cfd8f832baad6f4de6d70c7e15` | `71a56a731e8b5c0ec49a6eb9c734db5d58c9ddfb6b2aa7daeb78d2c1e3508003` |
| mse-l025 | `eda1aea7cedc01d7686a306434f0c453729b7fe88741c2dd626987ecc352872d` | `2d6ed038a2b796dc4cb006d4c6f00b3fce9cc121c4f656e310c68278660ff680` |
| mse-l0483 | `fb1f167423fc36f36c25f3bc1a2443aabae9025ea5114a0a63631022742ee356` | `682264f8ae9f7182ec0052d0e408fd31d4c89537171a462b7ec4d7da598969fc` |

The final CUDA batch was checked with
`compressai/evaluation/validation.py`: all `6 × 2 × (24 + 41 + 100) = 1,980`
image-mode records are present and finite, each fresh strict-loaded artifact
matches its hash, and every average estimated/actual gap is below 3% (maximum
`1.607455%`).

| Label | Dataset | Images | Actual bpp | Estimate bpp | Gap | Actual PSNR | Actual MS-SSIM |
|---|---|---:|---:|---:|---:|---:|---:|
| mse-l0018 | Kodak | 24 | 0.129727681 | 0.128428272 | 1.001644% | 29.651194 | 0.937310236 |
| mse-l0018 | CLIC20-pro-val | 41 | 0.106638418 | 0.104924253 | 1.607455% | 31.407293 | 0.950974866 |
| mse-l0018 | Tecnick | 100 | 0.115532111 | 0.113855488 | 1.451218% | 31.658221 | 0.958773292 |
| mse-l0035 | Kodak | 24 | 0.200017293 | 0.198263290 | 0.876926% | 31.143402 | 0.956791048 |
| mse-l0035 | CLIC20-pro-val | 41 | 0.159442815 | 0.157128413 | 1.451556% | 32.825481 | 0.964617328 |
| mse-l0035 | Tecnick | 100 | 0.163169056 | 0.160849730 | 1.421425% | 33.099033 | 0.969412096 |
| mse-l0067 | Kodak | 24 | 0.298685710 | 0.296291268 | 0.801659% | 32.714744 | 0.970507157 |
| mse-l0067 | CLIC20-pro-val | 41 | 0.229817831 | 0.226686291 | 1.362618% | 34.223725 | 0.974188857 |
| mse-l0067 | Tecnick | 100 | 0.224972444 | 0.221769043 | 1.423908% | 34.485250 | 0.976937268 |
| mse-l013 | Kodak | 24 | 0.435996162 | 0.432763244 | 0.741501% | 34.428116 | 0.980256853 |
| mse-l013 | CLIC20-pro-val | 41 | 0.328530133 | 0.324258565 | 1.300206% | 35.688026 | 0.981081925 |
| mse-l013 | Tecnick | 100 | 0.311002500 | 0.306593761 | 1.417590% | 35.909322 | 0.982708790 |
| mse-l025 | Kodak | 24 | 0.613642375 | 0.609273087 | 0.712025% | 36.169728 | 0.986600009 |
| mse-l025 | CLIC20-pro-val | 41 | 0.459387472 | 0.453623352 | 1.254740% | 37.149281 | 0.986120862 |
| mse-l025 | Tecnick | 100 | 0.425616167 | 0.419600499 | 1.413402% | 37.300798 | 0.986958443 |
| mse-l0483 | Kodak | 24 | 0.841700236 | 0.836018103 | 0.675078% | 37.933431 | 0.990758965 |
| mse-l0483 | CLIC20-pro-val | 41 | 0.637052301 | 0.629622310 | 1.166308% | 38.640322 | 0.989893839 |
| mse-l0483 | Tecnick | 100 | 0.581393056 | 0.573536744 | 1.351291% | 38.681426 | 0.990092624 |

The author README arrays are the reference and do not identify whether their
displayed rate is estimated or actual, so this record reports both.  Against
those arrays, the largest absolute actual-rate difference is `0.010052301`
bpp, the largest estimate-rate difference is `0.006526913` bpp, and the
largest actual-PSNR difference is `0.027293` dB.  They are protocol-qualified
reported values, not a same-source exact comparator.

The experimental TCA predecessor KV cache remains disabled in the card.  A
full Kodak `mse-l013` diagnostic preserved R-D (actual bpp `0.435996162` vs
`0.435997857`; PSNR `34.428116` vs `34.428112`) but was slower in that
controlled run (`0.481906/0.490642` s encode/decode per image without cache,
`0.557787/0.515341` s with it).  The bundled batch coder also produced a
zero-difference reconstruction in its bounded author-row diagnostic; the
author and batch streams differed by 31 bytes on that image.  Neither is a
full source-equivalence claim.

Status: **integrated under the standard-artifact operational criterion**.
Every rate point earned its own full CUDA actual+estimate verdict; no label
inherits an adjacent-point or source-equivalence verdict.

## 2026-07-20 — FlashGMM Cheng2020 GMMv2 MSE λ=0.0018–0.025

`conf/plan/flashgmm-cheng2020-gmmv2-mse.yaml` integrates the five public MSE
checkpoints from [`tokkiwa/FlashGMM` `weight-release`
`fe307d2d994a5abbf0c358a6e20e990c6779c67f`](https://github.com/tokkiwa/FlashGMM/tree/fe307d2d994a5abbf0c358a6e20e990c6779c67f),
whose repository license is BSD-3-Clause-Clear.  The author protocol is kept:
RGB, symmetric zero padding to a multiple of 128, crop before metrics,
original-pixel payload denominator, and per-image macro averages.

The checkpoint model is a K=4 GMM architecture rather than a backend switch
for the current ordinary-Gaussian `Cheng2020AnchorCheckerboard`.  The local
compatibility model preserves the release's `latent_codec.hyper` namespace,
one-pass checkerboard prior and `3 × K × N` entropy head, so all raw weights
strict-load directly. `prepare` has no converter: it verifies provenance,
updates CDF state and writes a standard artifact.

| Label | Raw SHA-256 | Standard SHA-256 |
|---|---|---|
| mse-l0018 | `81407385f544fd39be843fc8f866eff2b41e187e12b1c2d62d4d542ddf734889` | `5827aa0796407218fdc55f9e2f92b42e71ed02f310bef189a0f4035fa62a5043` |
| mse-l0035 | `2802d7ea2dc811d8bb7b6a5f51a58039644cc4499d60a5de6891cab1ef14014a` | `cd069d239b1799cb68888793822b41357b8567f9306140e73e27f136b40e0be8` |
| mse-l0067 | `92e5022582d7abe8c8745f8e75e17d71855bf7f1982d921f5d7c18ca99b1eac8` | `fa199e3493b6e1a4fbe629c18ae077b7e274eaab518fee547cd0b81188307be8` |
| mse-l013 | `871fc31d00fa228fb227f09b4752a7a87a5681c9b3fb30c0927e4b6394d0343b` | `09031557989d6385bdcc46c06e1f5f300b174438eac47c863292226a9dfbd71a` |
| mse-l025 | `9fe46cd87e023b8b6d500a4d054470f5be0fe0340dca5f403480e4eb695703e2` | `4e18120aa98bf7918e2e7e5550bffb82fbdc83e9bde82e43b58020ca3ee9146f` |

Actual coding is isolated to the bundled `compressai._flashgmm` extension;
it does not modify global `compressai.ans` or add a Python compute dependency.
The extension uses an explicit portable scalar dynamic-GMM rANS path on the
normal CPU entropy-coding boundary. Its CDF selector is `0=polya`,
`1=a-and-s`, `2=logistic`, as implemented in the author C++ switch; the card
uses scalar Pólya by default. No author process-global environment setting,
`-march=native`, point-level SIMD option or point-level cuDNN constraint is
inherited. CUDA performs the model forward, transforms, GMM-parameter
prediction and reconstruction.

`compressai/evaluation/validation.py` passed for all
`5 × 2 × (24 + 41 + 100) = 1,650` finite image-mode records. It verified the
fresh strict-loaded artifacts and complete Kodak / CLIC20-pro-val / Tecnick
coverage. Every dataset-average estimated/actual gap is below 3% (range
`0.154613%`–`0.523496%`).

| Label | Dataset | Images | Actual bpp | Estimate bpp | Gap | Actual PSNR | Actual MS-SSIM |
|---|---|---:|---:|---:|---:|---:|---:|
| mse-l0018 | Kodak | 24 | 0.114454481 | 0.113855316 | 0.523496% | 28.355451 | 0.919677161 |
| mse-l0018 | CLIC20-pro-val | 41 | 0.087017979 | 0.086702653 | 0.362369% | 29.977515 | 0.935431912 |
| mse-l0018 | Tecnick | 100 | 0.099856000 | 0.099484878 | 0.371658% | 29.952214 | 0.946433173 |
| mse-l0035 | Kodak | 24 | 0.185468886 | 0.184820533 | 0.349575% | 29.975764 | 0.945404616 |
| mse-l0035 | CLIC20-pro-val | 41 | 0.137602362 | 0.137389611 | 0.154613% | 31.588333 | 0.954862467 |
| mse-l0035 | Tecnick | 100 | 0.147192000 | 0.146889252 | 0.205682% | 31.635802 | 0.961672027 |
| mse-l0067 | Kodak | 24 | 0.287068685 | 0.286295361 | 0.269386% | 31.537068 | 0.962904503 |
| mse-l0067 | CLIC20-pro-val | 41 | 0.213019221 | 0.212298310 | 0.338425% | 33.008168 | 0.967450308 |
| mse-l0067 | Tecnick | 100 | 0.217698000 | 0.216681833 | 0.466778% | 33.096426 | 0.971592066 |
| mse-l013 | Kodak | 24 | 0.435770671 | 0.434350502 | 0.325898% | 33.448389 | 0.976373235 |
| mse-l013 | CLIC20-pro-val | 41 | 0.315134706 | 0.314377962 | 0.240133% | 34.773507 | 0.977808035 |
| mse-l013 | Tecnick | 100 | 0.310198222 | 0.309317015 | 0.284079% | 34.831141 | 0.979753913 |
| mse-l025 | Kodak | 24 | 0.624742296 | 0.622894796 | 0.295722% | 35.194417 | 0.983831465 |
| mse-l025 | CLIC20-pro-val | 41 | 0.447267658 | 0.446128424 | 0.254710% | 36.218377 | 0.983562686 |
| mse-l025 | Tecnick | 100 | 0.433339556 | 0.431442248 | 0.437834% | 36.251999 | 0.984727268 |

Reference type: author-code protocol and paper. The release tag and README do
not publish a numeric full R-D table for these exact five GMMv2 checkpoints,
and the paper curve is not digitized into a false exact comparator. A q013
Kodak CUDA probe gives actual `0.435770671` bpp / `33.448389` dB and
`0.062201/0.069604` s actual encode/decode per image; the full batch table is
the operational result. Source-equivalence was not run and is not claimed.

Status: **integrated under the standard-artifact operational criterion**.
Each rate point completed its own three-dataset CUDA actual+estimate verdict;
no point inherits a verdict from ordinary Cheng checkerboard, another rate, or
another objective.

## 2026-07-21 — `mambaic/mse-l025` (integrated; accepted known rate-consistency problem)

| Field | Value |
|---|---|
| Plan | `conf/plan/mambaic-mse.yaml` |
| Model | `compressai.models.mambaic.MambaIC` (`N=128`, `M=320`, depths `[2, 2, 9, 2]`, five slices) |
| Raw checkpoint | `weights/raw/mambaic/checkpoint-l025.pth.tar`, SHA-256 `52157b4f97c437675f44a23e37a4db0047c838009ea06f708b7aa1c7ca124f59` |
| Standard checkpoint | `weights/mambaic/mse-l025.caext.pth`, SHA-256 `2cd19088745a1c3606b6f002017a53b1a9ee3857c11e8a40f900cf0feff2a726` |
| Reference | `AuroraZengfh/MambaIC` revision `160c43f51cfd22f91b9782cee55b545fa8939324`: author-maintained **reimplementation**, not the original paper-training code |
| Runtime | isolated `lic-mambaic` VMamba v2 `selective_scan_cuda_core` group; CUDA network path and normal CPU entropy-coder boundary |
| Protocol | RGB; symmetric zero padding to a multiple of 128 and at least 256 px; crop before metrics; original-pixel payload denominator; per-image macro average |

The raw state has 2,216 tensors and direct strict-loads without a converter.
`prepare` refreshed CDF state, wrote the standard artifact, and its CUDA
256px actual-coding smoke completed. The final card batch used the fresh
standard artifact, CUDA, and a process-wide expandable CUDA allocator for the
full-resolution CLIC images. It contains all `2 × (24 + 41 + 100) = 330`
actual/estimate records, with matching actual/estimate file sets and finite
per-image and aggregate values.

| Dataset | Images | Actual bpp | Estimate bpp | Gap | PSNR | MS-SSIM | Current result |
|---|---:|---:|---:|---:|---:|---:|---|
| Kodak | 24 | 0.613579644 | 0.609884017 | 0.602306% | 36.054108 | 0.986172254 | pass |
| CLIC20-pro-val | 41 | 0.890362261 | 0.970053690 | 8.950450% | 36.657746 | 0.983332776 | user accepted — known problem |
| Tecnick | 100 | 0.554437333 | 0.577623102 | 4.181856% | 37.105758 | 0.986075473 | user accepted — known problem |

The default validator retains the normal `3%` automatic gate. This card has
two label-local, exact-value acceptance records for the CLIC and Tecnick gaps;
they allow this card to be integrated while retaining `passed: false` in the
raw rate-consistency output and reporting `user-accepted-problem`. They do
not loosen the gate for another MambaIC point, objective, or card. This is not
an unexplained Extend payload-counting error: an author-source rerun of the
high-gap `Tecnick/RGB_OR_1200x1200_058.png` produces the same estimated
`2.938744059` and recursive actual `2.516377778` bpp as Extend. Its source
forward and actual reconstruction also differ by max abs `0.027794912`, which
is evidence of the author reimplementation's float-likelihood versus actual
coding boundary. A fixed `kodim01.png` author-source diagnostic remains exact
for forward reconstruction, y/z likelihoods, actual decoded reconstruction,
and total payload bytes; the two stream containers are not byte-identical.

The target schedules only the independent VMamba recurrence states one at a
time so a `2048 × 1365` CLIC image padded to `2048 × 1408` fits a 24 GiB GPU.
It preserves the source grouped-projection path; the fixed source diagnostic
above stayed exact after this change. No per-point cuDNN setting, CPU model
execution, converter, or global entropy-coder change was introduced.

Status: **integrated with a user-accepted, documented problem**. The decision
applies only to `mambaic/mse-l025`, not to another MambaIC point or objective.

## 2026-07-21 — WeConvene MSE λ=0.0025–0.05

`conf/plan/weconvene-mse.yaml` integrates the six released MSE checkpoints
from [`fengyurenpingsheng/WeConvene` revision
`7fae6c47e6841e17e4a92e7debc84ed350c0093c`](https://github.com/fengyurenpingsheng/WeConvene/tree/7fae6c47e6841e17e4a92e7debc84ed350c0093c).
The audited source has no LICENSE/COPYING/NOTICE file, so its provenance is
recorded but source code is not vendored. The target is a minimal compatibility
implementation, not an author-runtime dependency.

| Field | Value |
|---|---|
| Plan | `conf/plan/weconvene-mse.yaml` |
| Model | `compressai.models.weconvene.WeConvene` (`N=128`, `M=320`, Haar, five LF and five HF slices) |
| Raw checkpoints | six author files under `weights/raw/weconvene/`; all direct strict-load from `state_dict`, no converter |
| Standard artifacts | `weights/weconvene/mse-l0025.caext.pth` `c0f127a12e70a25767f6594b5da53fa53e9b73b8f77336213d4de299111cf5dd`; `mse-l0035` `fcefadc82225266c2796595ce00143254f23c5f5c18a59332d38dd7672b8d91b`; `mse-l0067` `4cb85068a68da0cc490af99932304505ba350a055de82761e22038db14162c60`; `mse-l013` `08a2dc194dfa3d94785eef654c002619c511de6d70ef002946ffcf299c75e6e7`; `mse-l025` `e87d5c31b54132cc3575b5b270a19d78cf6749b17973ff20464992e647505249`; `mse-l05` `eb6a99527bab8d8249d8111da78f1cc0941520c691125c8c07610435b60975b6` |
| Runtime | isolated `lic-weconvene` group with `PyWavelets>=1.4,<2`; it materializes fixed Haar filters while grouped-convolution DWT/IDWT and network execution remain on CUDA, with CompressAI's normal CPU entropy-coder boundary |
| Protocol | RGB; symmetric constant padding to a multiple of 128; crop before metrics; original-pixel payload denominator; per-image macro average |
| Reference | author README's six-point bpp/PSNR arrays (protocol-qualified) and a fixed `mse-l013` author-source CUDA diagnostic |

All six raw states direct strict-load, update their CDFs, and produce fresh
standard artifacts through `prepare`; no checkpoint converter or source code
vendoring is involved. On fixed `Kodak/kodim01.png`, the l013 source and target
match forward reconstruction, all three likelihood tensors, real means/scales,
actual decoded reconstruction, three stream groups, and the 38,880-byte
payload exactly. This is a diagnostic only; every label below earned its own
standard-artifact verdict.

| Label | Dataset | Images | Actual bpp | Estimate bpp | Gap | PSNR | MS-SSIM |
|---|---|---:|---:|---:|---:|---:|---:|
| mse-l0025 | Kodak | 24 | 0.162695991 | 0.162081942 | 0.377421% | 30.073765 | 0.944445305 |
| mse-l0025 | CLIC20-pro-val | 41 | 0.122209631 | 0.122041719 | 0.137397% | 31.847026 | 0.955581194 |
| mse-l0025 | Tecnick | 100 | 0.130495333 | 0.130385750 | 0.083975% | 32.000009 | 0.962208219 |
| mse-l0035 | Kodak | 24 | 0.203131782 | 0.202583621 | 0.269855% | 30.883438 | 0.954357805 |
| mse-l0035 | CLIC20-pro-val | 41 | 0.149776996 | 0.149615667 | 0.107713% | 32.578671 | 0.962776651 |
| mse-l0035 | Tecnick | 100 | 0.155692222 | 0.155602724 | 0.057484% | 32.716114 | 0.967757800 |
| mse-l0067 | Kodak | 24 | 0.309492323 | 0.308548858 | 0.304843% | 32.529913 | 0.969067725 |
| mse-l0067 | CLIC20-pro-val | 41 | 0.226528636 | 0.226184885 | 0.151747% | 34.042283 | 0.973136144 |
| mse-l0067 | Tecnick | 100 | 0.223867556 | 0.223617300 | 0.111788% | 34.181660 | 0.975822340 |
| mse-l013 | Kodak | 24 | 0.451887343 | 0.450547859 | 0.296420% | 34.286870 | 0.979372591 |
| mse-l013 | CLIC20-pro-val | 41 | 0.325001547 | 0.324114489 | 0.272940% | 35.556430 | 0.980536535 |
| mse-l013 | Tecnick | 100 | 0.311340000 | 0.310670965 | 0.214889% | 35.652287 | 0.981999170 |
| mse-l025 | Kodak | 24 | 0.636854384 | 0.635177042 | 0.263379% | 36.034844 | 0.986045929 |
| mse-l025 | CLIC20-pro-val | 41 | 0.461833307 | 0.460843262 | 0.214373% | 37.049955 | 0.985855534 |
| mse-l025 | Tecnick | 100 | 0.435069556 | 0.434438148 | 0.145128% | 37.077282 | 0.986523983 |
| mse-l05 | Kodak | 24 | 0.897060818 | 0.894389848 | 0.297747% | 37.956562 | 0.990746657 |
| mse-l05 | CLIC20-pro-val | 41 | 0.667248508 | 0.665588031 | 0.248854% | 38.684677 | 0.990062139 |
| mse-l05 | Tecnick | 100 | 0.622115111 | 0.620914409 | 0.193003% | 38.638573 | 0.990156877 |

The validator accepted all `6 × 3 × 2 × (24 + 41 + 100) = 1,980` CUDA
actual/estimate records: file sets are complete and ordered identically, every
record and aggregate is finite, and every live standard-artifact hash matches
the card. All 18 estimated/actual gaps are ordinary passes, ranging from
`0.057484%` to `0.377421%`. Against the author README's matching dataset and
rate arrays, the maximum absolute difference is `0.000528636` actual bpp and
`0.006113523` dB PSNR; the README does not distinguish actual from estimated
bpp, so it remains a protocol-qualified reference rather than a bit-exact
target.

Status: **integrated under the standard-artifact operational criterion**. No
rate-gap exception or known-problem marker is needed for this card.

## 2026-07-21 — TinyLIC MSE q1–q8

`conf/plan/tinylic-mse.yaml` integrates the eight public MSE checkpoints for
[TinyLIC](https://arxiv.org/abs/2204.11448), using author repository revision
[`b9081f7c4d18fc704babeb50f68c610ccff8791e`](https://github.com/lumingzzz/TinyLIC/tree/b9081f7c4d18fc704babeb50f68c610ccff8791e).
The Apache-2.0 raw `state_dict` checkpoints direct strict-load into
`compressai.models.tinylic.TinyLIC(N=128, M=320)`: `prepare` verifies raw
provenance, updates CDF state, and writes standard artifacts; it has no
converter. The private `lic-tinylic` UV group contains only `ninja` for lazy
compilation of the packaged author-compatible NATTEN CUDA sources. It does
not add `timm` or expose NATTEN through the public `compressai.layers` API.

| Label | Raw SHA-256 | Standard SHA-256 |
|---|---|---|
| mse-q1 | `733c0adb10ef26c9b090d11c18706f32946048b34ba812767e82e2d47687de56` | `81a2dc09aad5e973d540dd1cbba16dd2d6d580c8dd69412c14389ca0d850ef22` |
| mse-q2 | `10e1d4345def5c48b34f120cfd63b91ce48987ae3051fca3be3f6c418dc0a7f5` | `ff84bb900d1fe931ddd58908d456bdad1341d5982b94e1f0d8e85b4c9e19c4f2` |
| mse-q3 | `5a9f7ac25a80ddbf76afc9f11e843beb8d91fcbcb40585b42c5179e5c7abdde1` | `6a504670ffc52f2b944b9167a5a55f2f83562bb0b06c866c564c6922590f4e54` |
| mse-q4 | `8a909f40c8a8cac265c20d0467cef08e43d7cc84270f6d9af8f5c2e8a0e88475` | `41c9f39f6d599be4e58240205c146a1b9135cc9538a96cedfd58bd886d600696` |
| mse-q5 | `3999085efe034feded7cf10c592b0cbdd034b4397b43df8b83255a493dd835b4` | `ef76f4da297430fae416a45232261b826590698c6ad07fd7df458a1f94b30cb3` |
| mse-q6 | `5d6bd8b91a7ea49d62118a93ada90f60b406b3dd43ae9b2e76c16a8f441ec9fa` | `096d3aad689301e07b073b2895ffa27633563f33721030e94930cf9136fca8e4` |
| mse-q7 | `d81c3ee7dba64e7a90b941f85297c2d71aa89f0ffba00512489bd3547e00c5ab` | `c44a14e3ad35633fba2ae898d1a53151ceee69dac4ef43fe837d8ba5e5a7ea55` |
| mse-q8 | `6934af6554626698953b942672f5c8053ed3cec230dcb79c2c7a2570c57e22d1` | `5d01760ff38f1e0efcf329dbf2419bb14b6fff5bcd25158996e666ae2fabdd75` |

The first candidate used PyTorch `pixel_unshuffle` / `pixel_shuffle` for the
author's checkerboard helpers. That is not a harmless substitution: TinyLIC's
source `Space2Depth` orders channels as `(row_offset, column_offset, channel)`,
whereas PyTorch orders them as `(channel, row_offset, column_offset)`. Since
the following context stages split fixed channel ranges, this caused the
previous 25–51% estimated/actual gaps. The compatibility model now retains the
source reshape/permute order and its inverse. A q1 `kodim01.png` CUDA
author-source diagnostic then produced the same y rANS stream SHA-256
`f03edef1866f218cc56b804e24da625b1ebd5801ba6fa710a48f79a18041bb6f` and
the same `(y, z)` lengths `(8008, 616)` as the author probe (payload
`0.175455729` bpp). Source and target forward reconstruction/y-likelihood also
match in the controlled probe. Current and historical entropy-bottleneck CDF
tables differ, so no whole-curve or full-container byte-identity claim is made.

The finished CUDA standard-artifact batch result is
`results/tinylic-mse.json`, SHA-256
`9c3f645580cd7929b1ab1ee616293ba2a84b2c696cb18d957ad9beff21e40dd0`.
`compressai/evaluation/validation.py` accepted all
`8 × 2 × (24 + 41 + 100) = 2,640` Kodak / CLIC20-pro-val / Tecnick image-mode
records: file coverage and ordering are complete, every value is finite, every
artifact fresh strict-loads with its live hash, and every rate gap passes 3%.

| Label | Dataset | Images | Actual bpp | Estimate bpp | Gap | PSNR | MS-SSIM |
|---|---|---:|---:|---:|---:|---:|---:|
| mse-q1 | Kodak | 24 | 0.124230279 | 0.123706022 | 0.422004% | 29.126039 | 0.931129910 |
| mse-q1 | CLIC20-pro-val | 41 | 0.092951572 | 0.092573511 | 0.406729% | 31.038373 | 0.946660975 |
| mse-q1 | Tecnick | 100 | 0.103312222 | 0.102893274 | 0.405516% | 31.099090 | 0.955263475 |
| mse-q2 | Kodak | 24 | 0.202765571 | 0.201972086 | 0.391331% | 30.702260 | 0.953185566 |
| mse-q2 | CLIC20-pro-val | 41 | 0.149612109 | 0.149072100 | 0.360939% | 32.479397 | 0.962241355 |
| mse-q2 | Tecnick | 100 | 0.155208667 | 0.154677020 | 0.342537% | 32.563882 | 0.967295640 |
| mse-q3 | Kodak | 24 | 0.310255263 | 0.308895818 | 0.438170% | 32.371890 | 0.968724874 |
| mse-q3 | CLIC20-pro-val | 41 | 0.224479408 | 0.223502910 | 0.435006% | 33.977146 | 0.973046828 |
| mse-q3 | Tecnick | 100 | 0.220884444 | 0.219902277 | 0.444652% | 34.023500 | 0.975632591 |
| mse-q4 | Kodak | 24 | 0.461605496 | 0.459668959 | 0.419522% | 34.131795 | 0.979264369 |
| mse-q4 | CLIC20-pro-val | 41 | 0.332522712 | 0.331160097 | 0.409781% | 35.494391 | 0.980452285 |
| mse-q4 | Tecnick | 100 | 0.316359556 | 0.315112332 | 0.394243% | 35.524482 | 0.981756175 |
| mse-q5 | Kodak | 24 | 0.651153564 | 0.648442416 | 0.416361% | 35.821812 | 0.986004422 |
| mse-q5 | CLIC20-pro-val | 41 | 0.471344952 | 0.469252548 | 0.443922% | 36.936372 | 0.985650359 |
| mse-q5 | Tecnick | 100 | 0.440764000 | 0.438985419 | 0.403522% | 36.837202 | 0.986156937 |
| mse-q6 | Kodak | 24 | 0.903415256 | 0.900280581 | 0.346981% | 37.703528 | 0.990612944 |
| mse-q6 | CLIC20-pro-val | 41 | 0.671888481 | 0.669631440 | 0.335925% | 38.504769 | 0.989759617 |
| mse-q6 | Tecnick | 100 | 0.622880222 | 0.620968477 | 0.306920% | 38.373525 | 0.989770978 |
| mse-q7 | Kodak | 24 | 1.215474447 | 1.211248238 | 0.347700% | 39.555170 | 0.993589513 |
| mse-q7 | CLIC20-pro-val | 41 | 0.931681147 | 0.928234503 | 0.369938% | 40.110362 | 0.992796225 |
| mse-q7 | Tecnick | 100 | 0.875078222 | 0.872197568 | 0.329188% | 39.976665 | 0.992603709 |
| mse-q8 | Kodak | 24 | 1.616482205 | 1.611061814 | 0.335320% | 41.295123 | 0.995624793 |
| mse-q8 | CLIC20-pro-val | 41 | 1.289175204 | 1.284551300 | 0.358671% | 41.694922 | 0.994961432 |
| mse-q8 | Tecnick | 100 | 1.238392889 | 1.233692978 | 0.379517% | 41.533381 | 0.994862228 |

The author repository's bundled `Inference (ans)` arrays are a
protocol-qualified R-D reference. Across the 24 displayed points, the largest
absolute difference from the author's rounded curve is `0.000482205` actual
bpp, `0.005078` dB PSNR, and `0.000052285` MS-SSIM. The author does not state
the padding, dataset snapshot, or aggregation used for those arrays, so this
is curve-level evidence rather than an exact per-image equivalence claim.

Status: **integrated under the standard-artifact operational criterion**. Each
of the eight MSE labels completed its own full three-dataset actual+estimate
verdict; the fixed q1 source diagnostic is evidence only and is not inherited
by another rate point or by TinyLIC MS-SSIM.

## 2026-07-23 — TinyLIC MS-SSIM q1–q8

`conf/plan/tinylic-msssim.yaml` independently integrates TinyLIC's eight
MS-SSIM checkpoints (`TinyLIC(N=128, M=320)`) from author revision
[`b9081f7c4d18fc704babeb50f68c610ccff8791e`](https://github.com/lumingzzz/TinyLIC/tree/b9081f7c4d18fc704babeb50f68c610ccff8791e).
Each Apache-2.0 raw `state_dict` direct strict-loads and is CDF-updated into a
separate standard artifact; `prepare` has no converter. The isolated
`lic-tinylic` UV group contains only `ninja` to lazily compile the packaged
author-compatible NATTEN CUDA sources—no third-party Python attention package
is imported by the target model.

| Label | Raw SHA-256 | Standard SHA-256 |
|---|---|---|
| msssim-q1 | `c60dc8e388a5eb1e7438037f581b506880086b287a0ac1fce64b493961cfad8f` | `07deaec932d9a5ed63c83560f5414652144b43958883a87c8f040fd1b70f1ac9` |
| msssim-q2 | `68bd2bc52f4e3f0cdce9e5f8495b435d3c74b7f7f62e22e433f760fe7af44abe` | `bb59495b0958d33e1603e60b665a474a120823606be92976d9e44ec0431f4c8d` |
| msssim-q3 | `899b1a02164e8074d8622bbfc89711868c4e2258429a4e4707f8553371df611f` | `0038c568c7254478f519dabdb0a49874abc055b8bec1f51955cdc36b8e54a1a9` |
| msssim-q4 | `bea525ad9829e71643d57b9e759e31bd0d358042f538a42b8441f392211728f9` | `16d2ba3523e07b7ee279b1fedb6e3f4096a26df5c27c92ca17c8b2eada936cbe` |
| msssim-q5 | `bfce9bd7ad436a133f56f6dfb390faaecdcabe2ff2c1f160dd9560f613bdd396` | `af03bb9590d6a2f39189b3692bcd730daa2a08630a3f13fd721fc980f4222f93` |
| msssim-q6 | `4717f0bd1be71ec1c13791e99c5e49355cfe4ae2994dafe5045b6f3d2fe941c6` | `25a50761e773863f2d2b1eb31eb15a69c57c7f99eec4aace1b07fdcffa731557` |
| msssim-q7 | `90fed6b2ee46ff1fab8c6c245334b4d39e3207818344faaf28c7ae4e2a97d440` | `e622c098b1223ba134e5308f98a9536ae527c4bb27671680d33957bfc5d97e95` |
| msssim-q8 | `299981c1c31bb92d23c91d5a8bb7b5047b0f58d507e199ce9d46a67238dbdc0e` | `dd17fe96dafd06dee8ef7aca9a607ffb4143bf8a1b3baffe0a37d8085f5ce5a9` |

The first full result is deliberately rejected: although its rate gaps passed,
portrait Kodak actual reconstructions were corrupted. The pinned author source
reproduces the same current-CUDA-stack failure. Repeated hyper-synthesis on a
portrait latent can choose a different Gaussian CDF index after two
`ConvTranspose2d` stages, desynchronising rANS. The target's actual-coding path
therefore evaluates only those two deconvolutions as algebraically equivalent
zero-insert + flipped-weight `F.conv2d`; ordinary `forward()`, raw/standard
checkpoint layout, and all cuDNN settings remain unchanged. The opt-in CUDA
portrait regression requires actual and ordinary-forward q1 `kodim04` PSNR to
agree within 0.05 dB.

The corrected CUDA batch result is `results/tinylic-msssim.json`, SHA-256
`13d84b6c24455caf48cdad28f4a94456aac57ccc12eb93a0e9cf98c49d919447`.
`compressai/evaluation/validation.py` accepted all
`8 × 2 × (24 + 41 + 100) = 2,640` Kodak / CLIC20-pro-val / Tecnick
actual+estimate records: file coverage/order is complete, every value is
finite, all eight live artifacts fresh strict-load with their recorded hashes,
and all 24 independent aggregate rate gaps pass 3%.

| Label | Dataset | Images | Actual bpp | Estimate bpp | Gap | PSNR | MS-SSIM |
|---|---|---:|---:|---:|---:|---:|---:|
| msssim-q1 | Kodak | 24 | 0.110839844 | 0.110054394 | 0.708634796% | 25.780584 | 0.952763426 |
| msssim-q1 | CLIC20-pro-val | 41 | 0.090361538 | 0.089783073 | 0.640166486% | 28.855940 | 0.962146192 |
| msssim-q1 | Tecnick | 100 | 0.089774667 | 0.089185602 | 0.656158841% | 28.378400 | 0.965848131 |
| msssim-q2 | Kodak | 24 | 0.171518962 | 0.170483396 | 0.603761713% | 26.750117 | 0.968085820 |
| msssim-q2 | CLIC20-pro-val | 41 | 0.137567009 | 0.136822920 | 0.540891959% | 30.159119 | 0.972730501 |
| msssim-q2 | Tecnick | 100 | 0.132120667 | 0.131451731 | 0.506306369% | 29.601908 | 0.975136852 |
| msssim-q3 | Kodak | 24 | 0.243801541 | 0.242545384 | 0.515237227% | 27.728985 | 0.977976476 |
| msssim-q3 | CLIC20-pro-val | 41 | 0.196759425 | 0.195806049 | 0.484539088% | 31.256764 | 0.979906845 |
| msssim-q3 | Tecnick | 100 | 0.189620444 | 0.188774613 | 0.446065327% | 30.876888 | 0.981914119 |
| msssim-q4 | Kodak | 24 | 0.335862901 | 0.334491641 | 0.408279904% | 28.696209 | 0.984721820 |
| msssim-q4 | CLIC20-pro-val | 41 | 0.275885524 | 0.274902403 | 0.356351049% | 32.217585 | 0.985103119 |
| msssim-q4 | Tecnick | 100 | 0.268726889 | 0.267805340 | 0.342931239% | 31.977294 | 0.986970543 |
| msssim-q5 | Kodak | 24 | 0.464840359 | 0.462910389 | 0.415189928% | 29.601290 | 0.989269979 |
| msssim-q5 | CLIC20-pro-val | 41 | 0.388927127 | 0.387315039 | 0.414496162% | 33.078543 | 0.989130746 |
| msssim-q5 | Tecnick | 100 | 0.383050889 | 0.381515176 | 0.400916150% | 32.794896 | 0.990715582 |
| msssim-q6 | Kodak | 24 | 0.637915717 | 0.634852761 | 0.480150583% | 30.583029 | 0.992560652 |
| msssim-q6 | CLIC20-pro-val | 41 | 0.540508644 | 0.537924912 | 0.478018481% | 34.325646 | 0.991768937 |
| msssim-q6 | Tecnick | 100 | 0.539481778 | 0.536809198 | 0.495397620% | 34.171736 | 0.993290145 |
| msssim-q7 | Kodak | 24 | 0.866678874 | 0.862818094 | 0.445468321% | 31.866457 | 0.994934397 |
| msssim-q7 | CLIC20-pro-val | 41 | 0.759353633 | 0.755696734 | 0.481580484% | 35.706228 | 0.994276089 |
| msssim-q7 | Tecnick | 100 | 0.750924222 | 0.747172687 | 0.499589111% | 35.517649 | 0.995417558 |
| msssim-q8 | Kodak | 24 | 1.180443658 | 1.175403340 | 0.426985044% | 33.299225 | 0.996676527 |
| msssim-q8 | CLIC20-pro-val | 41 | 1.069526432 | 1.064848272 | 0.437404812% | 37.295094 | 0.996169451 |
| msssim-q8 | Tecnick | 100 | 1.042683556 | 1.037844585 | 0.464088159% | 37.226403 | 0.996981968 |

The author `Inference (ans)` JSON is a rounded, protocol-qualified curve;
it does not fix the dataset snapshots, padding, or aggregation. Excluding its
q6 Tecnick bpp entry, the largest target-versus-author rounded differences are
`0.000518962` bpp, `0.009224590` dB, and `0.000048131` MS-SSIM. That q6
Tecnick entry reports `0.639` bpp while the complete target batch is
`0.539481778` bpp with matching MS-SSIM (`0.993290145` versus `0.9933`); it is
retained as an explicit author-reference/protocol anomaly rather than silently
claimed as an equivalent rate point.

Status: **integrated under the standard-artifact operational criterion**. This
is a separate MS-SSIM card: its corrected batch and author-source stability
diagnostic do not inherit the TinyLIC MSE verdict, and the MSE verdict does not
substitute for it.

## 2026-07-23 — QVRF Cheng2020 discrete MSE q0–q7

`conf/plan/qvrf-cheng2020-discrete-mse.yaml` integrates the eight discrete
rates in QRAF / QVRF's released `Cheng2020VR.pth.tar` checkpoint. The
tensor-only 313-key raw `OrderedDict` direct strict-loads into the small
`compressai.models.qvrf.QVRF` compatibility subclass; it retains the released
eight-entry `Gain` parameter and QRAF's stage-3 scaled Cheng2020 context/rANS
schedule without a converter. The target has no third-party numerical runtime
dependency and exposes the model through `compressai.models`. Continuous
`factor` inference is deliberately a different protocol/card.

| Field | Value |
|---|---|
| Raw checkpoint | `weights/raw/qvrf/Cheng2020VR.pth.tar`, SHA-256 `776123f38dd6142cc6302f426fb5dec1e5e2f04aefa6074fede4ffcbeb17d9d5` |
| Standard artifact | `weights/qvrf/cheng2020-discrete-mse.caext.pth`, SHA-256 `812cf98ac0ef9d4430c240b2fedcb24160c21af6213f22036193333c675ada1a` |
| Result artifact | ignored `results/qvrf-cheng2020-discrete-mse.json`, SHA-256 `3a7ed9ab98e2b84fc77b99366ac1643e7a70fae96d773ca890d00f646b8955fb` |
| Author reference | fixed `bytedance/QRAF` `7d8da1f7c39a193b26532e39790051b627186cd1`, `RDresults/Kodak/Cheng2020+QVRF.txt` discrete `Inference (ans)` array |
| Protocol | CUDA transforms/context/reconstruction; ordinary CPU rANS boundary; symmetric constant padding to 64; float RGB metrics; original-pixel payload bpp; per-image macro averages |

The completed standard-artifact batch contains
`8 × 2 × (24 Kodak + 41 CLIC20-pro-val + 100 Tecnick) = 2,640` records.
The validator verified actual/estimate coverage and ordering, finite metrics,
fresh strict-load of the live artifact, and the default 3% rate gate for every
label/dataset.

| Dataset | Labels | Images / label | Actual bpp range | Estimate bpp range | Gap range | PSNR range |
|---|---:|---:|---:|---:|---:|---:|
| Kodak | 8 | 24 | 0.154364692–1.292154948 | 0.154366411–1.285880764 | 0.001113526%–0.503582282% | 29.438358–38.762596 |
| CLIC20-pro-val | 8 | 41 | 0.112733826–0.950007250 | 0.112984084–0.945304849 | 0.197498112%–0.507158658% | 31.194036–39.232863 |
| Tecnick | 8 | 100 | 0.118868222–0.927769778 | 0.119212550–0.922177050 | 0.139188818%–0.602814185% | 31.235873–39.441848 |

The repository's author Kodak array is useful curve evidence but not a
source-equivalence gate. Its legacy code uses CompressAI 1.1.5,
`update(force=True)`, a global cuDNN deterministic setting, and right/bottom
actual-code padding, whereas this card preserves the released CDF export and
uses the repository-standard CUDA/no-backend-flag symmetric protocol. Across
its eight Kodak points, the largest absolute target-versus-author differences
are `0.056694879` bpp (q7), `0.216123783` dB PSNR (q6), and `0.001273794`
MS-SSIM (q1). This is protocol-qualified curve agreement, not a byte/tensor
equivalence claim; an optional author-source rerun remains isolated from the
target runtime.

Status: **integrated under the standard-artifact operational criterion**. All
eight discrete labels completed their own full three-dataset verdict; no result
is inherited by QVRF continuous-factor inference or another objective.

## 2026-07-21 — QARV qarv/qarv-base MSE / PSNR variable-rate curve

conf/plan/qarv-base-mse.yaml integrates the single released
qarv_base-2022-dec-12.pt QARV MSE checkpoint as one 16-lambda curve. The
card direct strict-loads payload["model"] and writes one CDF-updated standard
artifact; there is no checkpoint converter. Each label selects only its
non-state lambda embedding at runtime, so the raw release and artifact identity
remain shared without merging a different objective or architecture variant.

| Field | Value |
|---|---|
| Raw checkpoint | weights/raw/qarv/qarv_base-2022-dec-12.pt, SHA-256 534f9be95148231075d91e6f9f62f0c33ac1f5911bd369af246fa596610c0817 |
| Standard artifact | weights/qarv/qarv-base.caext.pth, SHA-256 3c3be18f44875ece333d52e592e7de2860b9a72f6cfafd74dae6791499fa1507 |
| Result artifact | ignored results/qarv-base-mse.json, SHA-256 4245a98766537e118f5d8a63d5d04e22bf0fe9e2c1b092fe1ab32326c6b7c5ad |
| Author reference | fixed viper-purdue/qarv-release dc058e5ff6beeede0e68a718185406aa5be4f8b5; its bundled Kodak / tecnick-rgb-1200 file-bpp + float-RGB-PSNR JSON arrays |
| Runtime | base eval group for target inference; isolated lic-qarv / timm only for the one-time author-source diagnostic |
| Protocol | CUDA network path; trailing edge-replication to 64; float RGB metrics; author file-container bytes, including original-size outer header, per original pixel; normal CompressAI rANS CPU boundary |

The finished standard-artifact batch contains all
16 × 2 × (24 Kodak + 41 CLIC20-pro-val + 100 Tecnick) = 5,280 records.
The validator verified matching actual/estimate file sets, fresh artifact hash,
and finite per-image plus aggregate values for every label/dataset.

| Dataset | Labels | Images / label | Actual bpp range | Estimate bpp range | Gap range | PSNR range |
|---|---:|---:|---:|---:|---:|---:|
| Kodak | 16 | 24 | 0.208211263–2.210354275 | 0.206442068–2.205532351 | 0.210375%–0.849712% | 30.323611–44.370282 |
| CLIC20-pro-val | 16 | 41 | 0.148233647–1.851681436 | 0.147919734–1.848904919 | 0.117189%–0.211769% | 31.909625–44.428560 |
| Tecnick | 16 | 100 | 0.155250000–1.776913556 | 0.154931099–1.774878918 | 0.087847%–0.205411% | 32.107276–44.212754 |

All 48 data-set aggregate rate gaps pass the ordinary 3% gate; no acceptance
override is involved. Against the author curves with matching dataset names,
the maximum absolute differences are 0.000128851997 actual bpp and
0.001678580127 dB on Kodak, and 0.000048222222 actual bpp and
0.000852043626 dB on Tecnick. The target uses CLIC20-pro-val whereas the
author JSON uses CLIC 2022 test, so those CLIC numbers are intentionally not
claimed as a like-for-like curve comparison.

For the diagnostic only, fixed CUDA Kodak/kodim04.png at lambda 16 matches
the author source in forward reconstruction, all likelihood tensors, complete
5,579-byte file container, and decoded reconstruction exactly. It supports the
implementation fidelity of that point but is not inherited as the full-curve
verdict.

Status: **integrated under the standard-artifact operational criterion**. The
file-container path is a QARV card protocol, not a change to ordinary
CompressAI payload accounting.

## 2026-07-21 — MSINN-VRLIC msinn-vrlic/anchor8-mse MSE / PSNR curve

`conf/plan/msinn-vrlic-anchor8-mse.yaml` integrates the official anchor8
checkpoint as one MSE q0–q7 variable-rate curve. The raw state direct
strict-loads into `compressai.models.msinn.MSINN` without a converter; one
CDF-updated standard artifact is shared by all labels and `qp_index` is a
non-state runtime setting. The model is a `CompressionModel`, uses native
CompressAI residual blocks, Gaussian conditional, CDF table generation and
rANS, and keeps only the source-specific invertible / checkerboard / post-net
logic model-local.

| Field | Value |
|---|---|
| Raw checkpoint | `weights/raw/msinn/msinn_anchor8.pth.tar`, SHA-256 `b0033cc33b4001fd696835621abf189617195ad6ca121386ff89e03ed4b3c5f4` |
| Standard artifact | `weights/msinn/anchor8-mse.caext.pth`, SHA-256 `96da5214aa9637cef6aefe71cfa47b8bb6df44eea59286662bc427325998ca65` |
| Result artifact | ignored `results/msinn-vrlic-anchor8-mse.json`, SHA-256 `fb06afc894bad1ae59c4dea39e2a47e74f5286c167fdb44b87513c58f752e8bd` |
| Author code | fixed hytu99/MSINN-VRLIC `ed78e3968748f9c444df0b2790f19ffe97a3d9c2`; the fixed checkout contains no LICENSE/COPYING/NOTICE file, so provenance is retained without vendoring it |
| Runtime | no card-local UV group or third-party compute library; CUDA network/context/reconstruction with normal CPU rANS boundary |
| Protocol | symmetric constant padding to 64; rounded 8-bit RGB PSNR/MS-SSIM; one ordinary rANS payload stream per image, per original pixel |

The validator accepted all `8 × 2 × (24 Kodak + 41 CLIC20-pro-val + 100
Tecnick) = 2,640` records: actual and estimate file sets/order are complete,
every metric is finite, each standard artifact fresh strict-loads, and all
24 aggregate rate gaps are at or below 3%.

| Label | Dataset | Images | Actual bpp | Estimate bpp | Gap | PSNR | MS-SSIM |
|---|---|---:|---:|---:|---:|---:|---:|
| q0 | Kodak | 24 | 0.134077284 | 0.133716047 | 0.269424301% | 28.913342687 | 0.937308457990 |
| q0 | CLIC20-pro-val | 41 | 0.105039657 | 0.105958597 | 0.874849946% | 30.754044840 | 0.950730431371 |
| q0 | Tecnick | 100 | 0.115628889 | 0.117309952 | 1.453843839% | 30.727331020 | 0.957950499058 |
| q1 | Kodak | 24 | 0.200419108 | 0.199805980 | 0.305922825% | 30.460687143 | 0.955707172553 |
| q1 | CLIC20-pro-val | 41 | 0.153166652 | 0.154103498 | 0.611651773% | 32.209719628 | 0.963753442939 |
| q1 | Tecnick | 100 | 0.162054000 | 0.163732037 | 1.035480069% | 32.304067968 | 0.968626338840 |
| q2 | Kodak | 24 | 0.294216580 | 0.293273405 | 0.320571519% | 32.096966016 | 0.969049843649 |
| q2 | CLIC20-pro-val | 41 | 0.219739006 | 0.220679185 | 0.427861582% | 33.679684098 | 0.973127631153 |
| q2 | Tecnick | 100 | 0.224159556 | 0.225737066 | 0.703744445% | 33.826835959 | 0.976216147542 |
| q3 | Kodak | 24 | 0.428809272 | 0.427124485 | 0.392898863% | 33.877379874 | 0.978729481498 |
| q3 | CLIC20-pro-val | 41 | 0.315221502 | 0.315621435 | 0.126873852% | 35.223006071 | 0.980126173031 |
| q3 | Tecnick | 100 | 0.311485778 | 0.312587366 | 0.353655969% | 35.379221653 | 0.981936557889 |
| q4 | Kodak | 24 | 0.606333415 | 0.603809378 | 0.416278727% | 35.713675579 | 0.985359405478 |
| q4 | CLIC20-pro-val | 41 | 0.444819614 | 0.444812690 | 0.001556447% | 36.766838583 | 0.985222383243 |
| q4 | Tecnick | 100 | 0.429643111 | 0.430258052 | 0.143128291% | 36.892356741 | 0.986127923131 |
| q5 | Kodak | 24 | 0.835598416 | 0.831915734 | 0.440723944% | 37.568455651 | 0.989817967017 |
| q5 | CLIC20-pro-val | 41 | 0.619558537 | 0.618724644 | 0.134594790% | 38.309959722 | 0.989001881786 |
| q5 | Tecnick | 100 | 0.591056889 | 0.590740040 | 0.053607139% | 38.382770541 | 0.989277939200 |
| q6 | Kodak | 24 | 1.114559597 | 1.109642857 | 0.441137493% | 39.324554093 | 0.992738254368 |
| q6 | CLIC20-pro-val | 41 | 0.841205022 | 0.839486869 | 0.204249061% | 39.773123343 | 0.991697386998 |
| q6 | Tecnick | 100 | 0.801460889 | 0.800071466 | 0.173361292% | 39.797812788 | 0.991629407406 |
| q7 | Kodak | 24 | 1.448825412 | 1.442418120 | 0.442240437% | 40.933431956 | 0.994618249436 |
| q7 | CLIC20-pro-val | 41 | 1.113872251 | 1.110969893 | 0.260564762% | 41.117120486 | 0.993578470335 |
| q7 | Tecnick | 100 | 1.068060444 | 1.065329489 | 0.255692942% | 41.107630956 | 0.993374391198 |

The author `RD_data.md` uses the same anchor8 q0–q7 order and reports rounded
aggregate actual bpp / RGB PSNR for Kodak, CLIC Pro Valid 2020 and Tecnick.
The largest absolute target-versus-author differences are: Kodak
`0.000559597439` bpp / `0.005445906972` dB; nominal CLIC20 validation
`0.000441462558` bpp / `0.004044840175` dB; Tecnick `0.000485777778` bpp /
`0.004067967546` dB. The target `CLIC20-pro-val` name matches the author's
CLIC Pro Valid 2020 label, but file-snapshot identity is not independently
established, so that comparison remains protocol-qualified rather than a
per-image equivalence claim.

Status: **integrated under the standard-artifact operational criterion**.
No author-source equivalence probe was needed for the full curve; the complete
standard artifact, actual coding and three-dataset verdict independently cover
each q label.

## 2026-07-21 — AuxT TCM-small MSE λ=0.0018–0.0483

`conf/plan/auxt-tcm-small-mse.yaml` integrates the six official retrained
TCM-small+AuxT MSE checkpoints as one self-contained curve. The target reuses
the existing `TCMLegacy(use_auxt=True)` graph and shared AuxT WLS/iWLS helpers;
the dedicated converter only maps the author release's refactored namespace
and lets target `update(force=True)` regenerate its empty legacy CDF state and
static Haar buffers. The target network, wavelet layers, context analysis, and
reconstruction run on CUDA. Its `lic-auxt` UV group keeps `pytorch_wavelets`
and source-only `PyWavelets` / `timm` out of the base runtime; normal
CompressAI entropy coding retains its CPU boundary.

| Field | Value |
|---|---|
| Author code | qingshi9974/AuxT `11f9c9e2fb8d30840c8927fc36ac29efc2911f2d` (MIT) |
| Raw checkpoints | Six official Google Drive MSE releases, frozen in `weights/raw/auxt/`; each source SHA-256 is recorded in the self-contained plan |
| Standard artifacts | Six CDF-updated `weights/auxt/tcm-small-mse-*.caext.pth` artifacts, fresh strict-loaded by the batch |
| Result artifact | Ignored `results/auxt-tcm-small-mse.json`, SHA-256 `69c3dac0dde9019b4a0b63fc1f1e3e0c3e2aa6585e3b9803ef52905ed727e2d7` |
| Reference type | Official reorganized/retrained release protocol plus published-paper aggregate evidence; not a pointwise author-source rerun |
| Protocol boundary | Both paths use symmetric constant padding to 256, float RGB metrics, original-pixel bpp, and `z` plus sequential `y` coding. Target uses current TCM channel-group rANS stream packaging; the author README warns this retrained release may differ from the paper. |

`compressai.evaluation.validation.py` accepted all
`6 × 3 × 2 × (24 + 41 + 100) = 1,980` CUDA actual/estimate records: all
image sets are complete and identically ordered across modes, every per-image
and aggregate value is finite, and every live standard-artifact SHA-256
matches the card. The 18 independently computed estimated/actual gaps range
from `0.166633%` to `1.061118%`, so each passes the ordinary 3% gate without a
user override.

| Label | Dataset | Images | Actual bpp | Estimate bpp | Gap | PSNR | MS-SSIM |
|---|---|---:|---:|---:|---:|---:|---:|
| mse-l0018 | Kodak | 24 | 0.125267877 | 0.123938636 | 1.061118% | 29.239602 | 0.931511867 |
| mse-l0018 | CLIC20-pro-val | 41 | 0.095748958 | 0.095163629 | 0.611316% | 31.122471 | 0.947468938 |
| mse-l0018 | Tecnick | 100 | 0.105536444 | 0.104961479 | 0.544803% | 31.288911 | 0.955860547 |
| mse-l0035 | Kodak | 24 | 0.198137071 | 0.196816281 | 0.666604% | 30.841703 | 0.953738237 |
| mse-l0035 | CLIC20-pro-val | 41 | 0.147016703 | 0.146405253 | 0.415905% | 32.574194 | 0.962593528 |
| mse-l0035 | Tecnick | 100 | 0.153020444 | 0.152468211 | 0.360889% | 32.731568 | 0.967640423 |
| mse-l0067 | Kodak | 24 | 0.301157633 | 0.299590294 | 0.520438% | 32.494587 | 0.968751209 |
| mse-l0067 | CLIC20-pro-val | 41 | 0.218602602 | 0.217845566 | 0.346307% | 34.037403 | 0.973098218 |
| mse-l0067 | Tecnick | 100 | 0.218210889 | 0.217548542 | 0.303535% | 34.209574 | 0.975947024 |
| mse-l013 | Kodak | 24 | 0.445444743 | 0.443620495 | 0.409534% | 34.246190 | 0.979023322 |
| mse-l013 | CLIC20-pro-val | 41 | 0.320479817 | 0.319490386 | 0.308734% | 35.534623 | 0.980327577 |
| mse-l013 | Tecnick | 100 | 0.309468667 | 0.308641618 | 0.267248% | 35.652959 | 0.981867669 |
| mse-l025 | Kodak | 24 | 0.629876031 | 0.627518526 | 0.374281% | 36.044985 | 0.985898552 |
| mse-l025 | CLIC20-pro-val | 41 | 0.454914949 | 0.453489312 | 0.313385% | 37.042261 | 0.985605789 |
| mse-l025 | Tecnick | 100 | 0.430632667 | 0.429527181 | 0.256712% | 37.118203 | 0.986404468 |
| mse-l0483 | Kodak | 24 | 0.881445991 | 0.878529896 | 0.330831% | 37.870483 | 0.990447735 |
| mse-l0483 | CLIC20-pro-val | 41 | 0.648574093 | 0.646948911 | 0.250578% | 38.585143 | 0.989670681 |
| mse-l0483 | Tecnick | 100 | 0.608479333 | 0.607465405 | 0.166633% | 38.574746 | 0.989843452 |

The public README explicitly labels the checkpoints as reorganized/retrained
and links training logs, not a matching held-out Kodak / CLIC / Tecnick table.
The [ICLR 2025 paper](https://openreview.net/forum?id=U67J0QNtzo) provides
aggregate BD-rate evidence rather than a pointwise curve for these exact raw
files. Accordingly, this result is an operational standard-artifact verdict,
not a bit-exact author-source equivalence claim.

Status: **integrated under the standard-artifact operational criterion**. Each
label earned its own full three-dataset actual+estimate verdict; no verdict is
inherited by a different objective, release, or card.

## 2026-07-22 — Efficient-PIC efficient-pic/progressive-mse MSE / PSNR curve (integrated with user-accepted rate-boundary problem)

`conf/plan/efficient-pic-progressive-mse.yaml` expresses the public WACV 2025
checkpoint as one base-plus-15-prefix progressive MSE card. The raw checkpoint
direct strict-loads after a fixed `weights_only` allowlist for its harmless
`argparse.Namespace` envelope; no converter is used. The target reuses
CompressAI transforms, GDN, hyperprior, Gaussian conditional and rANS, while
keeping the old attention state layout in model-local PyTorch compatibility
blocks. There is no target runtime third-party compute dependency.

| Field | Value |
|---|---|
| Author code | EIDOSLAB/Efficient-PIC-with-Variance-Aware-Masking `030c416bdbb313422c04be907dd5687fab4052d9` (MIT) |
| Raw checkpoint | `weights/raw/efficient-pic/WACV2025/Model/_last.pth.tar`, SHA-256 `a957e1dd4e726ef3f04db816c274ca86d864e67d595a4dac7b4f6de1705d99ae` |
| Standard artifact | `weights/efficient-pic/efficient-pic-progressive-mse.caext.pth`, SHA-256 `6335d24338984764a8978df9ff2e959a1bc5384877170c113c5cb57d43bffb53` |
| Result artifact | ignored `results/efficient-pic-progressive-mse.json`, SHA-256 `bde662c70cb05c9904704431d2814a93715a63d6324056ac40e75127deabf7ed` |
| Runtime/protocol | CUDA network/context/reconstruction; normal CPU rANS boundary; symmetric constant padding to 64; float RGB metrics; payload is z + ten base slice streams + each selected residual prefix stream, per original pixel |
| Reference | Author source q001/q10 CUDA reconstruction diagnostics; q001 payload matches exactly. Author q10 direct-quality coding uses one residual transport, whereas this card preserves 15 independently decodable progressive prefixes, so q10 payload byte identity is not asserted. |

The batch contains all `16 × 3 × 2 × (24 + 41 + 100) = 5,280` records. Its
default validator stopped at the ordinary 3% rate gate. A read-only in-memory
recheck with that gate deliberately disabled verified the same artifact hash,
complete actual/estimate file sets and ordering, and finite per-image plus
aggregate values for every label/dataset; it did not modify the result JSON.

| Dataset | Labels | Images / label | Actual bpp range | Estimate bpp range | Gap range | PSNR range |
|---|---:|---:|---:|---:|---:|---:|
| Kodak | 16 | 24 | 0.187842475–0.642432319 | 0.185080599–0.617797735 | 1.470314818%–4.189428158% | 30.137119–35.082079 |
| CLIC20-pro-val | 16 | 41 | 0.140448720–0.452177061 | 0.139190609–0.443211476 | 0.895779458%–1.982759688% | 31.914813–36.196611 |
| Tecnick | 16 | 100 | 0.151472444–0.431803778 | 0.150932365–0.423825264 | 0.356553146%–1.847717540% | 32.108606–36.281284 |

The 13 exact gate issues are all Kodak averages: q01 `3.084752201744%`, q025
`3.219791748335%`, q05 `3.166911829189%`, q06 `3.391384778582%`, q07
`3.612618123664%`, q08 `3.817978864866%`, q09 `4.008886564844%`, q1
`4.189428157966%`, q2 `3.608174983052%`, q3 `3.503035179880%`, q4
`3.568616667782%`, q45 `3.750157206117%`, and q10 `3.834580371662%`.
The increasing overhead is consistent with the card's independently decodable
progressive-prefix transport; it is not a source-reconstruction mismatch, but
it exceeds the normal automatic acceptance rule.

On 2026-07-22, the user explicitly accepted these 13 above-default Kodak gaps
for this card. The card keeps the ordinary 3% default gate and records one
exact, card-local `rate_gap_acceptances` entry for each affected label. The raw
result's `rate_consistency.passed=false` values remain unchanged; the validator
reports them as `user-accepted-problem`, not ordinary passes.

Status: **integrated with a user-accepted known problem**. No acceptance or
verdict is inherited by another Efficient-PIC objective or transport protocol.

## 2026-07-22 — InvCompress `invcompress/mse-q1-q8` MSE / PSNR curve

`conf/plan/invcompress-mse.yaml` is one self-contained card for the official
q1–q8 MSE release. `multi_run` records the official N=128 q1–q4 / N=192 q5–q8
model override, rather than splitting a single architecture/objective/protocol
curve into eight cards. Each raw state dict direct strict-loads into the
minimal `InvCompress` compatibility model, so `prepare` uses no converter and
retains the author-updated entropy CDF tables.

| Field | Value |
|---|---|
| Author code | `xyq7/InvCompress` `cc68eac111a2c13579bf88871508e52de75c1950` (Apache-2.0) |
| Raw release | Google Drive `experiments.zip`, SHA-256 `1511ac9943feb70116872e6729d65120065f6930706d68f8607190bb5d86e99b`; eight official q1–q8 MSE states |
| Standard artifacts | Eight fresh strict-load artifacts under `weights/invcompress/`; hashes are recorded in the self-contained card |
| Result artifact | ignored `results/invcompress-mse.json`, SHA-256 `d96bbd96a0869b21f2e40c67189499480de47af8584210ce53ecc2ea82db2f46` |
| Runtime/protocol | CUDA network/context/reconstruction; normal CPU entropy-coder boundary; symmetric constant padding to 64; original-pixel denominator; float RGB metrics; two ordinary `y` / `z` rANS streams |
| Reference | The pinned author tree tracks `results/kodak_mse.json`, `clic_mse.json` and `tecnick_mse.json` from its old-CompressAI evaluator. These aggregate arrays are compared as same-protocol operational reference, not a fresh raw-source or byte-stream claim. |

`compressai.evaluation.validation.py` accepted all
`8 × 3 × 2 × (24 + 41 + 100) = 2,640` CUDA actual/estimate records: every
artifact hash matched, all required files were present in both modes and every
per-image/aggregate value was finite. All 24 independently computed
estimated/actual gaps pass the ordinary 3% gate without a user override.

| Dataset | Labels | Images / label | Actual bpp range | Estimate bpp range | Gap range | PSNR range |
|---|---:|---:|---:|---:|---:|---:|
| Kodak | 8 | 24 | 0.098364936–1.061150445 | 0.098118741–1.057337772 | 0.250286885%–1.290427577% | 27.897130–38.471994 |
| CLIC20-pro-val | 8 | 41 | 0.072047079–0.776072508 | 0.071433844–0.773233079 | 0.365871604%–1.407548919% | 29.593524–38.982101 |
| Tecnick | 8 | 100 | 0.082836889–0.741234444 | 0.083059774–0.738688335 | 0.269064824%–1.166419233% | 29.737620–39.050249 |

Against the author repository's tracked aggregate arrays, all 24 actual
dataset/label pairs are close: maximum absolute deltas are
`0.000213623047` bpp, `0.002827371756` dB PSNR and `0.000050564607` MS-SSIM.
The reference uses the same published q1–q8 checkpoint release and stated
padding/metric/two-stream protocol, but remains aggregate result evidence;
this card does not claim a fresh source rerun or bit-exact streams.

Status: **integrated under the standard-artifact operational criterion**. Each
label completed its own three-dataset actual+estimate verdict; this MSE curve
does not establish an MS-SSIM curve or any other release.

## 2026-07-22 — DPICT `dpict-mse-progressive/cvpr2022-mse-progressive` MSE / PSNR curve (protocol/interface correction running)

`conf/plan/dpict-mse-progressive.yaml` keeps one self-contained MSE card for
the 163 q05-to-q00 trit-plane prefixes common to all images. It preserves the
source's dynamic 163/164-depth coding state: source-only q06 remains in the
cumulative payload and decoder state when present, but no fabricated q06 record
is emitted for the eight images that do not have it.

| Field | Value |
|---|---|
| Author code | `jaehanlee-mcl/DPICT` `8fc9cc5bd981c7d57f37d18315a1ba6ae64615d7` |
| Raw checkpoints | official main / post2 / post3; SHA-256 and minimal namespace-only converter are recorded in the work-point record |
| Standard artifact | `weights/dpict/dpict-mse-progressive.caext.pth`, SHA-256 `b666032eb238e45d6e29410636b6d68f99d1e5b72fa2412ac30c31a0f5f85b01` |
| Result artifact | Historical header-count result: ignored `results/dpict-mse-progressive.json`, archived at `/tmp/dpict-mse-progressive-with-shape-header.json`, SHA-256 `3d6869642c30afc1807858dd7965f86291c7ebf61e9645ee7f6ae250681fdf33`; a fresh standard-interface result is pending. The ideal-rate baseline remains at `/tmp/dpict-mse-progressive-pre-rans-estimator.json`, SHA-256 `862a50d3950d84207b7808280ab4538e37bcc9976454ef35510b1b012a59ee51`. |
| Runtime/protocol | CUDA analysis/dynamic CDF/reconstruction; normal CPU rANS boundary; symmetric constant padding to 64; original-pixel denominator; standard `compress()` returns `[cumulative y ANS fragments, z ANS strings]` and generic evaluation recursively counts only that `strings` tree. |
| Reference boundary | Target y streams are byte-identical to the author `codec_DPICT.py` for the same CUDA latent/parameters. The author repository's checked-in Kodak aggregate CSV is an aligned but not bit-exact/full-card reference. Neither diagnostic is a whole-card source-equivalence claim. |

**Current correction.** The prior `9c8020f` result is historical evidence, not
the current verdict. It incorrectly retained the author's 8-byte `z_shape`
file header in the research-standard bpp and its DPICT-specific evaluator used
a common-prefix index to count a 164-prefix source payload while decoding the
next source prefix. The replacement has no DPICT branch in `eval_v3`:
`point.runtime` selects a normal `compress()` / `decompress()` point, generic
`count_payload_bytes(encoded["strings"])` counts all real z and y rANS bytes,
and the model internally maps the optional source-only q06 prefix. `shape`,
Python list grouping/order, point labels, padded/original dimensions, and any
future container framing are syntax rather than current research payload.

| DPICT object | Standard research bpp | Reason |
|---|---|---|
| entropy-bottleneck `z_strings` | count | Actual ANS entropy segment. |
| each selected cumulative y fragment | count | Actual independently flushed rANS entropy segment, including terminal-state and renormalization words. |
| `z_shape` | exclude | Equivalent to normal CompressAI `shape`: decoder/container syntax, not a returned entropy string. |
| Python nesting/order of y strings and point/postprocess label | exclude | Out-of-band selection and grouping syntax under the fixed card profile. |
| original dimensions, padding/crop and future file framing | exclude | Required by a deployable container, but not part of this repository's research-standard payload protocol. |
| quantized CDF tables | exclude | Fixed model/profile state; finite CDF affects code length but is not transmitted metadata. |

The fresh full batch is pending. Its estimate is the author's continuous-PMF
likelihood for z and every selected trit-plane fragment; its actual rate is
the byte count of the ordinary returned `strings` tree. A pure-Python finite
CDF/rANS simulation remains an internal diagnostic: it must equal the emitted
entropy bytes fragment by fragment, but it must **not** be substituted for the
independent likelihood estimate in the estimated-versus-actual gap.

The prior `0.0%` table was tautological: the generic evaluator received an
`estimated_bits` scalar that had been populated from that same finite-CDF/rANS
simulation. It established that the simulator and emitted strings agreed, not
that the model likelihood predicted the coded rate. The historical continuous
PMF batch gives only a rough diagnostic range because it also predates the
source-prefix payload-index correction: its aggregate label gaps ranged from
1.369100% to 13.022089% on Kodak, 0.463500% to 3.870710% on CLIC20-pro-val,
and 0.447978% to 3.000336% on Tecnick. Those values are not a replacement
verdict; the corrected full card will report its own finite per-label results.

The corrected ordinary-interface `q03_001` control completed all three full
datasets (`2 × (24 + 41 + 100) = 330` actual/estimate image records, all
finite); its diagnostic artifact is
`/tmp/dpict-independent-q03-full.json` (SHA-256
`385108cf3bfc8dbdcee2cb6db4299cce36735290352484b72be4e0a0928abce4`).
It uses the continuous PMF estimate above and actual bytes from only the
returned `strings` tree:

| Dataset | Actual bpp | Continuous-PMF estimate bpp | Gap | Default gate |
|---|---:|---:|---:|---|
| Kodak | 0.031436496 | 0.028489943 | 9.373032% | fail — not accepted |
| CLIC20-pro-val | 0.026299841 | 0.025529854 | 2.927724% | pass |
| Tecnick | 0.030945333 | 0.030259238 | 2.217122% | pass |

This control identifies a documented **research-prototype estimate limitation**,
not a new actual-payload bug. On Kodak, actual minus continuous estimate is 144.828973 bytes/image on
average (130.395595–158.671791). `q03_001` selects the first 20 common
trit-plane fragments (or 21 when source-only q06 is present), plus one z rANS
stream. Every `BufferedRansEncoder.flush()` emits a mandatory 64-bit terminal
state, yet `estimated_bits` contains only `-log2(p)` terms. On `kodim01`, y
continuous PMF is 992.820126 bytes, quantized-CDF cross entropy is 992.995434
(only +0.175308), and actual y rANS bytes are 1,140.000000 (+147.004566);
z adds +5.629639 bytes. Thus CDF quantization is not the source of the 9.37%
gap: omitting the 21/22 stream-terminal payload terms is.

One future codec-aware estimator could add `64 × (selected_y_stream_count +
z_stream_count)` bits derived from the known progressive stream grammar to the
continuous PMF likelihood. It would not inspect byte lengths or run the exact
rANS simulator; retrospectively it gives q03 gaps of 1.952607% / 0.762285% /
0.941136% for Kodak / CLIC20-pro-val / Tecnick. Per the current research-
prototype decision, this is deliberately **not implemented**: the model,
actual strings protocol, and generic evaluator retain the continuous-PMF
estimate, and the card records the resulting rate-gap phenomenon.

For a separate author-result reference, the first 88 sequential entries in
the checked-in `DPICT_kodak_PSNR.csv` align with the corresponding target
common-prefix curve entries to a maximum absolute difference of
`0.021687825410` bpp and `0.091932336658` dB (means
`0.009850550224` bpp and `0.009936017762` dB). This CSV is an author aggregate
under its own dynamic-prefix layout, not a source rerun or a full three-dataset
equivalence claim.

Status: **protocol/interface correction running**. The preceding integrated
zero-gap statements describe the superseded specialized evaluator result and
do not establish the standard-interface verdict. This MSE curve does not
establish an MS-SSIM or other-objective card.

## 2026-07-23 — EVC LL `evc-ll/mse-r0-r3` MSE / PSNR curve

| Field | Value |
|---|---|
| Plan | `conf/plan/evc-ll-mse.yaml` |
| Target model | `compressai.models.evc.EVC(N=192, anchor_num=4)`; one shared four-anchor standard artifact |
| Raw checkpoint | Official Microsoft `EVC_LL.pth.tar`, SHA-256 `3af7246474bdb3b5adf294bad2222c727ebae9324d19f483ead9c95a73b920a1` |
| Standard checkpoint | `weights/evc/evc-ll-mse-r0-r3.caext.pth`, SHA-256 `a072d36e48d804551da04655ae24705d5453add26c7b96d62d44e29c7e08f80b` |
| Result artifact | Ignored `results/evc-ll-mse-r0-r3.json`, SHA-256 `92906ed7200c7ca1e385e9f5f246752ae68cea2271105d8688a258e429b093da`, 1,320 actual/estimate records |
| Author code | Microsoft/DCVC `75d9d1a8fe801015d630db8e484682afeb0eee60`, MIT |
| Runtime / protocol | CUDA neural analysis, hyperprior, dual-prior and reconstruction; native CompressAI buffered rANS consumes CPU-side CDF/index lists. One standard payload string contains z, then the two EVC checkerboard y schedules; `[height, width]` and anchor index are syntax, and the author optional 14-byte `.bin` container header is excluded. Trailing zero padding to 64, original-pixel denominator, RGB float metrics and per-image macro average. |
| Reference type | Published Microsoft Kodak four-anchor curve plus fixed-input `author-source-rerun` forward diagnostic. The latter is exact for r0 `x_hat` and estimated bits; author C++ stream identity is not claimed. |

| Label | Dataset | Images | Actual payload bpp | Estimate bpp | Gap | PSNR | MS-SSIM | Rate verdict |
|---|---|---:|---:|---:|---:|---:|---:|---|
| r0 | Kodak | 24 | 0.329132080 | 0.328403668 | 0.221312917% | 32.475659979 | 0.969829425 | pass |
| r0 | CLIC20-pro-val | 41 | 0.239464867 | 0.239046288 | 0.174797844% | 33.996268141 | 0.973718559 | pass |
| r0 | Tecnick | 100 | 0.239536444 | 0.239031051 | 0.210988281% | 34.087436842 | 0.976595743 | pass |
| r1 | Kodak | 24 | 0.501841227 | 0.500902049 | 0.187146436% | 34.473340032 | 0.981175564 | pass |
| r1 | CLIC20-pro-val | 41 | 0.360566525 | 0.360013669 | 0.153329767% | 35.677155626 | 0.981887495 | pass |
| r1 | Tecnick | 100 | 0.349701778 | 0.349001919 | 0.200130299% | 35.742218587 | 0.983268566 | pass |
| r2 | Kodak | 24 | 0.733313666 | 0.731965431 | 0.183855232% | 36.419836089 | 0.988212104 | pass |
| r2 | CLIC20-pro-val | 41 | 0.533287243 | 0.532428234 | 0.161078162% | 37.300485636 | 0.987670691 | pass |
| r2 | Tecnick | 100 | 0.505520667 | 0.504473569 | 0.207132609% | 37.329245357 | 0.987940942 | pass |
| r3 | Kodak | 24 | 0.983439128 | 0.981468924 | 0.200338113% | 37.863852780 | 0.991810508 | pass |
| r3 | CLIC20-pro-val | 41 | 0.721470267 | 0.720261086 | 0.167599557% | 38.467531686 | 0.990783398 | pass |
| r3 | Tecnick | 100 | 0.683185778 | 0.681582603 | 0.234661587% | 38.505636234 | 0.990600811 | pass |

Microsoft's published Kodak `(bpp, PSNR)` values for r0–r3 are
`(0.328361083, 32.475358630)`, `(0.500810833, 34.475087710)`,
`(0.731926708, 36.418450000)`, and `(0.981324417, 37.864585870)`.
The target estimate bpp deltas are `+0.000042585`, `+0.000091216`,
`+0.000038723`, and `+0.000144507`; actual-payload bpp deltas are
`+0.000770997`, `+0.001030394`, `+0.001386958`, and `+0.002114711`.
PSNR deltas are `+0.000301349`, `-0.001747678`, `+0.001386089`, and
`-0.000733090` dB. The published array does not specify whether its displayed
rate is continuous or `.bin` containerized, so this is protocol-qualified
aggregate evidence rather than a source-stream identity claim.

Status: **integrated under the standard-artifact operational criterion**.
All four labels independently completed CUDA actual+estimate Kodak →
CLIC20-pro-val → Tecnick coverage with finite records and 0.153329767%–
0.234661587% dataset-average rate gaps. This MSE/PSNR curve does not establish
other EVC architectures, scalable models or a separate MS-SSIM card.

## 2026-07-25 — DeepHQ `deephq/phase3-progressive-mse` MSE / PSNR curve

`conf/plan/deephq-phase3-progressive-mse.yaml` is one self-contained card for
the released phase-3 checkpoint and its eight cumulative progressive levels
`q0`–`q7`. The tensor-only raw `state_dict` strict-loads directly, so prepare
materializes one CDF-updated standard artifact without a converter. This is an
MSE / PSNR card only; the source's 23-partition continuous mode is a separate
protocol and is not included.

| Field | Value |
|---|---|
| Plan / target model | `conf/plan/deephq-phase3-progressive-mse.yaml`; `compressai.models.deephq.DeepHQ(N=128, M=320)` |
| Author code | `JooyoungLeeETRI/DeepHQ` `f90a08946ec7c857eef9873bdedbfcdfcbc6f7f4`; DeepHQ hierarchical-quantizer extension is research/non-commercial and patent-protected (notice retained in `licenses/DeepHQ-LICENSE`) |
| Raw checkpoint | `weights/raw/deephq/checkpoint_latest.pth.tar`, SHA-256 `101060665a5c8156a7d89db7401ed403ca325bc6d1ac6b2adb4ba073d69799a2` |
| Standard artifact | `weights/deephq/deephq-phase3-progressive-mse.caext.pth`, SHA-256 `e5a5c2dcb8b7bfdee7cd62d2b4c488d7083782a0ca769583e40cff7be7c1126a` |
| Result artifact | ignored `results/deephq-phase3-progressive-mse.json`, SHA-256 `aee7733442a262beaac40b06e1a36b6d2696ccaa5740cdaed7a13aaaf85b9358`, 2,640 actual/estimate records |
| Runtime / protocol | CUDA transforms, hierarchical boundary/CDF analysis and reconstruction; `torchac==0.9.3` is isolated in `lic-deephq` and uses its JIT CPU entropy boundary. RGB is symmetrically zero-padded to 128; payload is z strings plus the selected cumulative y float-CDF streams per original pixel. `shape={z,y,symbol_count}` is fixed-profile decoder syntax, not payload. |
| Reference boundary | A fixed CUDA author-source rerun with only source attention trailing pad/crop produced byte-identical z and q0–q7 y streams plus exact reconstruction before the final stability path. The final standard path intentionally does not claim byte identity: it uses an algebraically equivalent zero-insert-plus-`conv2d` importance-map evaluation in forward/compress/decompress to keep discrete masks synchronized without a cuDNN flag. |

`compressai.evaluation.validation.py` accepted all
`8 × 3 × 2 × (24 + 41 + 100) = 2,640` CUDA records: every expected image is
present in actual and estimate mode, all values are finite, the live artifact
hash matches, and all 24 independently recomputed rate gaps pass the ordinary
3% rule (`0.014533304%`–`1.923995605%`).

| Label | Dataset | Images | Actual payload bpp | Estimate bpp | Gap | PSNR | MS-SSIM | Rate verdict |
|---|---|---:|---:|---:|---:|---:|---:|---|
| q0 | Kodak | 24 | 0.184512668 | 0.184687060 | 0.094514928% | 29.562382527 | 0.945666445 | pass |
| q0 | CLIC20-pro-val | 41 | 0.136980264 | 0.137005621 | 0.018511175% | 31.482167802 | 0.957740896 | pass |
| q0 | Tecnick | 100 | 0.153028833 | 0.153231356 | 0.132342539% | 31.515364059 | 0.963573335 | pass |
| q1 | Kodak | 24 | 0.206169128 | 0.210135813 | 1.923995605% | 30.078245979 | 0.951345250 | pass |
| q1 | CLIC20-pro-val | 41 | 0.151779662 | 0.152383236 | 0.397664415% | 31.925429339 | 0.961567770 | pass |
| q1 | Tecnick | 100 | 0.165247167 | 0.165825946 | 0.350250647% | 31.930240486 | 0.966462047 | pass |
| q2 | Kodak | 24 | 0.361796909 | 0.365546764 | 1.036452985% | 32.051466799 | 0.968255455 | pass |
| q2 | CLIC20-pro-val | 41 | 0.258285326 | 0.258750644 | 0.180156421% | 33.726462952 | 0.973169631 | pass |
| q2 | Tecnick | 100 | 0.265189111 | 0.265705711 | 0.194804211% | 33.720271315 | 0.975780881 | pass |
| q3 | Kodak | 24 | 0.468069288 | 0.471637730 | 0.762374629% | 33.387668686 | 0.976728005 | pass |
| q3 | CLIC20-pro-val | 41 | 0.334106221 | 0.334444083 | 0.101124247% | 34.906293983 | 0.979148541 | pass |
| q3 | Tecnick | 100 | 0.338941278 | 0.339315613 | 0.110442423% | 34.956096655 | 0.981070715 | pass |
| q4 | Kodak | 24 | 0.692122565 | 0.695627199 | 0.506360301% | 35.652399141 | 0.985548983 | pass |
| q4 | CLIC20-pro-val | 41 | 0.490770294 | 0.490882646 | 0.022892925% | 36.849289488 | 0.985531999 | pass |
| q4 | Tecnick | 100 | 0.481089944 | 0.481259241 | 0.035190298% | 36.825088953 | 0.986366681 | pass |
| q5 | Kodak | 24 | 0.884694417 | 0.888025035 | 0.376471025% | 37.200415585 | 0.989599029 | pass |
| q5 | CLIC20-pro-val | 41 | 0.638562681 | 0.638355020 | 0.032520141% | 38.179377524 | 0.989142581 | pass |
| q5 | Tecnick | 100 | 0.613031611 | 0.612942517 | 0.014533304% | 38.057582524 | 0.989289578 | pass |
| q6 | Kodak | 24 | 1.159428067 | 1.162176809 | 0.237077468% | 38.903023748 | 0.992595121 | pass |
| q6 | CLIC20-pro-val | 41 | 0.846762795 | 0.846277241 | 0.057342397% | 39.601681276 | 0.991774329 | pass |
| q6 | Tecnick | 100 | 0.805342944 | 0.804888087 | 0.056480007% | 39.352243435 | 0.991567194 | pass |
| q7 | Kodak | 24 | 1.477288988 | 1.479826921 | 0.171796628% | 40.327412326 | 0.994366822 | pass |
| q7 | CLIC20-pro-val | 41 | 1.100483862 | 1.099735787 | 0.067976879% | 40.818690035 | 0.993576027 | pass |
| q7 | Tecnick | 100 | 1.042470000 | 1.041818654 | 0.062481044% | 40.436337975 | 0.993121777 | pass |

The initial full batch is retained only as rejected diagnostic evidence. Its
q4 CLIC actual decode corrupted `martin-wessely-211.png` (16.675099 dB /
0.319672 MS-SSIM while its estimate was 33.076741 dB / 0.988483), despite a
normal rate. The final stability path restores the same image to 33.076678 dB
/ 0.988482 in both actual and estimate mode. It does not change model weights,
the standard artifact, payload accounting, or cuDNN settings; its largest
non-anomalous aggregate actual-rate shift from the rejected candidate is only
`0.000021193` bpp. The original failure is therefore not silently accepted as
a rate-only pass.

Status: **integrated under the standard-artifact operational criterion**. This
eight-level MSE curve does not establish DeepHQ continuous mode, another
objective, or a general commercial license.

## 2026-07-25 — Entroformer `entroformer/unidirectional-mse-l001-l03` MSE / PSNR candidate

`conf/plan/entroformer-unidirectional-mse.yaml` is one self-contained card for
the released serial/unidirectional MSE curve (`λ=0.001`–`0.3`). The author
release is a seven-module Python-pickle envelope, so normal preparation does
not and must not load it. After an explicitly user-authorized, isolated audit
against author revision `1c359bfdd8b77522bfb8adc2c157f4dfd4298ad6`, each raw
file was exported once to a tensor-only
`entroformer-author-tensor-export/v1` state. The card's ordinary
`prepare.source` reads only that export with `weights_only: true`, validates
its 180 released tensor keys, strict-loads a fresh target model, and never
widens the target pickle boundary.

| Field | Value |
|---|---|
| Plan / target model | `conf/plan/entroformer-unidirectional-mse.yaml`; `compressai.models.entroformer.Entroformer(C=192, S=384, Z=192, dim=384, depth=6, heads=6)` |
| Author source | `damo-cv/entroformer` `1c359bfdd8b77522bfb8adc2c157f4dfd4298ad6`; no `LICENSE`/`COPYING`/`NOTICE` at audited revision, source is not vendored |
| Raw boundary | Nine official module-pickle files remain under `weights/raw/entroformer/`; normal target code consumes only `weights/raw/entroformer/extracted/*.tensor-state.pth`. |
| q001 safe export / standard artifact | export `fca4b97b578fbe94f6441cbb8a810d92a30365896277959ad57024254703fa42`; standard `weights/entroformer/entroformer-unidirectional-mse-l001.caext.pth` `6b62cb764373231b7bc2146e47e25dd4cab86bab3b51860cac8f30aa9bf5b128` |
| Runtime / protocol | CUDA transform, context/CDF analysis and reconstruction; one native CompressAI buffered-rANS string in `z → raster-unidirectional y` order. `shape={image,y,z}` is decoder syntax and is excluded from research payload bpp. `torchac==0.9.3` / `ninja` are isolated in `lic-entroformer` for optional author `.bin` diagnostics, never target runtime imports. |
| Reference boundary | Fixed CUDA 64×64 author/target q001 graph diagnostic is exact for quantized latents, parameter-network output, reconstruction and z likelihood; y NLL max delta is `1.1920928955078125e-07`. This does not claim author `.bin` identity. |

| Label | Standard artifact SHA-256 | Preparation / fresh strict-load |
|---|---|---|
| mse-l001 | `6b62cb764373231b7bc2146e47e25dd4cab86bab3b51860cac8f30aa9bf5b128` | passed |
| mse-l002 | `37b11f65f919630a25df23a2946afcf32146e81dc762637d678c841ac0cffdce` | passed |
| mse-l005 | `49c8d388dcbf97927bc0771f83a6141f4b20fbb9ce0d2b0d60c13a21a2df409d` | passed |
| mse-l01 | `bbf1993ac99bc4a85d31ce98c5585dbb7e4ea71a03befffc01e9f43de2c2e3a8` | passed |
| mse-l02 | `986d7b51a083185f1316aa3376eb3fe2724343703829128026d2b08fda19692f` | passed |
| mse-l05 | `0cd5b3b0d30f8129f3edffd16aeb5fe2e9811c6935123cfb8dbf416c62857d73` | passed |
| mse-l1 | `cc8e7355c1d5829aa751cedb8d0dff68ae51303dbf31b6d09fa22f9c9e31cfa4` | passed |
| mse-l2 | `de4c985ecebd9fb710d189e1c5127f5c81d63584a9e9d14914ca29e122e3be2a` | passed |
| mse-l3 | `701a2ebf933ff8876c29715bfddb4965a3682b07d9a55035ec2fd209db10c176` | passed |

The first real-image actual probe exposed a coding-correctness issue: direct
CUDA `z_hat` and the value-identical CPU-rANS-materialized `z_hat` took subtly
different Transformer arithmetic paths, moving the first conditional parameter
by up to `4.581138491630554e-04` and desynchronizing CDFs. `compress()` now
rebuilds `z` and progressively known `y` symbols in the exact materialization
and causal schedule used by `decompress()`; it changes no weights or cuDNN
setting. q001 / Kodak `kodim01.png` then round-trips with matching quality:

| Mode | Payload bpp | PSNR | MS-SSIM | Encode s | Decode s | Gap verdict |
|---|---:|---:|---:|---:|---:|---|
| actual | 0.119710286458 | 24.971123739 | 0.896456361 | 7.340371 | 6.685191 | pending |
| estimate | 0.111938416958 | 24.971123739 | 0.896456242 | 0.052686 | 0 | `6.492231980%` vs actual |

This one-image gap is not automatically accepted. A bounded first-raster-row
decomposition gives continuous y likelihood `1252.687` bit, author-style
`ac/util.py` 16-bit strict-CDF cost `1355.772` bit, and target native-CDF cost
`1356.019` bit. The native transport therefore adds only `0.247` bit in that
sample; the observed gap is primarily finite-CDF versus continuous-likelihood
behavior, not a native-rANS-specific bug. The original q001 batch was stopped
before material coverage when its repeated-full-prefix causal path proved
infeasible. It now uses per-layer K/V cache, query-chunked long attention, and
the native CPU `int32` dynamic-CDF array interface; focused byte/decoder and
actual-coding regressions pass without changing artifacts or payload bpp. The
largest CLIC20-pro-val preflight (`1370×2048` padded to `1408×2048`) completed
both paths finite at `0.089199361314` actual payload bpp, `52.121635` /
`50.665222` encode/decode seconds, and `2.167 GB` peak device allocation. The
main nine-label CUDA batch naturally completed `mse-l002`–`mse-l3`. A prior
duplicate process had left only the Kodak portion of `mse-l001` in its shared
result file, so its independent all-dataset recovery was completed with the
same card/evaluator and substituted into the main JSON. The resulting
`results/entroformer-unidirectional-mse.json` has SHA-256
`31618646edc67c87811c4b00b4e4229f58146fa349fc6be40108eff0e6cca0b5` and all
`9 × (24 + 41 + 100) × 2 = 2,970` actual/estimate records are complete and
finite. The normal validator rechecks artifacts, image coverage, macro
averages, rate inputs, and reconstruction-quality agreement.

Seven low-rate dataset-average gaps exceed the ordinary 3% gate; raw result
fields deliberately remain `passed: false`:

| Label | Kodak | CLIC20-pro-val | Tecnick |
|---|---:|---:|---:|
| mse-l001 | 8.067567% | 9.740966% | 4.894284% |
| mse-l002 | 4.254710% | 5.799473% | 5.660195% |
| mse-l005 | 2.736817% | 3.591977% | 2.826709% |

The user explicitly accepted only these seven observed values on 2026-07-26.
The card retains its 3% default, names every acceptance under
`eval.rate_gap_acceptances`, and the validator reports them as
`user-accepted-problem`, not pass. Actual and estimate reconstruction metrics
agree to floating-point precision, so the documented issue is a low-rate
finite-CDF-versus-continuous-likelihood rate-estimate gap rather than a
decode-quality corruption. It is card-local: no other Entroformer objective,
rate point, or LIC card inherits this exception.

Status: **integrated with a user-accepted, documented rate-gap problem**.

## 2026-07-26 — `iwave/nonaffine-mse` and `iwave/affine-mse` paused candidates

The two iWave++ MSE cards preserve the IEEE 1857.11 reference-software
arithmetic-container path rather than substituting native rANS. All thirteen
official raw checkpoints direct strict-load into their respective target
layouts and have direct/no-converter standard artifacts, but the user stopped
the full CUDA batches when the reference-compatible per-position PixelCNN path
proved impractical. No iWave++ card is integrated and no target commit is
claimed.

Four labels had already completed the full Kodak → CLIC20-pro-val → Tecnick
actual+estimate protocol with finite records. Their rate consistency is very
close, but it is retained only as partial-card evidence:

| Label | Kodak actual / estimate bpp (gap) | CLIC actual / estimate bpp (gap) | Tecnick actual / estimate bpp (gap) |
|---|---|---|---|
| non-affine q0 | 1.941121 / 1.941114 (0.000363%) | 1.760779 / 1.760777 (0.000087%) | 1.634634 / 1.634632 (0.000098%) |
| non-affine q1 | 1.596831 / 1.596825 (0.000426%) | 1.413850 / 1.413848 (0.000154%) | 1.290988 / 1.290986 (0.000126%) |
| affine q3 | 1.138162 / 1.138157 (0.000453%) | 0.917465 / 0.917464 (0.000186%) | 0.807665 / 0.807664 (0.000191%) |
| affine q4 | 0.926247 / 0.926243 (0.000481%) | 0.724152 / 0.724151 (0.000098%) | 0.639882 / 0.639881 (0.000256%) |

Measured average actual encode/decode/estimate times remain roughly 132–293 /
122–251 / 126–265 seconds per image across these labels and datasets. A
compatible multi-stream forward probe and a CPU symbol-staging probe provided
no end-to-end gain and were removed. q2 and q5–q12 remain incomplete; any
future completion needs a materially different compatible execution design.

## 2026-07-26 — `pwave-plus-plus/mse-variable-rate` candidate

The ICIP 2024 pWave++ MSE/PSNR image curve is represented by one
self-contained q0–q20 card at
`conf/plan/pwave-plus-plus-mse-variable-rate.yaml`. The FAU-LMS
author-maintained `pWave_epoch30.pth.tar` raw state (1,042 tensors, SHA-256
`fc3268f66e099b554373b02cad2edb795ded8d94ac4ebb4a7007bb59b5571be3`) direct
strict-loads the narrow target port with no converter. CDF update produced one
standard artifact, SHA-256
`1bb81297dab0a005e181ecfed939b14177733b6a8811b7d19883eae002a2eb72`; every
label metadata-validates and fresh strict-loads that same artifact before
applying its local `q_index` runtime setting.

The target intentionally uses one native CompressAI buffered-rANS `strings`
payload plus `{height,width,channels,q_index}` research metadata. It does not
claim author-container byte identity: the author's 16-byte H/W/channel/length
syntax and C++ MLCodec payload are outside normal strings accounting. The
source-only `timm` and C++ diagnostic dependency are isolated in `lic-pwave`;
the target model imports neither.

An explicit CUDA native-rANS test passes. On `kodim01.png` (`512×768`), the
q0/q10/q20 actual-versus-estimate gaps are 0.197031%, 0.142944%, and 0.160672%
respectively; reconstructions are quality-identical and actual encode/decode
times are about 3–4 / 2.5 seconds per image. The complete q0–q20 actual and
estimate batch across Kodak → CLIC20-pro-val → Tecnick is running on GPU 0.
This entry is progress evidence only: no label is integrated until the final
JSON has complete finite records and all 63 dataset-average rate verdicts are
audited.

## 2026-07-27 — `dcvc-uf-intra/mse-q00-q63` MSE / PSNR curve (integrated)

`conf/plan/dcvc-uf-intra-mse.yaml` establishes one self-contained MSE/PSNR
card for the official DCVC-UF-Intra image checkpoint.  The card follows the
author test entrypoint's default four-QP sampling (`q00/q21/q42/q63` from the
single 64-QP state), rather than mixing it with the three DCVC-UF video
checkpoints or an MS-SSIM objective.

| Field | Value |
|---|---|
| Target model | `compressai.models.dcvc_uf.DCVCUFIntra(qp_num=64)` |
| Official source | Microsoft/DCVC `54e88645e1b4edac0694228ab2f44ed8818e345b`, MIT |
| Raw checkpoint | `weights/raw/dcvc-uf/cvpr2026_image.pth.tar`; SHA-256 `b3b900de23f30e4fc437010ddffe6a5413a56d6cfd97fb6235adbcd2b6973302` |
| Standard checkpoint | `weights/dcvc-uf/dcvc-uf-intra-mse-q00-q63.caext.pth`; SHA-256 `f1cf28b929d2751732dce7655781ecbb9824dba6d3b1dddd7a7684e8dfa64fa2` |
| Result artifact | ignored `results/dcvc-uf-intra-mse-q00-q63.json`; SHA-256 `4a50c77896ca3cc4f8569cefc16412c65e0fe445eea47c7d77d12f9c835b9b10`, 1,320 CUDA actual/estimate records |
| Preparation | raw 398-tensor state direct strict-load/no converter; release-compatible finite z/Gaussian CDF regeneration; fresh standard strict-load passed |
| Padding / metric boundary | generic trailing `replicate` to the source 16-grid; the port also replicate-pads y to its source 4-grid before the hyperprior; original-pixel denominator and RGB 8-bit-rounded quality metrics |
| Target payload | one native CompressAI buffered-rANS `strings` payload in `z → four checkerboard y` order; `{image,y,z}` is uncharged decoder syntax |
| Author extension boundary | author CUTLASS/CUDA proxy and MLCodec coder are not target runtime imports; no third-party UV group was added |

The explicit CUDA 64×64 native-rANS round-trip passes. A generic-evaluator
`kodim01.png` actual+estimate preflight confirms identical reconstruction
quality for both paths and monotonic four-point behavior:

| Label | Actual bpp | Estimate bpp | Gap | PSNR |
|---|---:|---:|---:|---:|
| q00 | 0.035074870 | 0.034819397 | 0.728365% | 22.927479 |
| q21 | 0.145670573 | 0.145446380 | 0.153904% | 25.995144 |
| q42 | 0.637207031 | 0.636272907 | 0.146597% | 31.124194 |
| q63 | 1.580647786 | 1.564326922 | 1.032543% | 37.025645 |

The complete four-label Kodak → CLIC20-pro-val → Tecnick actual+estimate
batch contains exactly `4 × (24 + 41 + 100) × 2 = 1,320` CUDA records.
The standard validator accepts artifact identity, full file coverage, finite
per-image values and macro averages, and every independent rate verdict. Its
660 matched actual/estimate image pairs have maximum PSNR and MS-SSIM deltas
of `0.0`; all 12 gaps pass the ordinary 3% gate.

| Label | Dataset | Actual bpp | Estimate bpp | Gap | PSNR | MS-SSIM |
|---|---|---:|---:|---:|---:|---:|
| q00 | Kodak | 0.031833225 | 0.031629001 | 0.641543011% | 25.643678 | 0.842535752 |
| q00 | CLIC20-pro-val | 0.026047270 | 0.025914949 | 0.508002355% | 27.553660 | 0.882887637 |
| q00 | Tecnick | 0.031956444 | 0.031822826 | 0.418127491% | 27.482539 | 0.898478907 |
| q21 | Kodak | 0.115129259 | 0.114843482 | 0.248222698% | 29.159757 | 0.928669957 |
| q21 | CLIC20-pro-val | 0.089659984 | 0.089353303 | 0.342049290% | 31.146660 | 0.946561492 |
| q21 | Tecnick | 0.096530667 | 0.096218289 | 0.323605072% | 31.307845 | 0.954870828 |
| q42 | Kodak | 0.376220703 | 0.374995066 | 0.325775972% | 33.559845 | 0.975402576 |
| q42 | CLIC20-pro-val | 0.275191935 | 0.273850430 | 0.487479989% | 34.997859 | 0.977486952 |
| q42 | Tecnick | 0.256654000 | 0.255238978 | 0.551334640% | 35.055321 | 0.979053310 |
| q63 | Kodak | 0.934065077 | 0.921135389 | 1.384238445% | 38.067860 | 0.991039999 |
| q63 | CLIC20-pro-val | 0.687935570 | 0.677056275 | 1.581440974% | 38.613459 | 0.989760489 |
| q63 | Tecnick | 0.608889333 | 0.597000866 | 1.952484015% | 38.340750 | 0.989130863 |

The official release does not provide an auditable per-QP Kodak table, so the
published comparison remains a protocol-level speed/BD-rate reference rather
than a fabricated pointwise delta. This integration claims the completed
standard-artifact operational criterion only; it does not claim byte identity
with the author CUTLASS/MLCodec stream.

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


## 2026-12-05 — pWave++ completed target benchmark review

The existing July 26 result completed the full q0–q20 target benchmark, but
the card and coverage table retained their pre-run pending state. This review
checks that archived run; it does not execute models again.

- Result: `results/pwave-plus-plus-mse-variable-rate.json`.
- SHA-256: `a758eaa5920839b6d74df8c5bc26f6f47d18b7090e08df03d2c86aa97486533b`.
- Coverage: all 21 labels on Kodak (24 images), CLIC20-pro-val (41) and Tecnick
  (100), in actual and estimate modes: 6,930 image-mode records.
- Every recorded rate, PSNR and MS-SSIM is finite. Actual and estimate records
  have the same image identities, image processing sizes and quality metrics.
- All 63 aggregate rate-gap checks pass: 0.242396741%–0.415519652%.
- Operational target benchmark: complete. The existing q10 fixed-input author
  forward diagnostic remains its reference boundary; this review adds no
  author-container identity or exact publication-curve claim.

| Label | Dataset | Actual bpp | PSNR (dB) | MS-SSIM | Rate gap |
|---|---|---:|---:|---:|---:|
| q0 | Kodak | 0.906840007 | 32.651173882 | 0.970119953 | 0.404070% |
| q0 | CLIC20-pro-val | 0.626692549 | 34.424071827 | 0.974802081 | 0.334822% |
| q0 | Tecnick | 0.590517556 | 34.751447134 | 0.979026992 | 0.331209% |
| q10 | Kodak | 1.880065918 | 36.807152308 | 0.988154660 | 0.297149% |
| q10 | CLIC20-pro-val | 1.337159726 | 38.108107724 | 0.988739611 | 0.243508% |
| q10 | Tecnick | 1.191169556 | 38.539184255 | 0.990375514 | 0.276949% |
| q20 | Kodak | 3.436537001 | 40.949361613 | 0.995282670 | 0.323378% |
| q20 | CLIC20-pro-val | 2.621074744 | 41.891119506 | 0.995311135 | 0.283442% |
| q20 | Tecnick | 2.323166222 | 42.194567264 | 0.995682340 | 0.383860% |
