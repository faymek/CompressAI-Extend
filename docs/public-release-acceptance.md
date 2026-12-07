# Release status

Updated: 2026-12-07.

The [Hugging Face collection](https://huggingface.co/faymek/CompressAI-Extend)
is public. The weight tag `weights-v0.1.0-rc1` resolves to
`7a172345be25aab112e021fc2aa371e785616af2`. The compatible source commit is
`dac0247eb0c5d94e5e0cb1c941383643194c48ab`, also recorded in the manifest.

The source tree and model gallery share the release branch. The local candidate
receipt and checkpoint manifest identify the frozen package revision. Gallery
measurements retain their recorded export and evaluation provenance.

## Release selection

- 202 independent PyTorch state dictionaries in 31 method directories.
- 41 model configurations and 441 model/runtime recipes.
- 46,188,504,927 checkpoint bytes; 32 English READMEs, one manifest and the iWave++ COPYING file.
- Original 209 preparation checkpoints retained; seven superseded candidates
  remain outside the publication selection.

The weights contain parameter tensors, coding buffers and module metadata.
Model construction, operating points and SHA-256 values are in the manifest.
All 202 exports passed tensor preservation and strict-loading checks before
hashing. Unchanged checkpoint files retain that validation record.

## Validation evidence

| Check | Recorded coverage |
| --- | --- |
| Core regression baseline | 129 passed |
| Model-card and dispatch baseline | 54 passed |
| Parameter counts | 50 cards, 55 constructor configurations |
| Card-to-manifest mapping | All 441 recipes matched |
| Source archive and wheel | Lock, packaged revision, model cards, seven JIT source files and 22 retained license/notice files checked |
| Installed-package evaluation | TCM Small actual coding and likelihood estimation on one Kodak image |
| Entropy backends | torchac float-CDF and bundled FLIC range-coder round trips |

The regression baseline comes from the runtime-guidance revision `c3c2039`.
Subsequent documentation and packaging checks are recorded in the local candidate
receipt. Model-specific dataset and source-comparison results are listed in the
[model coverage table](model-test-coverage.md).

The source archive was built and installed with UV in a reused independent
environment. The evaluation and DeepHQ dependency groups matched 87 locked
versions. This was not a new empty-environment installation.

TCM Small `mse-l025` used the local public-format snapshot without original
weights. On `kodim01.png`, actual payload was 1.14697265625 bpp and the likelihood
estimate was 1.1425530910491943 bpp. These checks cover representative coding,
not a full rerun of every optional model runtime or dataset.

Full-dataset results in the coverage table come from recorded preparation-artifact
evaluations. Published-format single-image checks are listed separately. Partial
results and accepted rate-gap exceptions retain their recorded boundaries.

## Remote checkpoint acceptance

All 202 remote checkpoint sizes and SHA-256 values match the frozen manifest.
The 32 model cards, manifest and iWave++ COPYING file also match the local release
bytes. The repository contains those 236 publication files and the Hub-managed
`.gitattributes` file.

Using the installed compatible package and an initially empty Hub cache, TCM Small,
GLIC and LALIC downloaded from the fixed weight tag and passed strict loading.
GLIC used its documented `lic-glic` dependencies at the locked versions.

TCM Small `mse-l025` completed actual compression, decompression and likelihood
estimation on Kodak `kodim01.png` through the regular batch evaluator. Actual
payload was 1.14697265625 bpp, estimated payload was 1.1425530910491943 bpp,
PSNR was 34.30116577264873 dB and MS-SSIM was 0.9901504516601562.
This is a single-image check, not a rerun of all model configurations or datasets.
Anonymous API access and fixed-revision manifest download passed after publication.

## User and developer documentation

The [README](../Readme.md) provides one installation, loading and evaluation
example. The [documentation index](Readme.md) links current guides; earlier
release-readiness notes and weight-folder audits are marked as historical.
Weight cards link the compatible source, installation and runtime guides.
ELIC and STF use their canonical CVF paper URLs. DPICT records its incomplete
full-curve evaluation and measured estimated/actual rate gaps.
The source package includes the documents linked by the current user guides.
Development tests and their existing resources remain in Git and are excluded
from source archives and wheels.
The Git checkout provides 34 method cards (MLIC and MLIC+ are separate) and
an R-D explorer with all 38 accepted evaluation configurations, including
single-point results.

LALIC and TinyLIC runtime CUDA sources are included in wheels. License files
retain their source paths under `dist-info/licenses/`, avoiding collisions
between files named `LICENSE`. Builds require Setuptools 77.0.3 or newer;
the UV lock selects 77.0.3. The local `weights` directory or symlink is ignored
and is not part of the Git tree or distribution packages.

Installed LALIC BiWKV4 and TinyLIC NATTEN QK/RPB and AV operators were compiled
from an empty JIT cache and executed on small CUDA inputs on an RTX 4090.
Both isolated builds and source-archive builds using locked Setuptools 77.0.3
preserved the runtime sources and license contents.

The results guide uses one `results/Readme.md` path, including the historical
upstream benchmark protocols. LALIC's fixed `sm_86` CUDA binary and validated
RTX 4090 (`sm_89`) scope are recorded in its card, weight README and
[runtime guide](lic-runtime-environments.md#lalic-hardware-scope).

UV is the environment entry point. Ordinary loading uses strict loading and
lightweight checks; release acceptance verifies checkpoint SHA-256. Image and
batch evaluation share metric aggregation. Model-card groups identify actual
runtime requirements; author-source diagnostic groups remain optional.

## Remaining release work

- Resolve the permission scopes recorded in the [model coverage table](model-test-coverage.md):
  seven method groups have no located code license; DPICT, QARV and DeepHQ have
  the separately recorded boundaries. Weight scope is unconfirmed for 189 files;
  13 iWave++ files have conditional reference-package coverage. Retained notices
  alone do not resolve these questions.
The published Git refs and checkpoint inventory were checked. The historical EVC
download URL finding was matched to the author's public download script.
The source and weights are available; the permission scopes above remain recorded
as unresolved where no further evidence was obtained.

See the [release workflow](public-release-workflow.md) for publication steps.
