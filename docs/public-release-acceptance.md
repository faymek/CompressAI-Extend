# Local release candidate acceptance

Date: 2026-11-27. Branch: `codex/release-readiness`.

This record covers local preparation. Hugging Face upload and remote-download
acceptance have not run; the candidate tag `weights-v0.1.0-rc1` is reserved locally.
The compatible frozen source commit is recorded in the publication manifest.

## Publication payload

- 202 independent direct PyTorch state dictionaries in 31 method folders.
- 46,188,504,927 checkpoint bytes; 441 model/runtime recipes across 41 cards.
- 32 English READMEs and a manifest: 235 publication files in total.
- All 202 file sizes and SHA-256 values verified with the local upload validator.
- Original 209 standard checkpoints retained. The seven superseded candidates
  remain outside the publication selection.
- Previous export validation compared every tensor and module metadata with its
  original, reloaded each file and checked strict model construction.

## Runtime and evaluation

The public loader and ordinary image/batch evaluators now share one weight
resolver. Published cards use the Hub by default; local snapshots and original
preparation artifacts remain explicit alternatives. Shared checkpoints have an
explicit default operating point. Results record code and weight provenance.
Failed points remain in the output and cause a nonzero process exit.

| Check | Evidence |
| --- | --- |
| Current core regression checks | 129 passed |
| Earlier UV cleanup model-card checks | 4 passed, 10 deselected |
| Source revision preservation | Three cases passed, included in core count |
| Card-to-manifest recipe mapping | All 441 matched in the coverage review |
| Publication payload | 202 files; original artifacts retained |
| UV source archive installation | Built and installed in the independent environment |
| Installed-package CUDA check | TCM actual coding + likelihood estimation |

Earlier candidates ran 136 core and 55 card/dispatch tests; a related 70-test
subset ran for the coverage update. Tests dedicated to the removed result
validators are retired. Current counts are recorded separately rather than
added to these historical totals.

The independent environment imports the installed package from site-packages.
Its evaluation dependencies were synchronized with UV from the source archive's
lock export using required hashes, reusing existing CUDA libraries and verified
local wheels. UV then built and installed the source archive. This is a reused
independent environment, not a new empty-environment installation.

TCM was evaluated from an extracted archive without original weights, using the
local public-format snapshot. Its single-image payload rate is 1.14697265625 bpp
and likelihood estimate is 1.1425530910491943 bpp. Source archive and wheel retain
the compatible commit without Git, and the archive's lock matches the checkout.
These checks cover the evaluation dependency group and representative actual
coding; they do not cover all optional runtimes or Hub downloads.

Clean installation exposed a missing direct `timm` runtime dependency, now fixed.
The Hub SDK is also a direct dependency. Unused PyIQA is in the optional
`perceptual` group. The default registry is official PyPI; the registry migration
retained all 266 then-locked package versions and their artifact hashes. The
subsequent development-tool cleanup removes 11 unused packages; the remaining
255 package versions, sources and artifact hashes are unchanged.

Detailed local evidence is generated under ignored `build/`, including
`uv-cleanup-core-tests.log`, `uv-cleanup-card-tests.log`,
`public-clean-acceptance.json`, `public-clean-tcm-smoke.json`,
`public-payload-validation.log` and the five model-family smoke outputs.

## Model-level test coverage

The [coverage table](model-test-coverage.md) lists all 41 selected configurations
and nine inventory cards, with exact labels in its companion JSON. It separates
full-dataset preparation-artifact results, publication-format single-image coding,
and official-source diagnostics. Partial, pending and above-threshold results
remain explicit. The CUDA workflow uses its locked sync without a second Hub SDK
installation. This candidate carries the existing scientific evidence forward;
the UV/evaluation cleanup does not add a new full model-zoo benchmark.

## Remaining public-release checks

- Source/weight redistribution review remains open: the existing 50-card
  declaration inventory contains 39 to verify, nine unclear and two restricted.
  This is a declaration inventory, not a completed rights determination.
- Current source scanning found no secrets. Historical scanning retains one
  unresolved old download-sharing parameter. Its public provenance was not
  established; the current config uses the official release page. No history
  was rewritten and no credential value is included in public documentation.
- HF authentication returned HTTP 401. Upload is deferred at the user's request.
  After login, use the private-only uploader, verify a clean-cache download from
  the frozen remote tag, and distribute the matching source revision.
- The showcase website remains a separate deferred branch.

See [public release workflow](public-release-workflow.md) for commands and
[third-party notices](third-party-notices.md) for the outstanding rights review.

## UV and evaluation cleanup

UV is the project environment and build entry point. Legacy requirements lists,
Docker recipes and GitLab CI have been removed; GitHub Actions remains the CI
entry point. Normal evaluation preserves clamp/round behavior and reports its
own failures. The standalone benchmark/integration result validators are removed.
Source archives include uv.lock and preserve their packaged source revision
without a Git checkout. Final package tests are recorded in the candidate receipt.

## Runtime checksum policy

Normal Hub, snapshot and local-artifact loading no longer computes a full-file
SHA-256. Published results retain the checksum declared in the manifest; local
preparation-artifact results record the path without generating a new checksum.
File-size checks for publication snapshots, strict loading, finite reported
metrics and failure exit status remain. Release acceptance still verifies
checkpoint checksums. No extra runtime flag, cache marker or user command is added.

## Development and model-card cleanup

Ruff is the only configured formatter and linter. Unused Black, Flake8, isort
and mypy dependencies, configuration files and Makefile targets are removed.
The standalone CI installs only the Ruff version used by the project.

Model cards omit unmeasured complexity and BD-rate summaries. Parameter counts
are now measured for all 50 cards, across 55 constructor configurations. Seven
cards record separate counts by operating point; the other 43 use one value.
Counts include frozen parameters, count shared parameters once and exclude buffers.
The [parameter table](model-parameters.md) links every card and the counting command.
Weight READMEs display the corresponding count in millions. Architecture, operating points,
evaluation protocols and reproduction evidence are unchanged. Tests that
required empty profile fields are removed; inventory and executable-card
behavior checks remain.

The cleanup passed the 129-test core suite, Ruff checks, the declaration
inventory check and offline lock consistency. All 50 cards were compared with
their previous content after removing only the empty fields. The 202 checkpoint
file identities and publication recipes are unchanged. New distribution build
and installation results are recorded in the local candidate receipt.

## Runtime guidance and shared aggregation

Runtime groups now describe additional dependencies for published-model use.
Author-source diagnostic groups remain optional. The runtime guide covers CMIC,
DeepHQ and the bundled FTIC/FLIC coder; DeepHQ includes Ninja for torchac's JIT
build. Weight READMEs use the card's runtime group directly, including DeepHQ's
group, rather than extracting installation requirements from a command string.

Image and batch evaluation share the existing metric aggregation function.
The 129 core checks and 54 model-card checks passed. In the reused independent
environment, torchac float-CDF coding and the bundled FLIC range coder passed
entropy round trips; the latter ran without the range-coder package installed.
These backend checks do not constitute full DeepHQ or FLIC model benchmarks.
