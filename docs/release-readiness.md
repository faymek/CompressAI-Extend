# Historical release-preparation notes

This file preserves observations from the initial 2026-11-26 inspection and its
follow-up notes. Counts and open items below describe those stages. See the
[current release status](public-release-acceptance.md) for the current candidate.

This is preparation on `codex/release-readiness`, not a public release approval.
The original uncommitted DPICT/iWave/pWave work and result files are retained.
The website worktree is deferred. Do not publish all refs or mirror the research
repository without first deciding and auditing the public subset.

## Implemented in this preparation pass (2026-11-26)

- Extend README, Python 3.12 setup, model-card/evidence boundaries and checkpoint
  acquisition/preparation/evaluation walkthrough.
- 50-card machine-readable third-party declaration inventory and explicit
  source/weight redistribution review checklist. No unsupported clearance claims.
- Python 3.12 CPU CI separated from manually selected optional CUDA integrations.
  The latter requires a configured self-hosted GPU runner and is not benchmark
  evidence merely because a job succeeds.
- Package and API-doc workflows are manual build-only; removed inherited PyPI
  uploading and Pages deployment while identity/permissions are unresolved.
- Distribution description identifies Extend; original upstream author
  attribution and the `compressai` package/import identity remain intact.
- Source distribution retains the FLIC range-coder C++ translation unit and
  existing third-party notices. Wheels retain listed third-party license files.
- Existing formatter and import-order defects fixed without intentional model
  arithmetic changes.

## Fresh local checks

- Core coder/ops/evaluator/card/validator suite: **90 passed** after final import
  changes; 3 TorchScript deprecation warnings. No GPU benchmark started.
- `make static-analysis`: formatter, import order and Ruff lint passed.
- Inventory drift check, workflow YAML parsing, `uv lock --check --offline`, and
  `git diff --check` passed.
- Isolated-build sdist and wheel completed in `/tmp/cai-release-dist`. Offline
  build first failed because build requirements were uncached; online isolated
  build succeeded. Artifacts are candidates, not uploaded releases.
- Wheel inspection: retained configured notices; no data/weights/results assets.
- Gitleaks v8.24.3 binary verified against its release checksum. All-ref Git scan
  reported 998 scanned commits and one generic-api-key finding; directory scan
  also reported the same finding. It is an EVC OneDrive download URL query
  parameter named `authkey`, at `conf/plan/evc-ll-mse.yaml:90`, introduced in
  `e6407c8`. No token value is reproduced here. Its intended public provenance
  has not been established, so it is **unresolved**, not silently allowlisted.
  This is distinct from a confirmed leaked account/API credential. If it was
  unintended, address sharing access and the final public history as necessary.
- Scanner logs and redacted JSON are local `/tmp/cai-release-audit` artifacts;
  do not commit raw scanner reports without reviewing their metadata.

## Open items, in discussion order

1. Review upstream notices/file mappings and decide the first public model
   subset. Missing/restricted declarations remain research-only candidates,
   not cleared public payloads. Existing root/source copyright headers require
   review where they do not match the declared upstream terms.
2. Resolve the EVC shared-download-link finding with author/public-source
   evidence or replace the link and address the historical entry as appropriate.
3. Finish or explicitly exclude outstanding DPICT/iWave/pWave work; decide which
   aggregate result files to include. Do not commit all untracked files blindly.
4. Validate from a frozen clean checkout with a newly resolved CPU environment,
   then at least one added model through acquisition, normalization and actual
   coding under its declared dependencies. Current local tests and builds do not
   close this gate. No whole-zoo rerun is implied.
5. Build API docs on Python 3.12 and verify the optional GPU workflow on an
   actual configured runner. Local workflow syntax checks do not prove Actions.
6. Choose the GitHub owner/repo, distribution name and release metadata. Until
   then, no fabricated repository URL or automatic package publication.
7. Scan the final candidate tree, all refs that will actually be pushed, and
   distribution contents again after decisions/changes. No history rewrite has
   been performed and the research workspace is preserved.

For later scans use a current trusted Gitleaks release and redact findings:

```sh
gitleaks git . --log-opts='--all' --redact --report-format json --report-path /tmp/history-redacted.json
gitleaks dir . --redact --report-format json --report-path /tmp/tree-redacted.json
```

Review which files and symlinks a directory scan includes; also inspect the exact
source/wheel payload separately. A zero-result scan would not establish that
all private data or redistribution restrictions are resolved.

Installed-wheel check: a separate temporary venv installed the built wheel and
ran a CPU ScaleHyperprior compress/decompress shape/finite-value smoke test
successfully. Dependencies were reused from the existing environment, so this
is **not** a fresh-dependency installation or a checkpoint acquisition test.
A syntax-tree comparison of 39 previously clean Python files confirmed that
format/import cleanup did not change their non-import AST.

## Local publication naming

The user selected one model repository with venue-year-method directories.
`tools/release/stage_weights.py` now creates an ignored `weight-release/` link
layout, controlled by `conf/weight-release-layout.json`: 209 standard files,
31 model directories, 44.830 GiB logical size. See
[layout details](weight-release-layout.md). This does not select all 209 files
for publication or upload them. Original runtime directories remain in place.


## 2026-11-26 local workflow follow-up

The public-format loader is now connected to the ordinary evaluator; failure
exit status, card mappings, dependency declarations and fresh-environment TCM
actual coding have been checked. See [local acceptance](public-release-acceptance.md)
for the exact coverage and remaining gates. This supersedes earlier observations
about the disconnected public evaluation workflow; HF upload and remote download
remain deferred.


## UV-only workflow update

The project-level AGENTS.md selects UV, overriding parent environment defaults.
Legacy requirements lists and Docker recipes are retired; the old GitLab pipeline
is disabled. GitHub Actions uses Python 3.12 and UV. Source archives contain
uv.lock, and builds without Git preserve the packaged commit. The standalone
result validators have been removed; normal evaluation retains finite-metric
and execution-failure checks without changing clamp or rounding. Current test
and distribution evidence is in public-release-acceptance.md and the local
candidate receipt.
