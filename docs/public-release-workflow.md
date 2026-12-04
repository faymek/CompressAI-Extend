# Public checkpoint evaluation workflow

Published model cards resolve weights from `faymek/CompressAI-Extend` using the
candidate tag `weights-v0.1.0-rc1`. Each point selects its checkpoint filename and
operating point explicitly. The manifest defines model construction, runtime
controls, file sizes, SHA-256 and the default operating point.

## Evaluation entry points

Both `compressai.evaluation.image` and `compressai.evaluation.batch` use
`load_evaluation_model`. It accepts:

- Published Hub weights, selected automatically for cards with `load.hub`.
- A local Hub snapshot directory with `--weights /path/to/snapshot`.
- Provenance-bearing preparation artifacts with `--weights local`.

The published recipe must match the card's model identity, constructor arguments
and operating point. Published and local-snapshot files are checked against the
manifest file size before strict loading. Card padding, minimum image size, metrics
and payload-counting protocols are the same for all three weight locations.

Published-weight results record the code commit and artifact provenance, including the requested
and resolved weight revisions, manifest, filename and the manifest-declared SHA-256. The loader
checks the manifest and selected recipe before evaluation. Batch execution keeps
later points observable after a failure and returns a nonzero status if any point
or evaluation mode fails.

The per-configuration [test coverage](model-test-coverage.md) records exact
labels, backend boundaries and dataset scope. Update it when new evidence is
accepted; strict loading, single-image coding and full-dataset evaluation remain
separate checks.

## Necessary evaluation checks

Full-file SHA-256 verification runs during release acceptance, not during normal
loading or evaluation. Local preparation-artifact results record their path without
computing a new file hash. No runtime verification option or cache marker is added.

The normal evaluation command checks weight identity and strict loading, processes
each selected image, requires finite reported metrics, and records coding failures
with a nonzero exit status. Rate gaps are reported without imposing a new global
acceptance rule. No separate result-validator command is required.

## Candidate acceptance

1. Run the core, Hub/evaluation and artifact-provenance tests.
2. Verify card-to-manifest mappings for all 441 operating points.
3. Build wheel and source archives and install them in a fresh Python environment.
4. Run CUDA actual coding and likelihood estimation through the regular evaluator.
5. Freeze a local code commit and record it as `code_revision` in the weight manifest.
6. Validate all 202 file checksums with `python -m tools.release.upload`.
7. Upload a private candidate with `--upload` after authentication is ready.
8. Resolve and test the private tag from a clean Hub cache before public visibility.

The private uploader does not publish a repository or move an existing tag.
Public release also requires the outstanding source/weight license and notice
review in [third-party notices](third-party-notices.md). Code must be distributed
at the recorded compatible revision before the weights are advertised as public.

## Artifact formats

The original local standard files retain preparation provenance. Public files
contain the direct PyTorch state dictionary with all coding buffers and module
metadata preserved. The evaluation resolver selects the appropriate loader;
users do not run author-checkpoint conversion to evaluate published models.

## Environment

The default Python index is official PyPI; CUDA PyTorch uses its explicit official
index. Registry migration retains all locked dependency versions and archive
hashes. For slow CUDA-wheel downloads, set `UV_HTTP_TIMEOUT=600` when installing.
