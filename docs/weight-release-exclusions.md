# Superseded standard artifacts excluded from publication

Reviewed on 2026-11-26. These seven files remain in `weights/`; only their
symbolic links in `weight-release/` have been removed. Exclusions are explicit
in `conf/weight-release-layout.json` and applied on every staging run.

## TCM

Excluded: `weights/tcm/mse-l025.caext.pth`.
Replacement: `weights/tcm/small-mse-l025.caext.pth`.

The embedded raw-source SHA-256 matches the current Small artifact. The old
file has `model_id=tcm` and no current `meta.model` definition; the replacement
has `model_id=tcm-small` and the explicit `TCMLegacy(N=64, M=320, ...)` definition
used by `conf/plan/tcm-small.yaml`. State-dictionary keys and shapes agree.
This is an obsolete conversion/identity record of the same source work point;
it is not needed as a separate public checkpoint. Tensorwise or bytewise
identity has not been claimed.

## GLIC

Excluded: six `weights/glic/mse-*.caext.pth` exact-backend artifacts.
Replacements: the same filenames under `weights/glic/native-wavelets/`.

| Operating point | Retained public checkpoint |
|---|---|
| λ = 0.0017 | `CVPR26-GLIC/native-wavelets/mse-l0017.caext.pth` |
| λ = 0.0035 | `CVPR26-GLIC/native-wavelets/mse-l0035.caext.pth` |
| λ = 0.0067 | `CVPR26-GLIC/native-wavelets/mse-l0067.caext.pth` |
| λ = 0.013 | `CVPR26-GLIC/native-wavelets/mse-l013.caext.pth` |
| λ = 0.025 | `CVPR26-GLIC/native-wavelets/mse-l025.caext.pth` |
| λ = 0.05 | `CVPR26-GLIC/native-wavelets/mse-l05.caext.pth` |

Each old/new pair has the same original-source SHA-256 and declared GLIC
architecture, but different state-key/shape layouts. They are different backend
conversions, not byte-identical duplicates. The reproduction ledger explicitly
retains the old exact-backend artifacts for historical audit and identifies the
native-wavelet migration as the current implementation. The current card selects
only `native-wavelets/`. See the GLIC section of `docs/reproduction-results.md`
and its recorded changes in `e8ff3c4` / `d2f3079`.

## Verification and current scope

- Metadata from all seven old/new pairs was read without model inference.
- Original files, including the excluded artifacts, retain their inode, size
  and modification time after staging cleanup.
- Re-running staging does not restore any excluded link.
- Conflicting regular files or links pointing elsewhere are rejected before
  cleanup; only the explicit expected publication links are unlinked.
- The public folder now contains **202 checkpoints in 31 method directories**,
  totaling **43.017 GiB**. Every remaining entry has a loading recipe.
- Twelve staging/Hub tests pass, including exclusion idempotence and source-file
  preservation. This does not close the separate hashing and licensing work.

The full metadata comparison is retained in ignored
`build/release-exclusions-review.json`; no checkpoint was deleted or rewritten.

## Follow-up: restored to the candidate directory

The user requested retaining the historical artifacts while clarifying their
relationship to current files. All seven publication links have been restored.
The local candidate directory is again 209 files / 44.830 GiB, with loading
recipes for 202 files. The prior exclusion action above is historical, not the
current selection. `historical_sources` now records the old/current mapping;
there are no active exclusions for these seven sources.

The supported TCM Small lambda=0.025 and all six current GLIC native-wavelet
points were present throughout. No method or quality point was removed by the
prior cleanup. The seven old artifacts are not classified as corrupt, nor have
they been declared byte-identical duplicates. Historical publication would
require their own compatible loading definitions and the same release review
as other weights. Neither directory selection has been uploaded to HF.

## Final user-confirmed selection

After confirming that current TCM and GLIC artifacts cover the same methods and
operating points, the user selected only the 202 current supported artifacts.
The seven historical publication links have been removed again and their
original files retained. This supersedes the temporary restoration above.
TCM Small retains all six MSE points plus the separate Large point. GLIC retains
all six native-wavelet points. This selection is not a remote HF publication.
