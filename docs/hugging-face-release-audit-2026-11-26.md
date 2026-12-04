# Hugging Face weight-folder audit — 2026-11-26

Historical inspection record: the counts and gaps below describe the folder at
that stage. See the [current release status](public-release-acceptance.md) for
the current selection and verification results.

Scope: `weight-release/` on `codex/release-readiness`. Inspection only; no
repository creation, upload, visibility change or checkpoint modification.

## Verdict

The folder organization and README format are suitable for a multi-method model
repository. The complete 209-file checkpoint collection is not yet ready for a
public release. Fix loading coverage, complete artifact checksums and resolve
source/checkpoint redistribution terms before choosing the public payload.

## Passed checks

- 31 method directories, 209 standard checkpoints, 44.830 GiB logical size.
  Including 32 README files and one manifest, the upload payload has 242 files.
- The Hugging Face SDK parses the root model card and its YAML tags.
- All README files are English, relative links resolve, and README/manifest
  content contains no machine-specific absolute paths or OWNER placeholders.
- Manifest checkpoint names exactly match the files present; all file sizes
  match. All 209 symbolic links resolve to their original artifacts.
- No unexpected payload file extensions and no raw-checkpoint directory.
- Nine Hub-loader tests pass, including an actual small CPU model round-trip.
  Downloads are simulated; this does not prove remote hosting or every model's
  real checkpoint inference.
- A local SDK upload-operation probe reads the content behind a symlink, rather
  than treating the symlink path text as the uploaded model.

## Release gaps

### Seven files cannot use the documented Hub loader

They have empty `loading` definitions in the manifest:

- `CVPR23-TCM/mse-l025.caext.pth`
- `CVPR26-GLIC/mse-l0017.caext.pth`
- `CVPR26-GLIC/mse-l0035.caext.pth`
- `CVPR26-GLIC/mse-l0067.caext.pth`
- `CVPR26-GLIC/mse-l013.caext.pth`
- `CVPR26-GLIC/mse-l025.caext.pth`
- `CVPR26-GLIC/mse-l05.caext.pth`

The GLIC `native-wavelets/` artifacts are separate and have loading recipes.
Determine whether the unmatched files should be archived outside the release or
receive a verified recipe. Empty recipes currently cause `from_pretrained` to
reject these files, as intended. Do not fill them by guessing architectures.

### Artifact integrity

No checkpoint entry currently has a `sha256` value. Size verification is active,
but SHA-256 verification is skipped when the manifest omits that field. Compute
and freeze hashes for the selected public artifacts. This is a project release
criterion, not an assertion that HF requires user-supplied checksum fields.

### Redistribution terms and notices

The folder contains no LICENSE or NOTICE files. Model READMEs link to author
releases, but this is not a completed permission review. The existing declaration
inventory still includes unresolved terms, and QARV/DeepHQ include non-commercial
restrictions. Code and checkpoint permissions must be checked independently;
retain any required original notices in the selected public payload. Restricted
terms do not automatically forbid hosting; the actual redistribution conditions
must be established and preserved.

### Installable code version

The public usage examples depend on `compressai.hub.from_pretrained` and the
Extend integrations, rather than upstream `pip install compressai`.
`compressai/hub.py` and its tests are still untracked in the research checkout.
Publish and identify a compatible code version and give users its installation
entry point before advertising the weight collection as directly usable.
The attempted public GitHub URL returned 404; a private repository may exist.
The HF model URL could not be verified with the browsing tool.

### Upload mechanism

Do not push the current symlink entries as ordinary Git content. Use an upload
operation that reads the target bytes, or prepare a materialized payload. No
additional 45 GiB copy is required merely to inspect or name this directory.
For the final upload, use an explicit reviewed file list and a resumable or
batched upload method; do not accidentally include staging metadata or caches.

## Checkpoint metadata inspection

All 209 checkpoints were inspected using `torch.load(weights_only=True,
mmap=True)`:

- 209 readable standard checkpoints with state dictionaries; no read failures.
- File sizes match all manifest entries.
- 441 loading recipes across 202 files match embedded model/run identities and
  architecture definitions; no identity mismatch. Seven files have no recipes.
- No machine-specific absolute filesystem paths found in inspected metadata.
- One checkpoint, `ICLR23-EVC/evc-ll-mse-r0-r3.caext.pth`, retains an author-download
  sharing parameter in `meta.source.url`. Its intended public provenance needs
  review; the value is not reproduced in this report. This is not classified
  automatically as an exposed account credential.

The detailed, redacted-field report is in ignored `build/hf-folder-audit.json`.
This checks file readability and metadata identity, not tensorwise state loading,
finite values, model-specific dependencies, or actual coding of all 209 files.
No full model instances or GPU benchmarks were created during metadata scanning.

## Official references

- [Model cards](https://huggingface.co/docs/hub/model-cards)
- [Uploading files](https://huggingface.co/docs/huggingface_hub/en/guides/upload)

No new defensive prose was added to the public model READMEs during this audit.

## Recommended next changes

1. Exclude or repair the seven unmatched artifacts before the first release.
2. Review the retained EVC sharing link and each selected model's weight terms;
   add the appropriate license/notice text without assigning a blanket license.
3. Freeze and hash the selected weight files, then add SHA-256 to the manifest.
4. Publish a compatible Extend code revision and its installation instructions.
5. Validate one real download/load after an authorized Hub upload, then expand
   that check across the released model/dependency groups.

## Follow-up: unmatched historical artifacts

The seven missing-recipe artifacts have been reviewed and excluded from the
publication tree. TCM is an obsolete same-source conversion with old metadata;
GLIC contains superseded exact-backend conversions. Originals remain intact.
Current scope is 202 files (43.017 GiB), all with loading recipes; see
[exclusion review](weight-release-exclusions.md). Earlier 209-file counts above
record the initial audit snapshot. Hashing, permissions and code publication
remain separate open items.

## Latest selection: current supported artifacts only

The user confirmed publishing only the 202 current supported artifacts. The
seven historical publication links are excluded again; original files remain.
All 202 selected files have loading recipes, totaling 43.017 GiB. TCM and GLIC
current method/operating-point coverage is preserved. Hashes, license materials,
code publication and a real HF download check remain separate open items.
No remote release has occurred.

## Follow-up: tensor-only release completed

The selected 202 files are now independent tensor-only exports, with all original
standard artifacts preserved. All 202 passed state-byte/metadata comparison and
strict loading, and all 441 loading recipes were checked. SHA-256 is present for
every published entry. The Hub loader and English READMEs use the new manifest
format. Ten representative checkpoints (13 operating points) passed CUDA image
comparisons against the original weights. See the
[migration and validation record](checkpoint-layout-migration.md).

This resolves the selected-file loading and checksum gaps above. Source and
weight permission review, publication of compatible code, and a remote Hub
upload/download remain separate work.


## 2026-11-26 local workflow follow-up

The public-format loader is now connected to the ordinary evaluator; failure
exit status, card mappings, dependency declarations and fresh-environment TCM
actual coding have been checked. See [local acceptance](public-release-acceptance.md)
for the exact coverage and remaining gates. This supersedes earlier observations
about the disconnected public evaluation workflow; HF upload and remote download
remain deferred.
