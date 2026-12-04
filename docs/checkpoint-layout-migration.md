# Checkpoint tools and release validation

The private `my/` package has been removed. Model loading and evaluation are
library modules; checkpoint preparation, source comparisons and release work
are repository tools.

| Responsibility | Current location |
|---|---|
| Model configuration and operating points | `compressai/model_config.py` |
| Strict local and release checkpoint loading | `compressai/checkpoints.py` |
| Hugging Face loading | `compressai/hub.py` |
| Image, batch and result evaluation | `compressai/evaluation/` |
| Preparation and tensor-only export | `tools/checkpoints/` |
| Model-specific converters | `tools/checkpoints/converters/` |
| Source comparisons and integration checks | `tools/reproduction/` |
| Release layout, README generation and inventory | `tools/release/` |

Configuration paths, Python imports, subprocess entry points, CI and README
commands use these locations. See the [tool guide](../tools/README.md).

## Local and published formats

Local standard checkpoints retain their original wrapper and preparation
provenance. Existing configuration-based loading continues to support them.
Published `.caext.pth` files are independent exports of the direct PyTorch state
dictionary. They preserve every tensor byte, entropy-coder buffer and PyTorch
module-version `_metadata`; the outer management fields are absent. The public
manifest supplies model construction, runtime operating points and SHA-256.

The local release has 202 files in 31 method directories, totaling
46,188,504,927 bytes (43.016 GiB), with 441 loading recipes and 202 SHA-256 values.
All 209 original standard checkpoints remain. All 202 selected original file
identities (inode, size and modification time) are unchanged; release files do
not alias the originals. The seven superseded sources remain excluded.

## Validation completed on 2026-11-26

- All 202 exports were freshly read and compared with their original state
  dictionaries, including tensor bytes and module metadata, then strictly loaded.
  All 441 runtime recipes were checked before hashing.
- Ten representative checkpoints covering 13 operating points passed CUDA actual
  coding and likelihood estimation on `kodim01.png`: Scale Hyperprior, AuxT,
  DPICT, EVC, GLIC, LALIC, QARV, TCM, TinyLIC and CMIC. Actual payload rates matched
  exactly. Quality and estimated-rate differences stayed within the diagnostic
  tolerances: PSNR 0.0001 dB, MS-SSIM 0.000001 and estimated bpp 0.000001.
- 121 core/loading/evaluation tests and 55 model-card/dispatch tests passed.
  Static checks and `git diff --check` passed.
- Wheel and source distribution built successfully. The wheel imported and
  performed actual coding outside the checkout using the current environment's
  dependencies. This did not create a fresh dependency environment.
- Final manifest-based Hub loading with SHA-256 verification passed locally for
  TCM, GLIC and LALIC. Download resolution used the local release directory.
- Restaging preserved the exported files, manifest and checksums.

The installed Mamba 2.3.2.post1 binary initially required GLIBC_2.32. Rebuilding
the same version against this host and CUDA 12.8 repaired CMIC's dependency;
CUDA selective scan, CMIC strict loading and its image comparison then passed.

Detailed local evidence is saved in ignored `build/` files:
`state-dict-export-validation.json`, `release-coding-validation.json`,
`migration-core-tests.log`, `migration-card-tests.log` and
`state-dict-release-hashes.log`.

The image comparisons check this migration and export. Existing full-dataset
reproduction evidence remains in its model cards and result ledger. No remote
repository or upload was performed.
