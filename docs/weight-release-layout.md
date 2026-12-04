# Local standard-weight publication names

The local `weight-release/` directory presents standard checkpoints as
`<Venue><YY>-<Method>/<existing-checkpoint-name>.caext.pth`.
It is ignored by Git. The naming map is tracked in
`conf/weight-release-layout.json`; re-create the directory with:

```sh
uv run --no-sync python -m tools.release.stage_weights
```

The release selection contains 202 checkpoints in 31 method directories.
Original wrapped checkpoints remain in `weights/`. The staging command initially
creates relative symlinks; export replaces each link atomically with an independent
PyTorch state-dict file:

```sh
uv run --no-sync python -m tools.checkpoints.export --skip-hash
uv run --no-sync python -m tools.release.validate \
  --files CVPR23-TCM/small-mse-l025.caext.pth
uv run --no-sync python -m tools.checkpoints.export --hash-only
```

Export checks every tensor byte, PyTorch module-version metadata, strict model
loading and all operating-point runtime settings. SHA-256 is computed only after
all 202 files pass. The command can resume interrupted work; validation details
and original-file identities are saved in ignored
`build/state-dict-export-validation.json`.

- Examples: `CVPR25-LALIC/`, `ICCV25-HPCM/`, `ICLR23-EVC/`.
- Objectives, widths and quality labels remain explicit in existing filenames.
- ELIC Chandelier stays in `CVPR22-ELIC/chandelier/`.
- MLIC++ snapshots stay separate under `TOMM25-MLIC++/legacy-2023/` and `updated/`.
  The 2023 snapshot is not represented as a 2025 checkpoint release.
- The local FLIC implementation is displayed as FTIC, following its model card.
- TinyLIC uses `arXiv22-TinyLIC` following its author repository citation,
  rather than assigning an unverified conference.
- Journal issue years are used for QARV (`TPAMI24`) and iWave++ (`TPAMI22`).
  DeepHQ's article is TOMM 2026 (DOI: 10.1145/3773994). Its retained staging
  path is `TOMM25-DeepHQ`; publication labels come from the paper metadata.

The public `manifest.json` lists checkpoint names, sizes, objectives, compatible
configuration filenames, and operating points. It contains no source filesystem
paths or staging notes. Private source mappings remain in the ignored
`build/weight-release-manifest.json` outside the publication tree. The final exported-file SHA-256 values are included after validation.

The root and all method READMEs are rendered in English for model users by
`tools/release/write_readmes.py`. They describe publications, checkpoint coverage,
loading, evaluation protocols and attribution. They contain no machine paths or
staging instructions. Re-running the staging command preserves this public style.

Published `.caext.pth` files contain the direct state dictionary, without a
`state_dict` wrapper or management metadata. Constructor arguments and runtime
settings are in the public manifest; original source and conversion provenance
remain in local source artifacts and configuration cards. All parameter tensors,
entropy-coder buffers and PyTorch `_metadata` are preserved.

Re-running staging preserves recorded exports and hashes while rejecting changed
or unrelated files. Regenerate English cards and the public manifest with:

```sh
uv run --no-sync python -m tools.release.write_readmes
```

The seven superseded sources listed in `excluded_sources` stay outside the
release selection. Their original files remain intact. See
[historical artifact review](weight-release-exclusions.md).

## Public README structure

Method cards use: Paper and code (Publication, Title, Code), Checkpoints
(Checkpoint, Objective, Operating point, Parameters, Size), Load from Hugging Face, optional
Notes with model-specific facts, and License. Shared installation and API options
are documented once in the repository README. Configuration filenames and full
loading recipes remain in the manifest rather than repeating in the weight table.

Avoid generic reproduction disclaimers, speculative misuse reminders, loader
implementation narratives, repeated attribution paragraphs and empty sections.
Retain actionable dependencies, unsupported-file identities, measured rate gaps,
variant distinctions and actual license restrictions. Rate gaps are displayed
as operating-point/dataset/value tables rather than internal issue identifiers.

## Superseded files

The user confirmed that only the 202 current supported artifacts should be
published. Seven historical sources are excluded by `excluded_sources`; staging
removes only their matching publication links. All original files remain intact.
Current scope: 202 files in 31 method directories, all with loading recipes. See [historical artifact review](weight-release-exclusions.md).
