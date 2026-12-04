# Third-party sources and redistribution review

The root `LICENSE` preserves the upstream CompressAI BSD-3-Clause-Clear terms.
It does not override the terms of third-party implementations or checkpoints.
An integration status or successful benchmark is not redistribution approval.

The generated [inventory](third-party-inventory.json) records each local model
card's source URL, pinned revision, declared code license and review status.
It is a **declaration inventory**, not a verified license matrix. Weight
redistribution remains unreviewed independently of code licenses.

Refresh and check it with:

```sh
uv run --group eval python -m tools.release.inventory
uv run --group eval python -m tools.release.inventory --check
```

## Review priorities

- MSINN, CMIC, MambaIC, WeConvene, FLIC and ELIC Chandelier have missing or
  unclear license declarations in their current cards. Keep them out of a
  public release candidate until source-level permissions are resolved.
- QARV's card declares non-commercial use. `compressai/models/qarv.py` currently
  carries an InterDigital BSD header; the source derivation and notice need
  review before that header can be relied on for redistribution.
- DeepHQ explicitly carries research/non-commercial restrictions. Its retained
  terms are in [DeepHQ-LICENSE](../licenses/DeepHQ-LICENSE). Do not describe the
  full repository as uniformly permissively licensed.
- DPICT records no root LICENSE at the audited source revision and historical
  Apache headers. Review the actual reused files individually.
- MIT, Apache and BSD labels also need their full copyright notices and
  conditions checked against the exact imported files. A link alone does not
  establish that required notices were retained.

Other retained notices include `third_party/ryg_rans/LICENSE`,
`third_party/glic/LICENSE`, `compressai/models/_hpcm_legacy/LICENSE`, and
`compressai/ops/_tinylic_natten/LICENSE`. This list is not a claim of completeness.

## Close one model's review

Record the pinned source revision, imported file mapping, complete source
license/NOTICE locations, modifications and preserved attribution. Separately
record checkpoint origin, hash, download terms and redistribution conditions.
Then decide whether it belongs in the first public subset.

No model has been removed as part of this inventory. If an implementation must
be excluded, removing it from the latest tree alone does not remove its earlier
Git history; prepare and scan the actual public candidate refs as well.
