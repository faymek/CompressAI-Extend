# Third-party notices

The root [LICENSE](../LICENSE) applies to the upstream CompressAI code.
Integrated implementations retain their own terms. The [model coverage table](model-test-coverage.md)
records code permission and checkpoint redistribution separately, with pinned
source revisions in its [JSON record](model-test-coverage.json).

## Retained license files

| Method | License and notice files |
| --- | --- |
| CVPR20-Cheng2020-Attention | [LICENSE](../LICENSE) |
| CVPR22-DPICT | [licenses/Apache-2.0-LICENSE](../licenses/Apache-2.0-LICENSE), [licenses/DPICT-NOTICE](../licenses/DPICT-NOTICE) |
| CVPR22-ELIC | [LICENSE](../LICENSE) |
| CVPR22-STF | [licenses/Apache-2.0-LICENSE](../licenses/Apache-2.0-LICENSE) |
| CVPR23-TCM | [licenses/TCM-LICENSE](../licenses/TCM-LICENSE) |
| CVPR25-DCAE | [licenses/DCAE-LICENSE](../licenses/DCAE-LICENSE) |
| CVPR25-LALIC | [licenses/TCM-LICENSE](../licenses/TCM-LICENSE), [licenses/Apache-2.0-LICENSE](../licenses/Apache-2.0-LICENSE) |
| CVPR26-DCVC-UF-Intra | [licenses/Microsoft-LICENSE](../licenses/Microsoft-LICENSE), [licenses/Microsoft-NOTICE](../licenses/Microsoft-NOTICE) |
| CVPR26-GLIC | [third_party/glic/LICENSE](../third_party/glic/LICENSE) |
| ICCV25-HPCM | [compressai/models/_hpcm_legacy/LICENSE](../compressai/models/_hpcm_legacy/LICENSE) |
| ICIP23-QVRF | [licenses/QRAF-LICENSE](../licenses/QRAF-LICENSE), [licenses/QRAF-NOTICE](../licenses/QRAF-NOTICE) |
| ICIP24-pWave++ | [licenses/pWave-LICENSE](../licenses/pWave-LICENSE) |
| ICLR18-ScaleHyperprior | [LICENSE](../LICENSE) |
| ICLR23-EVC | [licenses/Microsoft-LICENSE](../licenses/Microsoft-LICENSE), [licenses/Microsoft-NOTICE](../licenses/Microsoft-NOTICE) |
| ICLR24-FTIC | [LICENSE](../LICENSE) |
| ICLR25-AuxT | [licenses/AuxT-LICENSE](../licenses/AuxT-LICENSE), [licenses/TCM-LICENSE](../licenses/TCM-LICENSE) |
| MM21-InvCompress | [licenses/Apache-2.0-LICENSE](../licenses/Apache-2.0-LICENSE), [licenses/InvCompress-NOTICE](../licenses/InvCompress-NOTICE) |
| NeurIPS18-JointAutoregressiveHyperprior | [LICENSE](../LICENSE) |
| NeurIPS24-CCA | [licenses/CCA-LICENSE](../licenses/CCA-LICENSE) |
| TOMM25-DeepHQ | [licenses/DeepHQ-LICENSE](../licenses/DeepHQ-LICENSE) |
| TOMM25-MLIC++ | [licenses/Apache-2.0-LICENSE](../licenses/Apache-2.0-LICENSE) |
| TPAMI22-iWave++ | [licenses/iWave-COPYING](../licenses/iWave-COPYING), [licenses/Nayuki-LICENSE](../licenses/Nayuki-LICENSE) |
| VCIP25-FlashGMM | [licenses/FlashGMM-LICENSE](../licenses/FlashGMM-LICENSE) |
| WACV25-EfficientPIC | [licenses/EfficientPIC-LICENSE](../licenses/EfficientPIC-LICENSE) |
| arXiv22-TinyLIC | [licenses/Apache-2.0-LICENSE](../licenses/Apache-2.0-LICENSE), [compressai/ops/_tinylic_natten/LICENSE](../compressai/ops/_tinylic_natten/LICENSE) |

The bundled rANS implementation retains [its original license](../third_party/ryg_rans/LICENSE).
Source-file headers identify modifications and upstream authors. Apache-2.0
text is shared by components with identical license text; InvCompress and
Microsoft NOTICE files are retained separately.

## Unresolved scope

- Seven method groups have no code license located at the reviewed revision:
  CMIC, ELIC Chandelier, FTIC, Entroformer, WeConvene, MambaIC and MSINN.
- DPICT has Apache-2.0 headers in its main/post model files; remaining scope is unresolved.
- QARV states noncommercial use without specifying redistribution.
- DeepHQ permits research/noncommercial modification and distribution under
  its retained terms. Actual coding separately imports GPLv3 torchac 0.9.3;
  combined-distribution scope remains under review.
- For 189 checkpoints, the applicable weight-license scope is unconfirmed.
  The 13 iWave++ files have a conditional package-scope interpretation of the
  bundled COPYING terms, not an express model-specific grant. Their publication
  directory retains COPYING.

These are local candidates. Retaining a license file does not resolve an
unclear grant. No method or original checkpoint was removed in this review.

The [declaration inventory](third-party-inventory.json) reflects model-card
metadata; it is separate from the source-level review above. Refresh it with:

```sh
uv run --group eval python -m tools.release.inventory
uv run --group eval python -m tools.release.inventory --check
```
