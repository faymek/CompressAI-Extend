from __future__ import annotations

import pytest
import torch

from tools.reproduction.verify_tcm_author_source import canonical_likelihoods


def test_canonical_likelihoods_accepts_native_keys() -> None:
    y = torch.ones(1)
    z = torch.zeros(1)
    assert canonical_likelihoods({"y": y, "z": z}, "native") == {"y": y, "z": z}


def test_canonical_likelihoods_accepts_released_suffix_keys() -> None:
    y = torch.ones(1)
    z = torch.zeros(1)
    assert canonical_likelihoods(
        {"y_likelihoods": y, "z_likelihoods": z},
        "released",
    ) == {"y": y, "z": z}


def test_canonical_likelihoods_rejects_non_mapping() -> None:
    with pytest.raises(TypeError, match="must be a mapping"):
        canonical_likelihoods(torch.ones(1), "invalid")


def test_canonical_likelihoods_rejects_alias_collision() -> None:
    with pytest.raises(RuntimeError, match="Duplicate canonical likelihood key"):
        canonical_likelihoods(
            {"y": torch.ones(1), "y_likelihoods": torch.ones(1)},
            "collision",
        )
