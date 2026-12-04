import pytest

from compressai.evaluation.batch import (
    assert_finite_tree,
    card_datasets,
    compact_summary,
    relative_rate_gap_percent,
)


def test_rate_gap_uses_actual_payload_as_denominator():
    assert relative_rate_gap_percent(0.97, 1.0) == pytest.approx(3.0)


def test_finite_tree_rejects_nested_nonfinite_value():
    with pytest.raises(RuntimeError, match="Non-finite"):
        assert_finite_tree({"records": [{"bpp": float("nan")}]}, "result")


def test_card_datasets_default_to_declared_order():
    config = {"eval": {"datasets": {"Kodak": "a", "Tecnick": "b"}}}
    assert card_datasets(config, None) == ["Kodak", "Tecnick"]


def test_card_datasets_reject_unknown_name():
    config = {"eval": {"datasets": {"Kodak": "a"}}}
    with pytest.raises(KeyError, match="Unknown datasets"):
        card_datasets(config, ["CLIC"])


def test_compact_summary_preserves_failed_mode_and_later_point():
    result = {
        "points": {
            "q1": {
                "device": "cuda",
                "datasets": {
                    "Kodak": {
                        "actual": {
                            "status": "failed",
                            "error_type": "RuntimeError",
                            "error": "non-finite",
                        },
                        "estimate": {"metrics": {"payload_bpp": 0.1}},
                    }
                },
            },
            "q2": {
                "status": "failed",
                "error_type": "ValueError",
                "error": "bad artifact",
            },
        }
    }

    summary = compact_summary(result)

    assert summary["q1"]["datasets"]["Kodak"]["actual"]["status"] == "failed"
    assert summary["q1"]["datasets"]["Kodak"]["estimate"]["payload_bpp"] == 0.1
    assert summary["q2"]["status"] == "failed"
