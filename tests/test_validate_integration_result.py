import pytest

from my.validate_integration_result import validate_source_result


def make_config():
    return {
        "id": "demo",
        "run_id": "q1",
        "model": {"type": "torch.nn.Identity"},
        "load": {"path": "standard.pth"},
        "prepare": {"source": {"path": "raw.pth", "sha256": "unused"}},
        "eval": {"datasets": {"Kodak": "unused"}},
    }


def make_source():
    return {
        "model_id": "demo",
        "reference_type": "author-source-rerun",
        "dataset": "Kodak",
        "labels": ["q1"],
        "points": {
            "q1": {
                "label": "q1",
                "run_id": "q1",
                "device": "cuda",
                "dataset": "Kodak",
                "num_images": 1,
                "state": {"exact": True, "mismatch_count": 0},
                "max_abs": {
                    "forward_reconstruction": 0.0,
                    "likelihood": 0.0,
                    "actual_reconstruction": 0.0,
                },
                "stream_mismatch_count": 0,
                "shape_mismatch_count": 0,
                "passed": True,
                "records": [
                    {
                        "file": "kodim01.png",
                        "forward_reconstruction_max_abs": 0.0,
                        "likelihood_max_abs": 0.0,
                        "actual_reconstruction_max_abs": 0.0,
                        "streams_equal": True,
                        "shape_equal": True,
                    }
                ],
            }
        },
    }


def validate(source):
    return validate_source_result(
        make_config(),
        source,
        require_reference_type="author-source-rerun",
        expected_files={"kodim01.png"},
        validate_hashes=False,
        validate_code_identity=False,
    )


def test_complete_exact_source_result_passes():
    summary = validate(make_source())

    assert summary["points"]["q1"]["passed_by"] == "exact"
    assert summary["points"]["q1"]["images"] == 1


def test_source_reference_type_is_not_inferred():
    source = make_source()
    source["reference_type"] = "official-model-zoo"

    with pytest.raises(RuntimeError, match="reference type mismatch"):
        validate(source)


def test_source_passed_field_cannot_hide_record_mismatch():
    source = make_source()
    point = source["points"]["q1"]
    point["records"][0]["streams_equal"] = False
    point["stream_mismatch_count"] = 1

    with pytest.raises(RuntimeError, match="recomputed source gate"):
        validate(source)


def test_source_summary_maximum_is_recomputed_from_records():
    source = make_source()
    source["points"]["q1"]["max_abs"]["likelihood"] = 0.1

    with pytest.raises(RuntimeError, match="maximum is inconsistent"):
        validate(source)
