import pytest

from my.eval_v3 import relative_rate_gap_percent
from my.model_zoo import sha256_file
from my.validate_eval_v3_result import validate_result


def make_config():
    return {
        "id": "demo",
        "run_id": "q1",
        "model": {"type": "torch.nn.Identity"},
        "load": {"path": "unused.pth"},
        "eval": {
            "estimated_actual_rate_gap_tolerance_percent": 3.0,
            "datasets": {"Kodak": "unused"},
        },
    }


def make_result():
    actual_bpp = 1.0
    estimated_bpp = 0.99
    gap = relative_rate_gap_percent(estimated_bpp, actual_bpp)

    def mode(name, bpp):
        return {
            "mode": name,
            "device": "cuda:0",
            "num_images": 1,
            "metrics": {"payload_bpp": bpp, "psnr": 30.0, "ms_ssim": 0.9},
            "records": [
                {
                    "file": "kodim01.png",
                    "payload_bpp": bpp,
                    "psnr": 30.0,
                    "ms_ssim": 0.9,
                }
            ],
        }

    return {
        "model_id": "demo",
        "labels": ["q1"],
        "datasets": ["Kodak"],
        "modes": ["actual", "estimate"],
        "max_images": None,
        "points": {
            "q1": {
                "run_id": "q1",
                "model": {"type": "torch.nn.Identity"},
                "device": "cuda:0",
                "datasets": {
                    "Kodak": {
                        "actual": mode("actual", actual_bpp),
                        "estimate": mode("estimate", estimated_bpp),
                        "rate_consistency": {
                            "estimated_bpp": estimated_bpp,
                            "actual_payload_bpp": actual_bpp,
                            "relative_gap_percent": gap,
                            "tolerance_percent": 3.0,
                            "passed": True,
                        },
                    }
                },
            }
        },
    }


EXPECTED_FILES = {"Kodak": {"kodim01.png"}}


def test_complete_result_passes_and_returns_recomputed_summary():
    summary = validate_result(
        make_config(),
        make_result(),
        expected_files=EXPECTED_FILES,
        validate_artifacts=False,
    )

    assert summary["q1"]["Kodak"]["images"] == 1
    assert summary["q1"]["Kodak"]["gap_percent"] == pytest.approx(1.0)


def test_partial_card_result_is_rejected():
    result = make_result()
    result["labels"].append("q2")

    with pytest.raises(RuntimeError, match="complete card"):
        validate_result(
            make_config(),
            result,
            expected_files=EXPECTED_FILES,
            validate_artifacts=False,
        )


def test_non_finite_record_is_rejected():
    result = make_result()
    result["points"]["q1"]["datasets"]["Kodak"]["actual"]["records"][0]["psnr"] = float(
        "nan"
    )

    with pytest.raises(RuntimeError, match="Non-finite"):
        validate_result(
            make_config(),
            result,
            expected_files=EXPECTED_FILES,
            validate_artifacts=False,
        )


def test_recomputed_rate_gap_must_pass_card_tolerance():
    result = make_result()
    dataset = result["points"]["q1"]["datasets"]["Kodak"]
    dataset["estimate"]["metrics"]["payload_bpp"] = 0.9
    dataset["estimate"]["records"][0]["payload_bpp"] = 0.9
    dataset["rate_consistency"].update(
        estimated_bpp=0.9,
        relative_gap_percent=10.0,
        passed=True,
    )

    with pytest.raises(RuntimeError, match="exceeds"):
        validate_result(
            make_config(),
            result,
            expected_files=EXPECTED_FILES,
            validate_artifacts=False,
        )


def test_explicit_card_local_rate_gap_acceptance_marks_a_problem():
    config = make_config()
    result = make_result()
    dataset = result["points"]["q1"]["datasets"]["Kodak"]
    dataset["estimate"]["metrics"]["payload_bpp"] = 0.9
    dataset["estimate"]["records"][0]["payload_bpp"] = 0.9
    dataset["rate_consistency"].update(
        estimated_bpp=0.9,
        relative_gap_percent=10.0,
        passed=False,
    )
    config["eval"]["rate_gap_acceptances"] = {
        "q1": {
            "Kodak": {
                "observed_relative_gap_percent": 10.0,
                "user_accepted": True,
                "issue": "known-source-rate-consistency-gap",
            }
        }
    }

    summary = validate_result(
        config, result, expected_files=EXPECTED_FILES, validate_artifacts=False
    )

    assert summary["q1"]["Kodak"]["rate_gap_status"] == "user-accepted-problem"
    assert summary["q1"]["Kodak"]["rate_gap_issue"] == (
        "known-source-rate-consistency-gap"
    )


def test_rate_gap_acceptance_must_match_the_observed_gap_exactly():
    config = make_config()
    result = make_result()
    dataset = result["points"]["q1"]["datasets"]["Kodak"]
    dataset["estimate"]["metrics"]["payload_bpp"] = 0.9
    dataset["estimate"]["records"][0]["payload_bpp"] = 0.9
    dataset["rate_consistency"].update(
        estimated_bpp=0.9,
        relative_gap_percent=10.0,
        passed=False,
    )
    config["eval"]["rate_gap_acceptances"] = {
        "q1": {
            "Kodak": {
                "observed_relative_gap_percent": 9.9,
                "user_accepted": True,
                "issue": "known-source-rate-consistency-gap",
            }
        }
    }

    with pytest.raises(RuntimeError, match="does not match"):
        validate_result(
            config, result, expected_files=EXPECTED_FILES, validate_artifacts=False
        )


def test_aggregate_bpp_must_equal_per_image_macro_average():
    result = make_result()
    result["points"]["q1"]["datasets"]["Kodak"]["actual"]["metrics"]["payload_bpp"] = (
        0.95
    )

    with pytest.raises(RuntimeError, match="per-image macro average"):
        validate_result(
            make_config(),
            result,
            expected_files=EXPECTED_FILES,
            validate_artifacts=False,
        )


def test_artifact_path_and_sha256_are_revalidated(tmp_path):
    artifact = tmp_path / "standard.pth"
    artifact.write_bytes(b"standard checkpoint fixture")
    config = make_config()
    config["load"]["path"] = str(artifact)
    result = make_result()
    result["points"]["q1"]["artifact"] = {
        "path": str(artifact),
        "sha256": sha256_file(artifact),
    }

    validate_result(config, result, expected_files=EXPECTED_FILES)
    result["points"]["q1"]["artifact"]["sha256"] = "stale"

    with pytest.raises(RuntimeError, match="SHA-256"):
        validate_result(config, result, expected_files=EXPECTED_FILES)
