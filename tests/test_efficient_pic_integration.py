import argparse
import os

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from compressai.checkpoints import load_standard_model
from compressai.evaluation import batch as eval_v3
from compressai.model_config import expand_multi_run, instantiate_model, load_config
from tools.checkpoints.prepare import load_raw_checkpoint

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EFFICIENT_PIC_PLAN = (
    PROJECT_ROOT / "conf" / "plan" / "efficient-pic-progressive-mse.yaml"
)
LABELS = [
    "base",
    "q001",
    "q005",
    "q01",
    "q025",
    "q05",
    "q06",
    "q07",
    "q08",
    "q09",
    "q1",
    "q2",
    "q3",
    "q4",
    "q45",
    "q10",
]
ACCEPTED_KODAK_GAPS = {
    "q01": 3.084752201744,
    "q025": 3.219791748335,
    "q05": 3.166911829189,
    "q06": 3.391384778582,
    "q07": 3.612618123664,
    "q08": 3.817978864866,
    "q09": 4.008886564844,
    "q1": 4.189428157966,
    "q2": 3.608174983052,
    "q3": 3.50303517988,
    "q4": 3.568616667782,
    "q45": 3.750157206117,
    "q10": 3.834580371662,
}


def test_efficient_pic_card_is_one_progressive_mse_curve():
    config = load_config(EFFICIENT_PIC_PLAN)
    points = dict(expand_multi_run(config))

    assert config["id"] == "efficient-pic-progressive"
    assert config["card"]["objective"] == "mse"
    assert config["card"]["runtime"]["uv_group"] == "none"
    assert config["eval"]["required_device"] == "cuda"
    assert config["eval"]["input_multiple"] == 64
    assert config["eval"]["padding"] == "symmetric"
    assert config["eval"]["actual_coding_protocol"] == "standard"
    assert list(points) == LABELS
    assert [
        point["point"]["runtime"]["quality_index"] for point in points.values()
    ] == list(range(16))
    assert all(
        point["load"]["path"]
        == "weights/efficient-pic/efficient-pic-progressive-mse.caext.pth"
        for point in points.values()
    )
    assert all(point["load"]["prepare_pretrained"] for point in points.values())
    assert all("converter" not in point["prepare"] for point in points.values())
    assert all(
        point["prepare"]["source"]["safe_globals"] == ["argparse.Namespace"]
        for point in points.values()
    )


def test_efficient_pic_card_keeps_accepted_rate_gaps_card_local():
    config = load_config(EFFICIENT_PIC_PLAN)
    reproduction = config["card"]["reproduction"]
    acceptances = config["eval"]["rate_gap_acceptances"]

    assert reproduction["status"] == "integrated"
    assert reproduction["standard_batch"] == "complete-user-accepted-rate-boundary"
    assert reproduction["integrated_points"] == LABELS
    assert reproduction["remaining_points"] == []
    assert len(reproduction["known_issues"]) == 1
    issue = reproduction["known_issues"][0]
    assert issue["id"] == "estimated-actual-rate-consistency"
    assert issue["severity"] == "problem"
    assert issue["status"] == "user-accepted"
    assert issue["labels"] == list(ACCEPTED_KODAK_GAPS)
    assert issue["affected_datasets"] == {
        "Kodak": {
            label: {
                "observed_relative_gap_percent": expected_gap,
                "threshold_percent": 3.0,
            }
            for label, expected_gap in ACCEPTED_KODAK_GAPS.items()
        }
    }
    assert "only for this progressive MSE card" in issue["note"]
    assert set(acceptances) == set(ACCEPTED_KODAK_GAPS)
    for label, expected_gap in ACCEPTED_KODAK_GAPS.items():
        assert acceptances[label] == {
            "Kodak": {
                "observed_relative_gap_percent": expected_gap,
                "user_accepted": True,
                "issue": "progressive-prefix-transport-rate-overhead",
            }
        }


def test_efficient_pic_safe_checkpoint_loader_has_a_fixed_allowlist(tmp_path):
    checkpoint = tmp_path / "author-snapshot.pth.tar"
    torch.save(
        {
            "args": argparse.Namespace(model="pic"),
            "state_dict": {"weight": torch.ones(1)},
        },
        checkpoint,
    )

    loaded = load_raw_checkpoint(
        checkpoint, {"weights_only": True, "safe_globals": ["argparse.Namespace"]}
    )
    assert isinstance(loaded["args"], argparse.Namespace)
    assert torch.equal(loaded["state_dict"]["weight"], torch.ones(1))

    with pytest.raises(ValueError, match="unsupported names"):
        load_raw_checkpoint(
            checkpoint, {"weights_only": True, "safe_globals": ["os.system"]}
        )
    with pytest.raises(ValueError, match="only valid with weights_only"):
        load_raw_checkpoint(
            checkpoint,
            {"weights_only": False, "safe_globals": ["argparse.Namespace"]},
        )


def test_efficient_pic_raw_checkpoint_direct_strict_load_when_available():
    config = load_config(EFFICIENT_PIC_PLAN)
    point = dict(expand_multi_run(config))["base"]
    path = PROJECT_ROOT / point["prepare"]["source"]["path"]
    if not path.is_file():
        pytest.skip("Efficient-PIC raw checkpoint is unavailable")

    raw = load_raw_checkpoint(path, point["prepare"]["source"])
    model = instantiate_model(point).eval()
    result = model.load_state_dict(raw["state_dict"], strict=True)

    assert not result.missing_keys
    assert not result.unexpected_keys
    assert model.N == 192
    assert model.M == 640


def test_efficient_pic_standard_artifact_fresh_strict_load_when_available():
    config = load_config(EFFICIENT_PIC_PLAN)
    points = dict(expand_multi_run(config))
    standard = PROJECT_ROOT / points["base"]["load"]["path"]
    if not standard.is_file():
        pytest.skip("Efficient-PIC standard artifact is unavailable")

    for label, expected_quality_index in (("base", 0), ("q001", 1), ("q10", 15)):
        model = load_standard_model(points[label])
        assert model.N == 192
        assert model.M == 640
        assert model._quality_index == expected_quality_index


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="Efficient-PIC integration requires CUDA"
)
def test_efficient_pic_actual_progressive_round_trip_when_explicitly_enabled():
    if os.environ.get("EFFICIENT_PIC_INTEGRATION") != "1":
        pytest.skip("set EFFICIENT_PIC_INTEGRATION=1 to run the CUDA coding probe")

    config = load_config(EFFICIENT_PIC_PLAN)
    points = dict(expand_multi_run(config))
    image = torch.rand(1, 3, 64, 64, device="cuda")
    for label, expected_prefix_streams in (("q001", 1), ("q10", 15)):
        standard = PROJECT_ROOT / points[label]["load"]["path"]
        if not standard.is_file():
            pytest.skip(f"Efficient-PIC standard artifact is unavailable: {label}")
        model = load_standard_model(points[label]).cuda().eval()
        encoded = model.compress(image)
        decoded = model.decompress(encoded["strings"], encoded["shape"])["x_hat"]
        torch.cuda.synchronize()

        assert decoded.shape == image.shape
        assert torch.isfinite(decoded).all()
        assert len(encoded["strings"]["z"]) == 1
        assert len(encoded["strings"]["base"]) == 10
        assert len(encoded["strings"]["progressive"]) == expected_prefix_streams


def test_efficient_pic_card_dispatches_every_label_to_actual_and_estimate(monkeypatch):
    config = load_config(EFFICIENT_PIC_PLAN)
    points = eval_v3.card_points(config, None)
    calls = []

    class NoopModel(torch.nn.Module):
        def to(self, *args, **kwargs):
            return self

    def fake_evaluate_dataset_mode(model, config, dataset, mode, **kwargs):
        calls.append(
            (
                config["run_id"],
                config["point"]["runtime"]["quality_index"],
                dataset,
                mode,
            )
        )
        return {"metrics": {"payload_bpp": 1.0, "psnr": 30.0, "ms_ssim": 0.9}}

    monkeypatch.setattr(
        eval_v3, "resolve_eval_device", lambda requested, config: torch.device("cuda")
    )
    monkeypatch.setattr(
        eval_v3,
        "load_evaluation_model",
        lambda config, **kwargs: (
            NoopModel(),
            {"path": config["load"]["path"], "sha256": "test-artifact"},
        ),
    )
    monkeypatch.setattr(eval_v3, "evaluate_dataset_mode", fake_evaluate_dataset_mode)
    args = SimpleNamespace(device="cuda", max_images=None, verbose=False)
    datasets = ["Kodak", "CLIC20-pro-val", "Tecnick"]

    for label, point in points:
        eval_v3.evaluate_point(label, point, datasets, ("actual", "estimate"), args)

    assert len(calls) == len(LABELS) * len(datasets) * 2
    assert {run_id for run_id, _, _, _ in calls} == {"wacv2025-mse"}
    assert {quality_index for _, quality_index, _, _ in calls} == set(range(16))
    assert {mode for _, _, _, mode in calls} == {"actual", "estimate"}
