import os

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from compressai.checkpoints import load_standard_model
from compressai.evaluation import batch as eval_v3
from compressai.model_config import expand_multi_run, instantiate_model, load_config
from compressai.models import QVRF as PublicQVRF
from compressai.models.qvrf import QVRF

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PLAN = PROJECT_ROOT / "conf" / "plan" / "qvrf-cheng2020-discrete-mse.yaml"


def test_qvrf_card_is_one_discrete_mse_curve_with_shared_artifact():
    config = load_config(PLAN)
    points = dict(expand_multi_run(config))

    assert config["id"] == "qvrf"
    assert config["run_id"] == "cheng2020-discrete-mse"
    assert config["card"]["objective"] == "mse"
    assert config["card"]["runtime"]["uv_group"] == "none"
    assert config["card"]["runtime"]["third_party_compute"] == "none"
    assert config["card"]["reproduction"]["status"] == "integrated"
    assert config["card"]["reproduction"]["standard_batch"] == {
        "status": "complete",
        "result": "results/qvrf-cheng2020-discrete-mse.json",
        "sha256": "3a7ed9ab98e2b84fc77b99366ac1643e7a70fae96d773ca890d00f646b8955fb",
        "records": 2640,
    }
    assert config["card"]["reproduction"]["integrated_points"] == [
        f"q{index}" for index in range(8)
    ]
    assert config["card"]["reproduction"]["remaining_points"] == []
    assert PublicQVRF is QVRF
    assert config["eval"]["required_device"] == "cuda"
    assert config["eval"]["input_multiple"] == 64
    assert config["eval"]["padding"] == "symmetric"
    assert config["eval"]["actual_coding_protocol"] == "standard"
    assert list(points) == [f"q{index}" for index in range(8)]
    assert [point["point"]["runtime"] for point in points.values()] == [
        {"index": index} for index in range(8)
    ]
    assert {point["run_id"] for point in points.values()} == {"cheng2020-discrete-mse"}
    assert {point["load"]["path"] for point in points.values()} == {
        "weights/qvrf/cheng2020-discrete-mse.caext.pth"
    }
    assert all(point["load"]["prepare_pretrained"] for point in points.values())
    assert all("converter" not in point["prepare"] for point in points.values())


def test_qvrf_raw_checkpoint_direct_strict_load_when_available():
    config = load_config(PLAN)
    point = dict(expand_multi_run(config))["q0"]
    raw_path = PROJECT_ROOT / point["prepare"]["source"]["path"]
    if not raw_path.is_file():
        pytest.skip("QVRF raw checkpoint is unavailable")

    raw = torch.load(raw_path, map_location="cpu", weights_only=True)
    model = instantiate_model(point).eval()
    result = model.load_state_dict(raw, strict=True)

    assert isinstance(model, QVRF)
    assert not result.missing_keys
    assert not result.unexpected_keys
    assert model.N == 192
    assert model.levels == 8
    assert model.Gain.shape == (8,)


def test_qvrf_runtime_is_discrete_only():
    model = QVRF()
    model.configure_runtime({"index": 7})
    assert model.rate_index == 7
    with pytest.raises(ValueError, match="Unsupported QVRF runtime keys"):
        model.configure_runtime({"factor": 1.0})
    with pytest.raises(ValueError, match="must be in"):
        model.configure_runtime({"index": 8})


def test_qvrf_standard_artifact_fresh_strict_load_when_available():
    config = load_config(PLAN)
    points = dict(expand_multi_run(config))
    standard = PROJECT_ROOT / points["q0"]["load"]["path"]
    if not standard.is_file():
        pytest.skip("QVRF standard artifact is unavailable")

    q0 = load_standard_model(points["q0"])
    q7 = load_standard_model(points["q7"])
    assert isinstance(q0, QVRF)
    assert q0.rate_index == 0
    assert q7.rate_index == 7


@pytest.mark.skipif(not torch.cuda.is_available(), reason="QVRF coding requires CUDA")
def test_qvrf_actual_rans_round_trip_when_explicitly_enabled():
    if os.environ.get("QVRF_INTEGRATION") != "1":
        pytest.skip("set QVRF_INTEGRATION=1 to run the CUDA coding probe")

    config = load_config(PLAN)
    points = dict(expand_multi_run(config))
    standard = PROJECT_ROOT / points["q0"]["load"]["path"]
    if not standard.is_file():
        pytest.skip("QVRF standard artifact is unavailable")

    for label in ("q0", "q7"):
        model = load_standard_model(points[label]).cuda().eval()
        image = torch.rand(1, 3, 64, 64, device="cuda")
        encoded = model.compress(image)
        decoded = model.decompress(encoded["strings"], encoded["shape"])["x_hat"]
        torch.cuda.synchronize()

        assert decoded.shape == image.shape
        assert torch.isfinite(decoded).all()
        assert len(encoded["strings"]) == 2
        assert all(len(stream) == 1 for stream in encoded["strings"])


def test_qvrf_card_dispatches_every_label_to_actual_and_estimate(monkeypatch):
    config = load_config(PLAN)
    points = eval_v3.card_points(config, None)
    calls = []

    class NoopModel(torch.nn.Module):
        def to(self, *args, **kwargs):
            return self

    def fake_evaluate_dataset_mode(model, config, dataset, mode, **kwargs):
        calls.append((config["run_id"], config["point"]["runtime"], dataset, mode))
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

    assert len(calls) == len(points) * len(datasets) * 2
    assert {run_id for run_id, _, _, _ in calls} == {"cheng2020-discrete-mse"}
    assert {tuple(runtime.items()) for _, runtime, _, _ in calls} == {
        (("index", index),) for index in range(8)
    }
    assert {mode for _, _, _, mode in calls} == {"actual", "estimate"}
