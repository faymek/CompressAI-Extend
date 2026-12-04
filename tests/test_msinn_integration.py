import os

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from compressai.checkpoints import load_standard_model
from compressai.evaluation import batch as eval_v3
from compressai.model_config import expand_multi_run, instantiate_model, load_config

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MSINN_PLAN = PROJECT_ROOT / "conf" / "plan" / "msinn-vrlic-anchor8-mse.yaml"
MSINN_RAW = PROJECT_ROOT / "weights" / "raw" / "msinn" / "msinn_anchor8.pth.tar"
MSINN_STANDARD = PROJECT_ROOT / "weights" / "msinn" / "anchor8-mse.caext.pth"


def test_msinn_card_is_one_complete_anchor8_curve_without_extra_compute_dependencies():
    config = load_config(MSINN_PLAN)
    points = dict(expand_multi_run(config))

    assert config["id"] == "msinn-vrlic"
    assert config["card"]["objective"] == "mse"
    assert config["card"]["runtime"]["uv_group"] == "none"
    assert config["card"]["runtime"]["third_party_compute"] == "none"
    assert config["eval"]["required_device"] == "cuda"
    assert config["eval"]["input_multiple"] == 64
    assert config["eval"]["padding"] == "symmetric"
    assert config["eval"]["padding_mode"] == "constant"
    assert config["eval"]["metric_round_to_8bit"] is True
    assert config["eval"]["actual_coding_protocol"] == "standard"
    assert list(points) == [f"q{index}" for index in range(8)]
    assert {point["run_id"] for point in points.values()} == {"anchor8-mse"}
    assert {point["load"]["path"] for point in points.values()} == {
        "weights/msinn/anchor8-mse.caext.pth"
    }
    assert all(point["load"]["prepare_pretrained"] for point in points.values())
    assert all("converter" not in point["prepare"] for point in points.values())
    assert [point["point"]["runtime"]["qp_index"] for point in points.values()] == list(
        range(8)
    )


def test_msinn_raw_checkpoint_direct_strict_loads_when_available():
    if not MSINN_RAW.is_file():
        pytest.skip("MSINN anchor8 raw checkpoint is not available")

    config = load_config(MSINN_PLAN)
    point = dict(expand_multi_run(config))["q0"]
    raw = torch.load(MSINN_RAW, map_location="cpu", weights_only=True)
    model = instantiate_model(point).eval()
    result = model.load_state_dict(raw["state_dict"], strict=True)

    assert not result.missing_keys
    assert not result.unexpected_keys
    assert model.gain.shape == (8, 138, 1, 1)
    assert model.gaussian_conditional.quantized_cdf.numel() == 0


def test_msinn_runtime_qp_configuration_is_non_state_and_bounded():
    from compressai.models.base import CompressionModel
    from compressai.models.msinn import MSINN

    model = MSINN()
    assert isinstance(model, CompressionModel)
    model.configure_runtime({"qp_index": 7})
    assert model._qp_index == 7
    with pytest.raises(ValueError, match="qp_index"):
        model.configure_runtime({"qp_index": 8})
    with pytest.raises(ValueError, match="only"):
        model.configure_runtime({"qp_index": 0, "lambda": 0.0018})


def test_msinn_updated_cdf_state_fresh_strict_loads_when_raw_is_available():
    if not MSINN_RAW.is_file():
        pytest.skip("MSINN anchor8 raw checkpoint is not available")

    from compressai.models.msinn import MSINN

    raw = torch.load(MSINN_RAW, map_location="cpu", weights_only=True)
    first = MSINN().eval()
    first.load_state_dict(raw["state_dict"], strict=True)
    assert first.update(force=True)

    second = MSINN().eval()
    result = second.load_state_dict(first.state_dict(), strict=True)

    assert not result.missing_keys
    assert not result.unexpected_keys
    assert second.gaussian_conditional.quantized_cdf.shape == (64, 3133)
    assert second.gaussian_conditional.scale_table.shape == (64,)


def test_msinn_standard_artifact_fresh_strict_loads_when_available():
    if not MSINN_STANDARD.is_file():
        pytest.skip("MSINN standard artifact is not available")

    config = load_config(MSINN_PLAN)
    point = dict(expand_multi_run(config))["q7"]
    model = load_standard_model(point)

    assert model._qp_index == 7
    assert model.gaussian_conditional.quantized_cdf.shape[0] == 64


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="MSINN integration requires CUDA"
)
def test_msinn_standard_artifact_actual_rans_round_trip_when_explicitly_enabled():
    if os.environ.get("MSINN_INTEGRATION") != "1":
        pytest.skip("set MSINN_INTEGRATION=1 to run the MSINN CUDA coding probe")
    if not MSINN_STANDARD.is_file():
        pytest.skip("MSINN standard artifact is not available")

    config = load_config(MSINN_PLAN)
    point = dict(expand_multi_run(config))["q0"]
    model = load_standard_model(point).cuda().eval()
    image = torch.rand(1, 3, 64, 64, device="cuda")
    encoded = model.compress(image)
    decoded = model.decompress(encoded["strings"], encoded["shape"])["x_hat"]
    torch.cuda.synchronize()

    assert decoded.shape == image.shape
    assert torch.isfinite(decoded).all()
    assert len(encoded["strings"]) == 1
    assert len(encoded["strings"][0]) == 1


def test_msinn_card_dispatches_every_label_to_actual_and_estimate(monkeypatch):
    config = load_config(MSINN_PLAN)
    points = eval_v3.card_points(config, None)
    calls = []

    class NoopModel(torch.nn.Module):
        def to(self, *args, **kwargs):
            return self

    def fake_evaluate_dataset_mode(model, config, dataset, mode, **kwargs):
        calls.append(
            (
                config["run_id"],
                config["point"]["runtime"]["qp_index"],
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

    assert len(calls) == len(points) * len(datasets) * 2
    assert {run_id for run_id, _, _, _ in calls} == {"anchor8-mse"}
    assert {mode for _, _, _, mode in calls} == {"actual", "estimate"}
    assert {qp_index for _, qp_index, _, _ in calls} == set(range(8))
