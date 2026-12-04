import os

from pathlib import Path
from types import SimpleNamespace

import pytest
import tomllib
import torch

from compressai.checkpoints import load_standard_model
from compressai.evaluation import batch as eval_v3
from compressai.model_config import expand_multi_run, load_config
from compressai.models.pwave import PWavePlusPlus

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PLAN = PROJECT_ROOT / "conf" / "plan" / "pwave-plus-plus-mse-variable-rate.yaml"


def test_pwave_card_is_one_twenty_one_point_cuda_curve_without_converter():
    config = load_config(PLAN)
    points = dict(expand_multi_run(config))

    assert config["id"] == "pwave-plus-plus"
    assert config["card"]["objective"] == "mse"
    assert config["card"]["reproduction"]["status"] == "integrated"
    assert config["eval"]["required_device"] == "cuda"
    assert config["eval"]["input_multiple"] == 64
    assert config["eval"]["actual_coding_protocol"] == "standard"
    assert list(points) == [f"q{index}" for index in range(21)]
    assert {point["load"]["path"] for point in points.values()} == {
        "weights/pwave/pwave-plus-plus-mse-variable-rate.caext.pth"
    }
    assert all(point["load"]["prepare_pretrained"] for point in points.values())
    assert all("converter" not in point["prepare"] for point in points.values())
    assert {point["point"]["runtime"]["q_index"] for point in points.values()} == set(
        range(21)
    )
    assert all(
        point["prepare"]["source"]["state_dict_key"] is None
        for point in points.values()
    )

    with (PROJECT_ROOT / "pyproject.toml").open("rb") as handle:
        pyproject = tomllib.load(handle)
    assert "lic-pwave" in pyproject["dependency-groups"]
    assert "pwave" in pyproject["project"]["optional-dependencies"]
    assert "timm" in " ".join(pyproject["dependency-groups"]["lic-pwave"])


def test_pwave_runtime_and_cdf_state_are_model_local():
    model = PWavePlusPlus()

    model.configure_runtime({"q_index": 20})
    assert model._q_index == 20
    with pytest.raises(ValueError, match="q_index"):
        model.configure_runtime({"q_index": 21})
    with pytest.raises(ValueError, match="only q_index"):
        model.configure_runtime({"q_index": 1, "unexpected": 2})

    assert model.update(force=True)
    state = model.state_dict()
    reloaded = PWavePlusPlus()
    result = reloaded.load_state_dict(state, strict=True)

    assert not result.missing_keys
    assert not result.unexpected_keys
    assert reloaded._pwave_quantized_cdf.shape[0] == 256
    assert reloaded._pwave_cdf_length.shape == (256,)
    assert reloaded._pwave_offset.shape == (256,)


def test_pwave_raw_state_dict_direct_strict_loads_when_available():
    point = dict(expand_multi_run(load_config(PLAN)))["q0"]
    source = PROJECT_ROOT / point["prepare"]["source"]["path"]
    if not source.is_file():
        pytest.skip("pWave++ raw checkpoint is unavailable")

    raw = torch.load(source, map_location="cpu", weights_only=True)
    model = PWavePlusPlus()
    result = model.load_state_dict(raw, strict=True)

    assert not result.missing_keys
    assert not result.unexpected_keys
    assert len(raw) == 1042
    torch.testing.assert_close(
        model.QP[:, 0, 0, 0], torch.tensor([0.02257473394, 0.09439088404])
    )


def test_pwave_standard_artifact_fresh_strict_loads_when_available():
    point = dict(expand_multi_run(load_config(PLAN)))["q10"]
    artifact = PROJECT_ROOT / point["load"]["path"]
    if not artifact.is_file():
        pytest.skip("pWave++ standard artifact is unavailable")

    loaded = load_standard_model(point)

    assert isinstance(loaded, PWavePlusPlus)
    assert loaded._q_index == 10
    assert not loaded.training


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="pWave++ coding requires CUDA"
)
def test_pwave_actual_rans_round_trip_when_explicitly_enabled():
    if os.environ.get("PWAVE_INTEGRATION") != "1":
        pytest.skip("set PWAVE_INTEGRATION=1 to run the CUDA coding probe")

    model = PWavePlusPlus().cuda().eval()
    model.update(force=True)
    model.configure_runtime({"q_index": 10})
    image = torch.rand(1, 3, 64, 64, device="cuda")
    with torch.inference_mode():
        encoded = model.compress(image)
        decoded = model.decompress(encoded["strings"], encoded["shape"])["x_hat"]
    torch.cuda.synchronize()

    assert len(encoded["strings"]) == 1
    assert isinstance(encoded["strings"][0], bytes)
    assert encoded["shape"] == {
        "height": 64,
        "width": 64,
        "channels": 3,
        "q_index": 10,
    }
    assert decoded.shape == image.shape
    assert torch.isfinite(decoded).all()


def test_pwave_card_dispatches_every_label_to_actual_and_estimate(monkeypatch):
    config = load_config(PLAN)
    points = eval_v3.card_points(config, None)
    calls = []

    class NoopModel(torch.nn.Module):
        def to(self, *args, **kwargs):
            return self

    def fake_evaluate_dataset_mode(model, config, dataset, mode, **kwargs):
        calls.append((config["point"]["runtime"]["q_index"], dataset, mode))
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

    assert len(calls) == 21 * len(datasets) * 2
    assert {q_index for q_index, _, _ in calls} == set(range(21))
    assert {mode for _, _, mode in calls} == {"actual", "estimate"}
