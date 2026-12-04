import os

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from compressai.checkpoints import load_standard_model
from compressai.evaluation import batch as eval_v3
from compressai.model_config import expand_multi_run, instantiate_model, load_config
from compressai.models import EVC as PublicEVC
from compressai.models.evc import EVC

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PLAN = PROJECT_ROOT / "conf" / "plan" / "evc-ll-mse.yaml"
RAW = PROJECT_ROOT / "weights" / "raw" / "evc" / "EVC_LL.pth.tar"


def test_evc_card_is_one_four_anchor_mse_curve_with_an_isolated_source_group():
    config = load_config(PLAN)
    points = dict(expand_multi_run(config))

    assert config["id"] == "evc-ll"
    assert config["run_id"] == "mse-r0-r3"
    assert config["card"]["objective"] == "mse"
    assert config["card"]["runtime"]["uv_group"] == "none"
    assert config["card"]["runtime"]["third_party_compute"].startswith("none")
    assert config["card"]["reproduction"]["status"] == "integrated"
    assert config["card"]["reproduction"]["standard_batch"] == {
        "status": "complete",
        "result": "results/evc-ll-mse-r0-r3.json",
        "sha256": "92906ed7200c7ca1e385e9f5f246752ae68cea2271105d8688a258e429b093da",
        "records": 1320,
    }
    assert config["eval"]["required_device"] == "cuda"
    assert config["eval"]["input_multiple"] == 64
    assert config["eval"]["padding"] == "trailing"
    assert config["eval"]["padding_mode"] == "constant"
    assert config["eval"]["actual_coding_protocol"] == "standard"
    assert list(points) == ["r0", "r1", "r2", "r3"]
    assert [point["point"]["runtime"] for point in points.values()] == [
        {"index": index} for index in range(4)
    ]
    assert {point["load"]["path"] for point in points.values()} == {
        "weights/evc/evc-ll-mse-r0-r3.caext.pth"
    }
    assert all(point["load"]["prepare_pretrained"] for point in points.values())
    assert all("converter" not in point["prepare"] for point in points.values())
    assert PublicEVC is EVC


def test_evc_raw_checkpoint_strict_loads_without_a_converter_when_available():
    if not RAW.is_file():
        pytest.skip("EVC LL raw checkpoint is unavailable")

    config = dict(expand_multi_run(load_config(PLAN)))["r0"]
    raw = torch.load(RAW, map_location="cpu", weights_only=True)["state_dict"]
    model = instantiate_model(config).eval()
    result = model.load_state_dict(raw, strict=True)

    assert isinstance(model, EVC)
    assert not result.missing_keys
    assert not result.unexpected_keys
    assert model.N == 192
    assert model.anchor_num == 4
    assert model.q_scale.reshape(-1).tolist() == pytest.approx(
        [1.080702901, 0.835643888, 0.643058896, 0.500006199]
    )


def test_evc_update_state_fresh_strict_loads_when_raw_is_available():
    if not RAW.is_file():
        pytest.skip("EVC LL raw checkpoint is unavailable")

    raw = torch.load(RAW, map_location="cpu", weights_only=True)["state_dict"]
    model = EVC().eval()
    model.load_state_dict(raw, strict=True)
    assert model.update(force=True)

    state = model.state_dict()
    fresh = EVC().eval()
    result = fresh.load_state_dict(state, strict=True)

    assert not result.missing_keys
    assert not result.unexpected_keys
    assert state["_z_quantized_cdf"].shape == (192, 103)
    assert state["_gaussian_quantized_cdf"].shape == (256, 103)


def test_evc_runtime_selects_only_checkpoint_anchors():
    model = EVC()
    model.configure_runtime({"index": 3})
    assert model.rate_index == 3
    with pytest.raises(ValueError, match="Unsupported EVC runtime keys"):
        model.configure_runtime({"q_scale": 1.0})
    with pytest.raises(ValueError, match="must be in"):
        model.configure_runtime({"index": 4})


def test_evc_standard_artifact_fresh_strict_load_when_available():
    points = dict(expand_multi_run(load_config(PLAN)))
    standard = PROJECT_ROOT / points["r0"]["load"]["path"]
    if not standard.is_file():
        pytest.skip("EVC standard artifact is unavailable")

    r0 = load_standard_model(points["r0"])
    r3 = load_standard_model(points["r3"])
    assert isinstance(r0, EVC)
    assert r0.rate_index == 0
    assert r3.rate_index == 3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="EVC coding requires CUDA")
def test_evc_actual_rans_round_trip_when_explicitly_enabled():
    if os.environ.get("EVC_INTEGRATION") != "1":
        pytest.skip("set EVC_INTEGRATION=1 to run the CUDA coding probe")

    point = dict(expand_multi_run(load_config(PLAN)))["r0"]
    standard = PROJECT_ROOT / point["load"]["path"]
    if not standard.is_file():
        pytest.skip("EVC standard artifact is unavailable")

    model = load_standard_model(point).cuda().eval()
    image = torch.rand(1, 3, 64, 64, device="cuda")
    encoded = model.compress(image)
    decoded = model.decompress(encoded["strings"], encoded["shape"])["x_hat"]
    torch.cuda.synchronize()

    assert decoded.shape == image.shape
    assert torch.isfinite(decoded).all()
    assert len(encoded["strings"]) == 1


def test_evc_card_dispatches_every_anchor_to_actual_and_estimate(monkeypatch):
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

    assert len(calls) == 4 * 3 * 2
    assert {run_id for run_id, _, _, _ in calls} == {"mse-r0-r3"}
    assert {tuple(runtime.items()) for _, runtime, _, _ in calls} == {
        (("index", index),) for index in range(4)
    }
    assert {mode for _, _, _, mode in calls} == {"actual", "estimate"}
