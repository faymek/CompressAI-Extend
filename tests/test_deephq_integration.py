import os

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from compressai.checkpoints import load_standard_model
from compressai.evaluation import batch as eval_v3
from compressai.evaluation.image import count_payload_bytes
from compressai.model_config import expand_multi_run, instantiate_model, load_config
from compressai.models.deephq import DeepHQ, _ImportanceMap

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PLAN = PROJECT_ROOT / "conf" / "plan" / "deephq-phase3-progressive-mse.yaml"


def test_deephq_card_is_one_eight_level_progressive_mse_curve():
    config = load_config(PLAN)
    points = dict(expand_multi_run(config))

    assert config["id"] == "deephq"
    assert config["run_id"] == "phase3-progressive-mse"
    assert config["card"]["objective"] == "mse"
    assert config["card"]["runtime"]["uv_group"] == "lic-deephq"
    assert config["eval"]["required_device"] == "cuda"
    assert config["eval"]["input_multiple"] == 128
    assert config["eval"]["padding"] == "symmetric"
    assert config["eval"]["actual_coding_protocol"] == "standard"
    assert list(points) == [f"q{index}" for index in range(8)]
    assert {
        point["point"]["runtime"]["quality_index"] for point in points.values()
    } == set(range(8))
    assert {point["load"]["path"] for point in points.values()} == {
        "weights/deephq/deephq-phase3-progressive-mse.caext.pth"
    }
    assert all(point["load"]["prepare_pretrained"] for point in points.values())
    assert all("converter" not in point["prepare"] for point in points.values())


def test_deephq_raw_checkpoint_strict_loads_directly_when_available():
    point = dict(expand_multi_run(load_config(PLAN)))["q0"]
    raw_path = PROJECT_ROOT / point["prepare"]["source"]["path"]
    if not raw_path.is_file():
        pytest.skip("DeepHQ raw checkpoint is unavailable")

    raw = torch.load(raw_path, map_location="cpu", weights_only=True)["state_dict"]
    model = instantiate_model(point).eval()
    result = model.load_state_dict(raw, strict=True)

    assert isinstance(model, DeepHQ)
    assert not result.missing_keys
    assert not result.unexpected_keys
    assert model.levels == 8


def test_deephq_standard_artifact_fresh_strict_loads_when_available():
    points = dict(expand_multi_run(load_config(PLAN)))
    artifact = PROJECT_ROOT / points["q0"]["load"]["path"]
    if not artifact.is_file():
        pytest.skip("DeepHQ standard artifact is unavailable")

    q0 = load_standard_model(points["q0"])
    q7 = load_standard_model(points["q7"])

    assert isinstance(q0, DeepHQ)
    assert isinstance(q7, DeepHQ)
    assert q0._quality_index == 0
    assert q7._quality_index == 7


def test_deephq_estimate_recovers_from_degenerate_author_cdf_only():
    boundaries = torch.zeros(9, 2)
    scales = torch.ones(2)

    author_compatible = DeepHQ._cdf_list(boundaries, scales)
    estimate = DeepHQ._estimate_cdf_list(boundaries, scales)

    assert not torch.isfinite(author_compatible).all()
    assert torch.isfinite(estimate).all()
    expected = torch.linspace(0.0, 1.0, 9, dtype=estimate.dtype)
    assert torch.equal(estimate[:, 0], expected)
    assert torch.equal(estimate[:, 1], expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="DeepHQ coding uses CUDA")
def test_deephq_coding_importance_is_algebraically_close_when_enabled():
    if os.environ.get("DEEPHQ_INTEGRATION") != "1":
        pytest.skip("set DEEPHQ_INTEGRATION=1 to run the CUDA coding probe")

    torch.manual_seed(0)
    importance = _ImportanceMap(192, 320).cuda().eval()
    z_hat = torch.randn(1, 192, 10, 16, device="cuda")
    with torch.inference_mode():
        native = importance(z_hat)
        coding = importance.coding_forward(z_hat)

    assert native.shape == coding.shape
    assert torch.allclose(native, coding, atol=2e-6, rtol=0.0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="DeepHQ coding requires CUDA")
def test_deephq_actual_torchac_prefixes_when_explicitly_enabled():
    if os.environ.get("DEEPHQ_INTEGRATION") != "1":
        pytest.skip("set DEEPHQ_INTEGRATION=1 to run the CUDA coding probe")
    pytest.importorskip("torchac")

    points = dict(expand_multi_run(load_config(PLAN)))
    if not (PROJECT_ROOT / points["q0"]["load"]["path"]).is_file():
        pytest.skip("DeepHQ standard artifact is unavailable")

    for label, expected_levels, shape in (
        ("q0", 1, (128, 128)),
        ("q4", 5, (128, 256)),
        ("q7", 8, (128, 128)),
    ):
        image = torch.rand(1, 3, *shape, device="cuda")
        model = load_standard_model(points[label]).cuda().eval()
        with torch.inference_mode():
            packed = model.compress(image)
            decoded = model.decompress(packed["strings"], packed["shape"])["x_hat"]
            estimated = model(image)
        torch.cuda.synchronize()

        z_strings, y_prefix = packed["strings"]
        assert len(z_strings) == 1
        assert len(y_prefix) == expected_levels
        assert all(
            len(level) == 1 and isinstance(level[0], bytes) for level in y_prefix
        )
        assert count_payload_bytes(packed["strings"]) > 0
        assert decoded.shape == image.shape
        assert torch.isfinite(decoded).all()
        assert estimated["estimated_bits"] > 0
        assert torch.allclose(estimated["x_hat"], decoded, atol=1e-6, rtol=0.0)


def test_deephq_card_dispatches_every_label_to_actual_and_estimate(monkeypatch):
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

    assert len(calls) == 8 * len(datasets) * 2
    assert {run_id for run_id, _, _, _ in calls} == {"phase3-progressive-mse"}
    assert {tuple(runtime.items()) for _, runtime, _, _ in calls} == {
        (("quality_index", index),) for index in range(8)
    }
    assert {mode for _, _, _, mode in calls} == {"actual", "estimate"}
