import os

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from compressai.evaluation import batch as eval_v3
from compressai.model_config import load_config

PROJECT_ROOT = Path(__file__).resolve().parents[1]
HPCM_PLAN = PROJECT_ROOT / "conf" / "plan" / "hpcm-base-mse.yaml"
HPCM_MSSSIM_PLAN = PROJECT_ROOT / "conf" / "plan" / "hpcm-base-msssim.yaml"
HPCM_RAW_L013 = PROJECT_ROOT / "weights" / "raw" / "hpcm" / "base-mse-l013.pth.tar"
LABELS = [
    "mse-l0018",
    "mse-l0035",
    "mse-l0067",
    "mse-l013",
    "mse-l025",
    "mse-l0483",
]
MSSSIM_LABELS = [
    "msssim-l24",
    "msssim-l458",
    "msssim-l873",
    "msssim-l1664",
    "msssim-l3173",
    "msssim-l605",
]


def test_hpcm_card_is_one_complete_mse_curve():
    config = load_config(HPCM_PLAN)
    points = dict(eval_v3.card_points(config, None))

    assert config["id"] == "hpcm-base"
    assert config["card"]["objective"] == "mse"
    assert config["card"]["curve_metric"] == "psnr"
    assert "MS-SSIM" in config["card"]["reproduction"]["boundary"]
    assert list(points) == LABELS
    assert not any("ms-ssim" in label for label in points)
    assert config["eval"]["required_device"] == "cuda"
    assert config["eval"]["input_multiple"] == 256
    assert config["eval"]["padding"] == "symmetric"
    assert config["eval"]["padding_mode"] == "constant"

    for label, point in points.items():
        assert point["run_id"] == label
        assert point["point"]["label"] == label
        assert point["load"]["prepare_pretrained"] is True
        assert point["load"]["path"].startswith("weights/hpcm/base-mse-")
        assert point["prepare"]["source"]["sha256"]
        assert point["prepare"]["source"]["state_dict_key"] is None
        assert point["prepare"]["converter"] == {
            "file": "tools/checkpoints/converters/hpcm.py",
            "function": "convert_upstream_hpcm_base_state_dict",
        }
        assert point["prepare"]["load"]["strict"] is True
        assert point["model"] == {
            "type": "compressai.models.hpcm.HPCMBase",
            "M": 320,
            "N": 256,
        }


def test_hpcm_card_dispatches_every_label_to_actual_and_estimate(monkeypatch):
    config = load_config(HPCM_PLAN)
    calls = []

    class NoopModel(torch.nn.Module):
        def to(self, *args, **kwargs):
            return self

    def fake_evaluate_dataset_mode(model, config, dataset, mode, **kwargs):
        calls.append((config["run_id"], dataset, mode))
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

    for label, point in eval_v3.card_points(config, None):
        eval_v3.evaluate_point(label, point, datasets, ("actual", "estimate"), args)

    assert calls == [
        (label, dataset, mode)
        for label in LABELS
        for dataset in datasets
        for mode in ("actual", "estimate")
    ]


def test_hpcm_msssim_card_is_an_independent_complete_curve():
    config = load_config(HPCM_MSSSIM_PLAN)
    points = dict(eval_v3.card_points(config, None))

    assert config["id"] == "hpcm-base"
    assert config["card"]["objective"] == "ms-ssim"
    assert config["card"]["curve_metric"] == "ms-ssim"
    assert "separate objective card" in config["card"]["reproduction"]["boundary"]
    assert list(points) == MSSSIM_LABELS
    assert config["card"]["reproduction"]["status"] == "integrated"
    assert config["card"]["reproduction"]["integrated_points"] == MSSSIM_LABELS
    assert config["card"]["reproduction"]["remaining_points"] == []
    assert config["eval"]["required_device"] == "cuda"
    assert config["eval"]["input_multiple"] == 256
    assert config["eval"]["padding"] == "symmetric"
    assert config["eval"]["padding_mode"] == "constant"

    for label, point in points.items():
        assert point["run_id"] == label
        assert point["point"]["label"] == label
        assert point["load"]["prepare_pretrained"] is True
        assert point["load"]["path"].startswith("weights/hpcm/base-msssim-")
        assert point["prepare"]["source"]["sha256"]
        assert point["prepare"]["source"]["state_dict_key"] is None
        assert point["prepare"]["converter"] == {
            "file": "tools/checkpoints/converters/hpcm.py",
            "function": "convert_upstream_hpcm_base_state_dict",
        }
        assert point["prepare"]["load"]["strict"] is True
        assert point["model"] == {
            "type": "compressai.models.hpcm.HPCMBase",
            "M": 320,
            "N": 256,
        }


def test_hpcm_msssim_card_dispatches_every_label_to_actual_and_estimate(monkeypatch):
    config = load_config(HPCM_MSSSIM_PLAN)
    calls = []

    class NoopModel(torch.nn.Module):
        def to(self, *args, **kwargs):
            return self

    def fake_evaluate_dataset_mode(model, config, dataset, mode, **kwargs):
        calls.append((config["run_id"], dataset, mode))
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

    for label, point in eval_v3.card_points(config, None):
        eval_v3.evaluate_point(label, point, datasets, ("actual", "estimate"), args)

    assert calls == [
        (label, dataset, mode)
        for label in MSSSIM_LABELS
        for dataset in datasets
        for mode in ("actual", "estimate")
    ]


@pytest.mark.slow
def test_hpcm_raw_converter_strict_loads_and_actual_roundtrips_when_enabled():
    if os.environ.get("HPCM_INTEGRATION") != "1":
        pytest.skip("set HPCM_INTEGRATION=1 to run the released CUDA checkpoint gate")
    if not torch.cuda.is_available():
        pytest.skip("HPCM actual-coding gate requires CUDA")
    if not HPCM_RAW_L013.is_file():
        pytest.skip("released HPCM raw checkpoint is not available")

    from compressai.models.hpcm import HPCMBase
    from tools.checkpoints.converters.hpcm import convert_upstream_hpcm_base_state_dict

    raw = torch.load(HPCM_RAW_L013, map_location="cpu", weights_only=True)
    model = HPCMBase().cuda().eval()
    model.load_state_dict(convert_upstream_hpcm_base_state_dict(raw), strict=True)
    model.update(force=True)
    image = torch.rand(1, 3, 256, 256, device="cuda")
    with torch.inference_mode():
        encoded = model.compress(image)
        decoded = model.decompress(encoded["strings"], encoded["shape"])["x_hat"]
    assert decoded.shape == image.shape
    assert torch.isfinite(decoded).all()
    assert len(encoded["strings"]) == 2
