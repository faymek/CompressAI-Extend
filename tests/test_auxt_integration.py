import importlib.util
import os

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from compressai.checkpoints import load_model_state_dict, load_standard_model
from compressai.evaluation import batch as eval_v3
from compressai.model_config import expand_multi_run, instantiate_model, load_config

PROJECT_ROOT = Path(__file__).resolve().parents[1]
AUXT_PLAN = PROJECT_ROOT / "conf" / "plan" / "auxt-tcm-small-mse.yaml"


def _converter():
    spec = importlib.util.spec_from_file_location(
        "auxt_tcm_converter", PROJECT_ROOT / "examples" / "convert_tcm_checkpoint.py"
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("Unable to load the TCM upstream converter.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.convert_upstream_tcm_state_dict


def test_auxt_card_is_one_mse_curve_with_an_isolated_runtime_group():
    config = load_config(AUXT_PLAN)
    points = dict(expand_multi_run(config))

    assert config["id"] == "auxt-tcm-small"
    assert config["card"]["objective"] == "mse"
    assert config["card"]["runtime"]["uv_group"] == "lic-auxt"
    assert config["eval"]["required_device"] == "cuda"
    assert config["eval"]["input_multiple"] == 256
    assert config["eval"]["padding"] == "symmetric"
    assert config["eval"]["metric_round_to_8bit"] is False
    assert list(points) == [
        "mse-l0018",
        "mse-l0035",
        "mse-l0067",
        "mse-l013",
        "mse-l025",
        "mse-l0483",
    ]
    assert all(point["model"]["use_auxt"] for point in points.values())
    assert all(point["load"]["prepare_pretrained"] for point in points.values())
    assert all(
        point["load"]["state_dict_key"] == "state_dict" for point in points.values()
    )
    assert all(point["prepare"]["update"]["force"] for point in points.values())
    assert all("converter" in point["prepare"] for point in points.values())


def test_auxt_raw_converter_loads_every_available_checkpoint_with_only_declared_buffers():
    pytest.importorskip("pytorch_wavelets")
    config = load_config(AUXT_PLAN)
    points = dict(expand_multi_run(config))
    convert = _converter()
    missing = []

    for label, point in points.items():
        source = PROJECT_ROOT / point["prepare"]["source"]["path"]
        if not source.is_file():
            missing.append(label)
            continue
        raw = torch.load(source, map_location="cpu", weights_only=True)
        converted = convert(raw["state_dict"])
        model = instantiate_model(point).eval()
        load_model_state_dict(
            model,
            converted,
            strict=True,
            allowed_missing_suffixes=tuple(
                point["prepare"]["load"]["allowed_missing_suffixes"]
            ),
        )
        assert model.use_auxt
        assert model.latent_codec.z.entropy_bottleneck.quantized_cdf.numel() == 0

    if missing:
        pytest.skip(f"AuxT raw checkpoints are unavailable: {missing}")


def test_auxt_standard_artifacts_fresh_strict_load_when_available():
    pytest.importorskip("pytorch_wavelets")
    config = load_config(AUXT_PLAN)
    points = dict(expand_multi_run(config))
    available = 0

    for point in points.values():
        standard = PROJECT_ROOT / point["load"]["path"]
        if not standard.is_file():
            continue
        model = load_standard_model(point)
        assert model.use_auxt
        assert model.latent_codec.z.entropy_bottleneck.quantized_cdf.numel() > 0
        available += 1

    if not available:
        pytest.skip("AuxT standard artifacts are not available")


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="AuxT integration requires CUDA"
)
def test_auxt_standard_artifact_actual_round_trip_when_explicitly_enabled():
    if os.environ.get("AUXT_INTEGRATION") != "1":
        pytest.skip("set AUXT_INTEGRATION=1 to run the CUDA coding probe")

    pytest.importorskip("pytorch_wavelets")
    config = load_config(AUXT_PLAN)
    point = dict(expand_multi_run(config))["mse-l025"]
    standard = PROJECT_ROOT / point["load"]["path"]
    if not standard.is_file():
        pytest.skip("AuxT mse-l025 standard artifact is not available")

    model = load_standard_model(point).cuda().eval()
    image = torch.rand(1, 3, 256, 256, device="cuda")
    with torch.inference_mode():
        encoded = model.compress(image)
        decoded = model.decompress(encoded["strings"], encoded["shape"])["x_hat"]
    torch.cuda.synchronize()

    assert decoded.shape == image.shape
    assert torch.isfinite(decoded).all()


def test_auxt_card_dispatches_every_label_to_actual_and_estimate(monkeypatch):
    config = load_config(AUXT_PLAN)
    points = eval_v3.card_points(config, None)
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

    for label, point in points:
        eval_v3.evaluate_point(label, point, datasets, ("actual", "estimate"), args)

    assert len(calls) == len(points) * len(datasets) * 2
    assert {run_id for run_id, _, _ in calls} == {
        "mse-l0018",
        "mse-l0035",
        "mse-l0067",
        "mse-l013",
        "mse-l025",
        "mse-l0483",
    }
    assert {mode for _, _, mode in calls} == {"actual", "estimate"}
