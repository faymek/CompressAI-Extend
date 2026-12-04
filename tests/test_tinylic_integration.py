import hashlib
import os

from math import log10
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import tomllib
import torch

from PIL import Image

from compressai.checkpoints import load_standard_model
from compressai.evaluation import batch as eval_v3
from compressai.model_config import expand_multi_run, load_config

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TINYLIC_PLAN = PROJECT_ROOT / "conf" / "plan" / "tinylic-mse.yaml"
TINYLIC_MSSSIM_PLAN = PROJECT_ROOT / "conf" / "plan" / "tinylic-msssim.yaml"
TINYLIC_Q1 = (
    PROJECT_ROOT / "weights" / "raw" / "tinylic" / "mse" / "checkpoint_q1.pth.tar"
)
TINYLIC_MSSSIM_Q1 = (
    PROJECT_ROOT / "weights" / "raw" / "tinylic" / "msssim" / "checkpoint_q1.pth.tar"
)
TINYLIC_KODIM01 = PROJECT_ROOT / "data" / "Kodak" / "kodim01.png"
TINYLIC_KODIM04 = PROJECT_ROOT / "data" / "Kodak" / "kodim04.png"


def test_tinylic_card_is_one_complete_cuda_mse_curve_with_an_isolated_uv_group():
    config = load_config(TINYLIC_PLAN)
    points = dict(expand_multi_run(config))

    assert config["id"] == "tinylic"
    assert config["card"]["objective"] == "mse"
    assert config["card"]["runtime"]["uv_group"] == "lic-tinylic"
    assert config["eval"]["required_device"] == "cuda"
    assert config["eval"]["input_multiple"] == 256
    assert config["eval"]["padding"] == "symmetric"
    assert config["eval"]["padding_mode"] == "constant"
    assert list(points) == [f"mse-q{index}" for index in range(1, 9)]
    assert all(point["load"]["prepare_pretrained"] for point in points.values())
    assert all("converter" not in point["prepare"] for point in points.values())
    assert all(
        point["prepare"]["source"]["state_dict_key"] == "state_dict"
        for point in points.values()
    )
    assert all(point["prepare"]["source"]["sha256"] for point in points.values())
    assert all(
        point["load"]["path"].startswith("weights/tinylic/")
        for point in points.values()
    )

    with (PROJECT_ROOT / "pyproject.toml").open("rb") as handle:
        pyproject = tomllib.load(handle)
    assert pyproject["project"]["optional-dependencies"]["tinylic"] == [
        "ninja>=1.11,<2"
    ]
    assert pyproject["dependency-groups"]["lic-tinylic"] == ["ninja>=1.11,<2"]


def test_tinylic_msssim_card_is_an_independent_cuda_curve_with_the_same_isolate():
    config = load_config(TINYLIC_MSSSIM_PLAN)
    points = dict(expand_multi_run(config))

    assert config["id"] == "tinylic"
    assert config["card"]["objective"] == "ms-ssim"
    assert config["card"]["curve_metric"] == "ms-ssim"
    assert config["card"]["runtime"]["uv_group"] == "lic-tinylic"
    assert "no MSE" in config["card"]["reproduction"]["boundary"]
    assert config["card"]["reproduction"]["status"] == "integrated"
    assert config["card"]["reproduction"]["standard_batch"] == {
        "status": "complete",
        "result": "results/tinylic-msssim.json",
        "sha256": "13d84b6c24455caf48cdad28f4a94456aac57ccc12eb93a0e9cf98c49d919447",
        "records": 2640,
    }
    assert config["card"]["reproduction"]["integrated_points"] == [
        f"msssim-q{index}" for index in range(1, 9)
    ]
    assert config["card"]["reproduction"]["remaining_points"] == []
    assert config["eval"]["required_device"] == "cuda"
    assert config["eval"]["input_multiple"] == 256
    assert config["eval"]["padding"] == "symmetric"
    assert config["eval"]["padding_mode"] == "constant"
    assert list(points) == [f"msssim-q{index}" for index in range(1, 9)]
    assert all(point["load"]["prepare_pretrained"] for point in points.values())
    assert all("converter" not in point["prepare"] for point in points.values())
    assert all(
        point["prepare"]["source"]["state_dict_key"] == "state_dict"
        for point in points.values()
    )
    assert all(point["prepare"]["source"]["sha256"] for point in points.values())
    assert all(
        point["prepare"]["source"]["path"].startswith("weights/raw/tinylic/msssim/")
        for point in points.values()
    )
    assert all(
        point["load"]["path"].startswith("weights/tinylic/msssim-")
        for point in points.values()
    )


def test_tinylic_standard_artifact_strict_load_does_not_build_natten(monkeypatch):
    import compressai.layers._tinylic as tinylic_layers

    from compressai.models.tinylic import TinyLIC

    def unexpected_build():
        raise AssertionError("strict loading must not compile TinyLIC NATTEN")

    monkeypatch.setattr(tinylic_layers, "_load_natten_extensions", unexpected_build)
    standard = TinyLIC().state_dict()
    fresh = TinyLIC()
    fresh.load_state_dict(standard, strict=True)


def test_tinylic_multistage_mask_keeps_the_loaded_parameter_immutable():
    from compressai.layers._tinylic import MultistageMaskedConv2d

    layer = MultistageMaskedConv2d(2, 3, kernel_size=3, padding=1, mask_type="A")
    before = layer.weight.detach().clone()
    output = layer(torch.rand(1, 2, 8, 8))

    assert output.shape == (1, 3, 8, 8)
    assert torch.count_nonzero(before * (1 - layer.mask)) > 0
    assert torch.equal(layer.weight, before)


def test_tinylic_checkerboard_layout_matches_the_author_space_depth_order():
    from compressai.models.tinylic import _depth_to_space, _space_to_depth

    value = torch.arange(32, dtype=torch.float32).reshape(1, 2, 4, 4)
    expected = (
        value.reshape(1, 2, 2, 2, 2, 2)
        .permute(0, 3, 5, 1, 2, 4)
        .contiguous()
        .reshape(1, 8, 2, 2)
    )

    transformed = _space_to_depth(value)

    assert torch.equal(transformed, expected)
    assert not torch.equal(transformed, torch.nn.functional.pixel_unshuffle(value, 2))
    assert torch.equal(_depth_to_space(transformed), value)


def test_tinylic_private_natten_sources_keep_the_public_pytorch_dispatch_patch():
    from compressai.ops._tinylic_natten import source_paths

    sources = source_paths()
    assert len(sources) == 4
    assert all(path.is_file() for path in sources)
    header = sources[0].with_name("natten_commons.cuh").read_text()
    assert "AT_DISPATCH_SWITCH(TYPE, NAME" in header
    assert sources[0].with_name("LICENSE").is_file()


def test_tinylic_raw_q1_strict_loads_without_a_converter_when_available():
    if not TINYLIC_Q1.is_file():
        pytest.skip("TinyLIC q1 raw checkpoint is not available")

    from compressai.models.tinylic import TinyLIC

    payload = torch.load(TINYLIC_Q1, map_location="cpu", weights_only=True)
    model = TinyLIC(N=128, M=320)
    model.load_state_dict(payload["state_dict"], strict=True)


def test_tinylic_raw_msssim_curve_strict_loads_without_a_converter_when_available():
    paths = sorted(
        (PROJECT_ROOT / "weights" / "raw" / "tinylic" / "msssim").glob(
            "checkpoint_q*.pth.tar"
        )
    )
    if not paths:
        pytest.skip("TinyLIC MS-SSIM raw checkpoints are not available")
    assert [path.name for path in paths] == [
        f"checkpoint_q{index}.pth.tar" for index in range(1, 9)
    ]

    from compressai.models.tinylic import TinyLIC

    for path in paths:
        payload = torch.load(path, map_location="cpu", weights_only=True)
        TinyLIC(N=128, M=320).load_state_dict(payload["state_dict"], strict=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="TinyLIC NATTEN is CUDA-only")
def test_tinylic_raw_q1_actual_roundtrip_when_explicitly_enabled():
    if os.environ.get("TINYLIC_INTEGRATION") != "1":
        pytest.skip("set TINYLIC_INTEGRATION=1 to run TinyLIC's CUDA rANS probe")
    if not TINYLIC_Q1.is_file():
        pytest.skip("TinyLIC q1 raw checkpoint is not available")

    from compressai.models.tinylic import TinyLIC

    payload = torch.load(TINYLIC_Q1, map_location="cpu", weights_only=True)
    model = TinyLIC().cuda().eval()
    model.load_state_dict(payload["state_dict"], strict=True)
    model.update(force=True)
    image = torch.rand(1, 3, 256, 256, device="cuda")
    with torch.no_grad():
        encoded = model.compress(image)
        decoded = model.decompress(encoded["strings"], encoded["shape"])["x_hat"]
    torch.cuda.synchronize()

    assert len(encoded["strings"]) == 2
    assert len(encoded["strings"][0]) == len(encoded["strings"][1]) == 1
    assert decoded.shape == image.shape
    assert torch.isfinite(decoded).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="TinyLIC NATTEN is CUDA-only")
def test_tinylic_msssim_q1_actual_roundtrip_when_explicitly_enabled():
    if os.environ.get("TINYLIC_INTEGRATION") != "1":
        pytest.skip("set TINYLIC_INTEGRATION=1 to run TinyLIC's CUDA rANS probe")
    if not TINYLIC_MSSSIM_Q1.is_file():
        pytest.skip("TinyLIC MS-SSIM q1 raw checkpoint is not available")

    from compressai.models.tinylic import TinyLIC

    payload = torch.load(TINYLIC_MSSSIM_Q1, map_location="cpu", weights_only=True)
    model = TinyLIC().cuda().eval()
    model.load_state_dict(payload["state_dict"], strict=True)
    model.update(force=True)
    image = torch.rand(1, 3, 256, 256, device="cuda")
    with torch.no_grad():
        encoded = model.compress(image)
        decoded = model.decompress(encoded["strings"], encoded["shape"])["x_hat"]
    torch.cuda.synchronize()

    assert len(encoded["strings"]) == 2
    assert len(encoded["strings"][0]) == len(encoded["strings"][1]) == 1
    assert decoded.shape == image.shape
    assert torch.isfinite(decoded).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="TinyLIC NATTEN is CUDA-only")
def test_tinylic_msssim_portrait_actual_roundtrip_matches_forward_when_enabled():
    if os.environ.get("TINYLIC_INTEGRATION") != "1":
        pytest.skip("set TINYLIC_INTEGRATION=1 to run TinyLIC's CUDA rANS probe")
    if not TINYLIC_KODIM04.is_file():
        pytest.skip("Kodak/kodim04.png is unavailable")

    point = dict(expand_multi_run(load_config(TINYLIC_MSSSIM_PLAN)))["msssim-q1"]
    model = load_standard_model(point).cuda().eval()
    image = np.asarray(Image.open(TINYLIC_KODIM04).convert("RGB"), dtype=np.float32)
    tensor = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0).cuda() / 255.0

    with torch.no_grad():
        forward = model(tensor)["x_hat"].clamp_(0, 1)
        encoded = model.compress(tensor)
        decoded = model.decompress(encoded["strings"], encoded["shape"])[
            "x_hat"
        ].clamp_(0, 1)
    torch.cuda.synchronize()

    def psnr(value):
        return -10.0 * log10(torch.mean((tensor - value).square()).item())

    assert decoded.shape == tensor.shape
    assert torch.isfinite(decoded).all()
    assert abs(psnr(forward) - psnr(decoded)) < 0.05


@pytest.mark.skipif(not torch.cuda.is_available(), reason="TinyLIC NATTEN is CUDA-only")
def test_tinylic_q1_kodim01_actual_stream_matches_the_author_probe():
    if os.environ.get("TINYLIC_INTEGRATION") != "1":
        pytest.skip("set TINYLIC_INTEGRATION=1 to run TinyLIC's CUDA source probe")
    if not TINYLIC_Q1.is_file() or not TINYLIC_KODIM01.is_file():
        pytest.skip("TinyLIC q1 raw checkpoint or Kodak/kodim01.png is unavailable")

    from compressai.models.tinylic import TinyLIC

    payload = torch.load(TINYLIC_Q1, map_location="cpu", weights_only=True)
    model = TinyLIC().cuda().eval()
    model.load_state_dict(payload["state_dict"], strict=True)
    model.update(force=True)
    image = np.asarray(Image.open(TINYLIC_KODIM01).convert("RGB"), dtype=np.float32)
    tensor = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0).cuda() / 255.0

    with torch.no_grad():
        encoded = model.compress(tensor)
        decoded = model.decompress(encoded["strings"], encoded["shape"])["x_hat"]

    y_string, z_string = (stream[0] for stream in encoded["strings"])
    assert (len(y_string), len(z_string)) == (8008, 616)
    assert hashlib.sha256(y_string).hexdigest() == (
        "f03edef1866f218cc56b804e24da625b1ebd5801ba6fa710a48f79a18041bb6f"
    )
    assert decoded.shape == tensor.shape
    assert torch.isfinite(decoded).all()


def test_tinylic_card_dispatches_every_label_to_actual_and_estimate(monkeypatch):
    config = load_config(TINYLIC_PLAN)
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
    assert {mode for _, _, mode in calls} == {"actual", "estimate"}
    assert {run_id for run_id, _, _ in calls} == {
        f"mse-q{index}" for index in range(1, 9)
    }


def test_tinylic_msssim_card_dispatches_every_label_to_actual_and_estimate(
    monkeypatch,
):
    config = load_config(TINYLIC_MSSSIM_PLAN)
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

    assert calls == [
        (label, dataset, mode)
        for label in [f"msssim-q{index}" for index in range(1, 9)]
        for dataset in datasets
        for mode in ("actual", "estimate")
    ]
