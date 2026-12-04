import hashlib
import math
import os

from pathlib import Path
from types import SimpleNamespace

import pytest
import tomllib
import torch

from compressai.checkpoints import load_standard_model
from compressai.evaluation import batch as eval_v3
from compressai.model_config import expand_multi_run, load_config

PROJECT_ROOT = Path(__file__).resolve().parents[1]
QARV_PLAN = PROJECT_ROOT / "conf" / "plan" / "qarv-base-mse.yaml"
QARV_RAW = PROJECT_ROOT / "weights" / "raw" / "qarv" / "qarv_base-2022-dec-12.pt"
QARV_STANDARD = PROJECT_ROOT / "weights" / "qarv" / "qarv-base.caext.pth"


def test_qarv_card_is_one_complete_cuda_variable_rate_curve_with_base_runtime():
    config = load_config(QARV_PLAN)
    points = dict(expand_multi_run(config))

    assert config["id"] == "qarv"
    assert config["card"]["objective"] == "mse"
    assert config["card"]["runtime"]["uv_group"] == "none"
    assert config["eval"]["required_device"] == "cuda"
    assert config["eval"]["input_multiple"] == 64
    assert config["eval"]["padding"] == "trailing"
    assert config["eval"]["padding_mode"] == "replicate"
    assert config["eval"]["actual_coding_protocol"] == "file-container"
    assert list(points) == [
        "l16",
        "l22",
        "l31",
        "l42",
        "l58",
        "l81",
        "l111",
        "l154",
        "l213",
        "l294",
        "l406",
        "l562",
        "l776",
        "l1072",
        "l1482",
        "l2048",
    ]
    assert {point["run_id"] for point in points.values()} == {"qarv-base"}
    assert {point["load"]["path"] for point in points.values()} == {
        "weights/qarv/qarv-base.caext.pth"
    }
    assert all(point["load"]["prepare_pretrained"] for point in points.values())
    assert all("converter" not in point["prepare"] for point in points.values())
    assert all(
        point["prepare"]["source"]["state_dict_key"] == "model"
        for point in points.values()
    )
    assert all(
        point["prepare"]["source"]["weights_only"] is False for point in points.values()
    )
    assert points["l16"]["point"]["runtime"] == {"lmb": 16.0}
    assert points["l2048"]["point"]["runtime"] == {"lmb": 2048.0}

    with (PROJECT_ROOT / "pyproject.toml").open("rb") as handle:
        pyproject = tomllib.load(handle)
    assert pyproject["dependency-groups"]["lic-qarv"] == ["timm"]


def test_qarv_packaged_latent_streams_round_trip_with_author_headers():
    from compressai.models.qarv import _pack_latent_strings, _unpack_latent_strings

    streams = [b"abc", b"", b"xy"]
    payload = _pack_latent_strings(streams)

    assert payload[:1] == b"\x03"
    assert len(payload) == 1 + 3 * 4 + sum(map(len, streams))
    assert _unpack_latent_strings(payload) == streams


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="QARV source-order probe requires CUDA"
)
def test_qarv_lambda_embedding_keeps_the_author_cpu_to_cuda_frequency_order():
    from compressai.models.qarv import _sinusoidal_embedding

    values = torch.tensor([1.25], device="cuda")
    exponents = torch.linspace(0, 1, steps=128)
    frequencies = torch.pow(64, -1.0 * exponents).to(device="cuda")
    expected = torch.cat(
        (
            torch.cos(values[:, None] * frequencies[None, :]),
            torch.sin(values[:, None] * frequencies[None, :]),
        ),
        dim=-1,
    )

    actual = _sinusoidal_embedding(values, dim=256, max_period=64)

    assert torch.equal(actual, expected)


def test_qarv_raw_checkpoint_strict_loads_without_a_converter_when_available():
    if not QARV_RAW.is_file():
        pytest.skip("QARV raw checkpoint is not available")

    from compressai.models.qarv import QARV

    payload = torch.load(QARV_RAW, map_location="cpu", weights_only=False)
    model = QARV().eval()
    result = model.load_state_dict(payload["model"], strict=True)

    assert not result.missing_keys
    assert not result.unexpected_keys
    assert model.num_latents == 9


def test_qarv_standard_artifact_fresh_strict_loads_updated_cdf_when_available():
    if not QARV_STANDARD.is_file():
        pytest.skip("QARV standard artifact is not available")

    config = load_config(QARV_PLAN)
    l16 = dict(expand_multi_run(config))["l16"]
    model = load_standard_model(l16)

    assert model._lmb == 16.0
    assert model.dec_blocks[0].discrete_gaussian.quantized_cdf.shape == (64, 249)


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="QARV integration requires CUDA"
)
def test_qarv_standard_artifact_full_file_container_round_trip_when_explicitly_enabled():
    if os.environ.get("QARV_INTEGRATION") != "1":
        pytest.skip("set QARV_INTEGRATION=1 to run the QARV CUDA coding probe")
    if not QARV_STANDARD.is_file():
        pytest.skip("QARV standard artifact is not available")

    config = load_config(QARV_PLAN)
    point = dict(expand_multi_run(config))["l16"]
    model = load_standard_model(point).cuda().eval()
    image = torch.rand(1, 3, 64, 64, device="cuda")
    payload = model.compress_file_container(image, (64, 64))
    decoded = model.decompress_file_container(payload)
    torch.cuda.synchronize()

    assert payload[:4] == b"@\x00@\x00"
    assert decoded.shape == image.shape
    assert torch.isfinite(decoded).all()
    assert hashlib.sha256(payload).digest()


def test_qarv_card_dispatches_every_label_to_actual_and_estimate(monkeypatch):
    config = load_config(QARV_PLAN)
    points = eval_v3.card_points(config, None)
    calls = []

    class NoopModel(torch.nn.Module):
        def to(self, *args, **kwargs):
            return self

    def fake_evaluate_dataset_mode(model, config, dataset, mode, **kwargs):
        calls.append(
            (config["run_id"], config["point"]["runtime"]["lmb"], dataset, mode)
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
    assert {run_id for run_id, _, _, _ in calls} == {"qarv-base"}
    assert {mode for _, _, _, mode in calls} == {"actual", "estimate"}
    assert {lmb for _, lmb, _, _ in calls} == {
        point["point"]["runtime"]["lmb"] for _, point in points
    }
