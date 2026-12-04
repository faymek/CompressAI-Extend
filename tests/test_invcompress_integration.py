import os

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from compressai.checkpoints import load_standard_model
from compressai.evaluation import batch as eval_v3
from compressai.model_config import expand_multi_run, instantiate_model, load_config

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INVCOMPRESS_PLAN = PROJECT_ROOT / "conf" / "plan" / "invcompress-mse.yaml"
INVCOMPRESS_STANDARD_SHA256 = {
    "q1": "0afd4ef7ecfb362c2ec1eb19908518a554075f00e949d1984cba12da59b3ff56",
    "q2": "4a1bc533708643b687aa84aad5837e35afc7649e36bf49268c2359fbe8ba8e5f",
    "q3": "0e90d283cd4aee24494400c9df2a245c494e587601adbd3b753a72b2434d1580",
    "q4": "30b50f048d329266487188be85d964770741727bd5a0ded6338f5c0d727bce24",
    "q5": "c40cc6bc2e8badd733c8771070a38fe170c09899e6b0c3c6cb7c917a55afd14f",
    "q6": "4db1050edb526e5cb6275112e03b814cf4750ef02308f6a53364c1e997e4454e",
    "q7": "f3425567cdcf8c0d27247490911519b9f141b9b8e2f9ee700d882e00b0c1640e",
    "q8": "bcd791cb85253cf3ac5f6a433cdb67c1468d285f9832ef4c657d823e99557c4d",
}


def test_invcompress_card_is_one_mse_curve_with_quality_model_overrides():
    config = load_config(INVCOMPRESS_PLAN)
    points = dict(expand_multi_run(config))

    assert config["id"] == "invcompress"
    assert config["card"]["objective"] == "mse"
    assert config["card"]["runtime"]["uv_group"] == "none"
    assert config["card"]["runtime"]["third_party_compute"] == "none"
    assert config["eval"]["required_device"] == "cuda"
    assert config["eval"]["input_multiple"] == 64
    assert config["eval"]["padding"] == "symmetric"
    assert config["eval"]["metric_round_to_8bit"] is False
    assert config["eval"]["actual_coding_protocol"] == "standard"
    assert list(points) == [f"q{index}" for index in range(1, 9)]
    assert [point["model"]["N"] for point in points.values()] == [
        128,
        128,
        128,
        128,
        192,
        192,
        192,
        192,
    ]
    assert all(point["load"]["prepare_pretrained"] for point in points.values())
    assert all(
        point["load"]["state_dict_key"] == "state_dict" for point in points.values()
    )
    assert all("converter" not in point["prepare"] for point in points.values())


def test_invcompress_card_records_completed_standard_batch():
    config = load_config(INVCOMPRESS_PLAN)
    reproduction = config["card"]["reproduction"]
    standard_batch = reproduction["standard_batch"]

    assert reproduction["status"] == "integrated"
    assert reproduction["integrated_points"] == [f"q{index}" for index in range(1, 9)]
    assert reproduction["remaining_points"] == []
    assert standard_batch == {
        "status": "complete",
        "result": "results/invcompress-mse.json",
        "sha256": "d96bbd96a0869b21f2e40c67189499480de47af8584210ce53ecc2ea82db2f46",
        "records": 2640,
        "complete_and_finite": True,
        "rate_gap_percent_range": [0.250286884854, 1.40754891895],
        "artifact_sha256": INVCOMPRESS_STANDARD_SHA256,
    }
    reference = reproduction["source_reference"]
    assert reference["type"] == "author-repository-tracked-aggregate-result-json"
    assert reference["max_abs_delta"] == {
        "actual_bpp": 0.000213623047,
        "psnr": 0.002827371756,
        "ms_ssim": 0.000050564607,
    }


def test_invcompress_raw_checkpoints_direct_strict_load_when_available():
    config = load_config(INVCOMPRESS_PLAN)
    points = dict(expand_multi_run(config))
    missing = []

    for label, point in points.items():
        path = PROJECT_ROOT / point["prepare"]["source"]["path"]
        if not path.is_file():
            missing.append(label)
            continue
        raw = torch.load(path, map_location="cpu", weights_only=True)
        model = instantiate_model(point).eval()
        result = model.load_state_dict(raw, strict=True)

        assert not result.missing_keys
        assert not result.unexpected_keys
        assert model.N == point["model"]["N"]
        assert model.M == point["model"]["N"]
        assert model.gaussian_conditional.quantized_cdf.shape == (64, 3133)

    if missing:
        pytest.skip(f"InvCompress raw checkpoints are unavailable: {missing}")


def test_invcompress_reuses_current_cheng_ar_contract():
    from compressai.models.invcompress import InvCompress
    from compressai.models.waseda import Cheng2020Anchor

    model = InvCompress(128)
    assert isinstance(model, Cheng2020Anchor)
    assert model.g_a is None
    assert model.g_s is None
    assert model.downsampling_factor == 64


def test_invcompress_standard_artifacts_fresh_strict_load_when_available():
    config = load_config(INVCOMPRESS_PLAN)
    points = dict(expand_multi_run(config))
    available = 0

    for point in points.values():
        standard = PROJECT_ROOT / point["load"]["path"]
        if not standard.is_file():
            continue
        model = load_standard_model(point)
        assert model.N == point["model"]["N"]
        available += 1

    if not available:
        pytest.skip("InvCompress standard artifacts are not available")


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="InvCompress integration requires CUDA"
)
def test_invcompress_actual_rans_round_trip_when_explicitly_enabled():
    if os.environ.get("INVCOMPRESS_INTEGRATION") != "1":
        pytest.skip("set INVCOMPRESS_INTEGRATION=1 to run the CUDA coding probe")

    config = load_config(INVCOMPRESS_PLAN)
    points = dict(expand_multi_run(config))
    for label in ("q1", "q5"):
        standard = PROJECT_ROOT / points[label]["load"]["path"]
        if not standard.is_file():
            pytest.skip(f"InvCompress standard artifact is not available: {label}")
        model = load_standard_model(points[label]).cuda().eval()
        image = torch.rand(1, 3, 64, 64, device="cuda")
        encoded = model.compress(image)
        decoded = model.decompress(encoded["strings"], encoded["shape"])["x_hat"]
        torch.cuda.synchronize()

        assert decoded.shape == image.shape
        assert torch.isfinite(decoded).all()
        assert len(encoded["strings"]) == 2
        assert all(len(stream) == 1 for stream in encoded["strings"])


def test_invcompress_card_dispatches_every_label_to_actual_and_estimate(monkeypatch):
    config = load_config(INVCOMPRESS_PLAN)
    points = eval_v3.card_points(config, None)
    calls = []

    class NoopModel(torch.nn.Module):
        def to(self, *args, **kwargs):
            return self

    def fake_evaluate_dataset_mode(model, config, dataset, mode, **kwargs):
        calls.append((config["run_id"], config["model"]["N"], dataset, mode))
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
    assert {run_id for run_id, _, _, _ in calls} == {
        f"mse-q{index}" for index in range(1, 9)
    }
    assert {mode for _, _, _, mode in calls} == {"actual", "estimate"}
    assert {channels for _, channels, _, _ in calls} == {128, 192}
