import os

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from compressai.checkpoints import load_standard_model
from compressai.evaluation import batch as eval_v3
from compressai.model_config import expand_multi_run, load_config
from compressai.models._iwave_arithmetic import (
    ArithmeticDecoder,
    ArithmeticEncoder,
    SimpleFrequencyTable,
)
from compressai.models.iwave import IWaveMSE

PROJECT_ROOT = Path(__file__).resolve().parents[1]
NONAFFINE_PLAN = PROJECT_ROOT / "conf" / "plan" / "iwave-mse-nonaffine.yaml"
AFFINE_PLAN = PROJECT_ROOT / "conf" / "plan" / "iwave-mse-affine.yaml"


def test_iwave_arithmetic_coder_matches_reference_sequence_payload():
    frequency_rows = ([1, 1], [2, 3, 5], [8, 1, 4, 2], [5, 7, 3])
    symbols = (1, 2, 0, 1, 0, 3, 2, 1)
    row_ids = (0, 1, 2, 3, 1, 2, 3, 0)

    encoder = ArithmeticEncoder()
    for row_id, symbol in zip(row_ids, symbols):
        encoder.write(SimpleFrequencyTable(frequency_rows[row_id]), symbol)
    payload = encoder.finish()

    assert payload == bytes.fromhex("ce90")
    decoder = ArithmeticDecoder(payload)
    decoded = tuple(
        decoder.read(SimpleFrequencyTable(frequency_rows[row_id])) for row_id in row_ids
    )
    assert decoded == symbols


def test_iwave_runtime_shift_is_model_local_and_checked():
    model = IWaveMSE(
        initial_scale=8.0,
        affine=False,
        model_qp=0,
        qp_scales=(8.0, 7.5, 8.5),
    )

    model.configure_runtime({"qp_shift": 2})

    assert model.active_initial_scale == 8.5
    assert model.update(force=True) is False
    with pytest.raises(ValueError, match="qp_shift"):
        model.configure_runtime({"qp_shift": 3})
    with pytest.raises(ValueError, match="at least 32"):
        model.analysis(torch.zeros(1, 3, 16, 16))


def test_iwave_cards_split_affine_architectures_and_keep_source_padding():
    nonaffine = load_config(NONAFFINE_PLAN)
    affine = load_config(AFFINE_PLAN)
    nonaffine_points = dict(expand_multi_run(nonaffine))
    affine_points = dict(expand_multi_run(affine))

    assert nonaffine["id"] == affine["id"] == "iwave"
    assert nonaffine["run_id"] == "mse-nonaffine"
    assert affine["run_id"] == "mse-affine"
    assert nonaffine["model"]["affine"] is False
    assert affine["model"]["affine"] is True
    assert list(nonaffine_points) == ["q0", "q1", "q2"]
    assert list(affine_points) == [f"q{index}" for index in range(3, 13)]
    assert nonaffine["card"]["reproduction"]["standard_batch"]["records"] == 990
    assert affine["card"]["reproduction"]["standard_batch"]["records"] == 3300

    for config, points in ((nonaffine, nonaffine_points), (affine, affine_points)):
        assert config["card"]["objective"] == "mse"
        assert config["card"]["runtime"]["uv_group"] == "none"
        assert config["card"]["runtime"]["third_party_compute"].startswith("none")
        assert config["eval"]["required_device"] == "cuda"
        assert config["eval"]["input_multiple"] == 1
        assert config["eval"]["actual_coding_protocol"] == "file-container"
        assert config["load"]["skip_prepare_smoke"] is True
        assert all(point["load"]["prepare_pretrained"] for point in points.values())
        assert all("converter" not in point["prepare"] for point in points.values())
        assert all(point["prepare"]["smoke"]["size"] == 32 for point in points.values())
        assert all(
            point["point"]["runtime"] == {"qp_shift": 0} for point in points.values()
        )

    assert len({point["load"]["path"] for point in nonaffine_points.values()}) == 3
    assert len({point["load"]["path"] for point in affine_points.values()}) == 10


def test_iwave_raw_mse_state_dicts_strict_load_when_available():
    points = {
        **dict(expand_multi_run(load_config(NONAFFINE_PLAN))),
        **dict(expand_multi_run(load_config(AFFINE_PLAN))),
    }
    if not all(
        (PROJECT_ROOT / point["prepare"]["source"]["path"]).is_file()
        for point in points.values()
    ):
        pytest.skip("iWave raw checkpoints are unavailable")

    for point in points.values():
        raw = torch.load(
            PROJECT_ROOT / point["prepare"]["source"]["path"],
            map_location="cpu",
            weights_only=True,
        )
        model_cfg = point["model"]
        result = IWaveMSE(
            initial_scale=model_cfg["initial_scale"],
            affine=model_cfg["affine"],
            model_qp=model_cfg["model_qp"],
            qp_scales=model_cfg["qp_scales"],
        ).load_state_dict(raw["state_dict"], strict=True)
        assert not result.missing_keys
        assert not result.unexpected_keys


def test_iwave_standard_artifacts_fresh_strict_load_when_available():
    points = (
        *dict(expand_multi_run(load_config(NONAFFINE_PLAN))).values(),
        *dict(expand_multi_run(load_config(AFFINE_PLAN))).values(),
    )
    if not all((PROJECT_ROOT / point["load"]["path"]).is_file() for point in points):
        pytest.skip("iWave standard artifacts are unavailable")

    models = tuple(load_standard_model(point) for point in points)
    assert [model.model_qp for model in models] == list(range(13))
    assert [model.affine for model in models] == [False] * 3 + [True] * 10


@pytest.mark.skipif(not torch.cuda.is_available(), reason="iWave coding requires CUDA")
def test_iwave_actual_reference_container_when_explicitly_enabled():
    if os.environ.get("IWAVE_INTEGRATION") != "1":
        pytest.skip("set IWAVE_INTEGRATION=1 to run the CUDA coding probe")

    points = (
        dict(expand_multi_run(load_config(NONAFFINE_PLAN)))["q0"],
        dict(expand_multi_run(load_config(AFFINE_PLAN)))["q3"],
    )
    if not all((PROJECT_ROOT / point["load"]["path"]).is_file() for point in points):
        pytest.skip("iWave standard artifacts are unavailable")

    image = (
        torch.arange(3 * 32 * 32, device="cuda", dtype=torch.float32)
        .reshape(1, 3, 32, 32)
        .remainder(256)
        / 255.0
    )
    for point in points:
        model = load_standard_model(point).cuda().eval()
        payload = model.compress_file_container(image, (32, 32))
        decoded = model.decompress_file_container(payload)
        torch.cuda.synchronize()

        assert payload
        assert decoded.shape == image.shape
        assert torch.isfinite(decoded).all()


def test_iwave_cards_dispatch_every_label_to_actual_and_estimate(monkeypatch):
    points = [
        *eval_v3.card_points(load_config(NONAFFINE_PLAN), None),
        *eval_v3.card_points(load_config(AFFINE_PLAN), None),
    ]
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

    assert len(calls) == 13 * len(datasets) * 2
    assert {run_id for run_id, _, _, _ in calls} == {"mse-nonaffine", "mse-affine"}
    assert {tuple(runtime.items()) for _, runtime, _, _ in calls} == {
        (("qp_shift", 0),)
    }
    assert {mode for _, _, _, mode in calls} == {"actual", "estimate"}
