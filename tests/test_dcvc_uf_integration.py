import os

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from compressai.checkpoints import load_standard_model
from compressai.evaluation import batch as eval_v3
from compressai.model_config import expand_multi_run, instantiate_model, load_config
from compressai.models import DCVCUFIntra as PublicDCVCUFIntra
from compressai.models.dcvc_uf import DCVCUFIntra

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PLAN = PROJECT_ROOT / "conf" / "plan" / "dcvc-uf-intra-mse.yaml"
RAW = PROJECT_ROOT / "weights" / "raw" / "dcvc-uf" / "cvpr2026_image.pth.tar"


def test_dcvc_uf_card_is_one_four_point_default_sample_of_the_64_qp_curve():
    config = load_config(PLAN)
    points = dict(expand_multi_run(config))

    assert config["id"] == "dcvc-uf-intra"
    assert config["run_id"] == "mse-q00-q63"
    assert config["status"] == "integrated"
    assert config["card"]["objective"] == "mse"
    assert config["card"]["runtime"]["uv_group"] == "none"
    assert config["card"]["runtime"]["third_party_compute"] == "none-target-runtime"
    reproduction = config["card"]["reproduction"]
    assert reproduction["status"] == "integrated"
    assert reproduction["standard_batch"] == {
        "status": "complete",
        "result": "results/dcvc-uf-intra-mse-q00-q63.json",
        "sha256": "4a50c77896ca3cc4f8569cefc16412c65e0fe445eea47c7d77d12f9c835b9b10",
        "records": 1320,
    }
    assert reproduction["integrated_points"] == ["q00", "q21", "q42", "q63"]
    assert reproduction["remaining_points"] == []
    assert config["eval"]["required_device"] == "cuda"
    assert config["eval"]["input_multiple"] == 16
    assert config["eval"]["padding"] == "trailing"
    assert config["eval"]["padding_mode"] == "replicate"
    assert config["eval"]["metric_round_to_8bit"] is True
    assert config["eval"]["actual_coding_protocol"] == "standard"
    assert list(points) == ["q00", "q21", "q42", "q63"]
    assert [point["point"]["runtime"] for point in points.values()] == [
        {"q_index": index} for index in (0, 21, 42, 63)
    ]
    assert {point["load"]["path"] for point in points.values()} == {
        "weights/dcvc-uf/dcvc-uf-intra-mse-q00-q63.caext.pth"
    }
    assert all(point["load"]["prepare_pretrained"] for point in points.values())
    assert all("converter" not in point["prepare"] for point in points.values())
    assert PublicDCVCUFIntra is DCVCUFIntra


def test_dcvc_uf_raw_checkpoint_strict_loads_without_a_converter_when_available():
    if not RAW.is_file():
        pytest.skip("DCVC-UF-Intra raw checkpoint is unavailable")

    config = dict(expand_multi_run(load_config(PLAN)))["q00"]
    raw = torch.load(RAW, map_location="cpu", weights_only=True)
    model = instantiate_model(config).eval()
    result = model.load_state_dict(raw, strict=True)

    assert isinstance(model, DCVCUFIntra)
    assert not result.missing_keys
    assert not result.unexpected_keys
    assert model.q_scale_enc.shape == (64, 384)
    assert model.bit_estimator_z.h.shape == (64, 128, 4)


def test_dcvc_uf_update_state_fresh_strict_loads_when_raw_is_available():
    if not RAW.is_file():
        pytest.skip("DCVC-UF-Intra raw checkpoint is unavailable")

    raw = torch.load(RAW, map_location="cpu", weights_only=True)
    model = DCVCUFIntra().eval()
    model.load_state_dict(raw, strict=True)
    assert model.update(force=True)

    state = model.state_dict()
    fresh = DCVCUFIntra().eval()
    result = fresh.load_state_dict(state, strict=True)

    assert not result.missing_keys
    assert not result.unexpected_keys
    assert state["_z_quantized_cdf"].shape == (64 * 128, 19)
    assert state["_gaussian_quantized_cdf"].shape == (128, 19)


def test_dcvc_uf_runtime_selects_only_checkpoint_held_qps():
    model = DCVCUFIntra()
    model.configure_runtime({"q_index": 63})
    assert model.q_index == 63
    with pytest.raises(ValueError, match="only 'q_index'"):
        model.configure_runtime({"index": 0})
    with pytest.raises(ValueError, match="must be in"):
        model.configure_runtime({"q_index": 64})


def test_dcvc_uf_internal_hyper_padding_replicates_author_proxy_edges():
    y = torch.tensor([[[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]]])

    padded = DCVCUFIntra._pad_y_for_hyper(y)

    assert padded.shape == (1, 1, 4, 4)
    assert torch.equal(
        padded,
        torch.tensor(
            [
                [
                    [
                        [1.0, 2.0, 3.0, 3.0],
                        [4.0, 5.0, 6.0, 6.0],
                        [4.0, 5.0, 6.0, 6.0],
                        [4.0, 5.0, 6.0, 6.0],
                    ]
                ]
            ]
        ),
    )


def test_dcvc_uf_standard_artifact_fresh_strict_load_when_available():
    points = dict(expand_multi_run(load_config(PLAN)))
    artifact = PROJECT_ROOT / points["q00"]["load"]["path"]
    if not artifact.is_file():
        pytest.skip("DCVC-UF-Intra standard artifact is unavailable")

    q00 = load_standard_model(points["q00"])
    q63 = load_standard_model(points["q63"])
    assert isinstance(q00, DCVCUFIntra)
    assert q00.q_index == 0
    assert q63.q_index == 63


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="DCVC-UF coding requires CUDA"
)
def test_dcvc_uf_actual_rans_round_trip_when_explicitly_enabled():
    if os.environ.get("DCVC_UF_INTEGRATION") != "1":
        pytest.skip("set DCVC_UF_INTEGRATION=1 to run the CUDA coding probe")

    point = dict(expand_multi_run(load_config(PLAN)))["q00"]
    artifact = PROJECT_ROOT / point["load"]["path"]
    if not artifact.is_file():
        pytest.skip("DCVC-UF-Intra standard artifact is unavailable")

    model = load_standard_model(point).cuda().eval()
    image = torch.rand(1, 3, 64, 64, device="cuda")
    encoded = model.compress(image)
    decoded = model.decompress(encoded["strings"], encoded["shape"])["x_hat"]
    torch.cuda.synchronize()

    assert decoded.shape == image.shape
    assert torch.isfinite(decoded).all()
    assert len(encoded["strings"]) == 1
    assert isinstance(encoded["strings"][0], bytes)


def test_dcvc_uf_card_dispatches_every_label_to_actual_and_estimate(monkeypatch):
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
    assert {run_id for run_id, _, _, _ in calls} == {"mse-q00-q63"}
    assert {tuple(runtime.items()) for _, runtime, _, _ in calls} == {
        (("q_index", index),) for index in (0, 21, 42, 63)
    }
    assert {mode for _, _, _, mode in calls} == {"actual", "estimate"}
