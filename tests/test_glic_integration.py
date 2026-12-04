from pathlib import Path
from types import SimpleNamespace

import pytest
import tomllib
import torch

from compressai.checkpoints import STANDARD_CHECKPOINT_FORMAT, load_standard_model
from compressai.evaluation import batch as eval_v3
from compressai.model_config import load_config, load_file_symbol, model_definition

PROJECT_ROOT = Path(__file__).resolve().parents[1]
GLIC_PLAN = PROJECT_ROOT / "conf" / "plan" / "glic-mse.yaml"


def test_glic_card_declares_native_wavelet_checkpoint_migration():
    config = load_config(GLIC_PLAN)
    points = dict(eval_v3.card_points(config, None))
    assert all(
        point["prepare"]["converter"]
        == {
            "file": "tools/checkpoints/converters/glic.py",
            "function": "convert_glic_state_dict",
        }
        for point in points.values()
    )
    assert all(
        ".dwt.transform.h0_col" in point["prepare"]["load"]["allowed_missing_suffixes"]
        for point in points.values()
    )


def test_glic_card_is_one_complete_cuda_mse_curve_with_isolated_uv_group():
    config = load_config(GLIC_PLAN)
    points = dict(eval_v3.card_points(config, None))

    assert config["id"] == "glic"
    assert config["card"]["objective"] == "mse"
    assert config["card"]["runtime"]["uv_group"] == "lic-glic"
    assert config["eval"]["required_device"] == "cuda"
    assert config["eval"]["padding"] == "trailing"
    assert config["eval"]["padding_mode"] == "replicate"
    assert list(points) == [
        "mse-l0017",
        "mse-l0035",
        "mse-l0067",
        "mse-l013",
        "mse-l025",
        "mse-l05",
    ]
    assert all(point["load"]["prepare_pretrained"] for point in points.values())
    assert all(
        point["prepare"]["source"]["state_dict_key"] is None
        for point in points.values()
    )
    assert all("converter" in point["prepare"] for point in points.values())
    assert all(
        point["load"]["path"].startswith("weights/glic/") for point in points.values()
    )
    reproduction = config["card"]["reproduction"]
    assert reproduction["standard_batch"] == ("native-wavelet-kodak-passed-2026-07-20")
    assert all(reproduction[label]["actual_coding"] == ["Kodak"] for label in points)
    assert all(
        reproduction[label]["historical_exact_backend"]["actual_coding"]
        == ["Kodak", "CLIC20-pro-val", "Tecnick"]
        for label in points
    )

    with (PROJECT_ROOT / "pyproject.toml").open("rb") as handle:
        pyproject = tomllib.load(handle)
    assert "lic-glic" in pyproject["dependency-groups"]
    assert "glic" in pyproject["project"]["optional-dependencies"]
    assert "pytorch_wavelets" in pyproject["dependency-groups"]["lic-glic"]
    assert "pytorch_wavelets" in pyproject["project"]["optional-dependencies"]["glic"]


def test_glic_standard_artifact_strict_loads_with_isolated_dependency(tmp_path):
    pytest.importorskip("pytorch_wavelets")
    from compressai.models.glic import GLIC

    model = GLIC(N=16, M=16, groups=[4, 4, 4, 4]).cpu().eval()
    artifact_path = tmp_path / "glic-tiny.caext.pth"
    config = {
        "id": "glic-test",
        "run_id": "tiny",
        "model": {
            "type": "compressai.models.glic.GLIC",
            "N": 16,
            "M": 16,
            "groups": [4, 4, 4, 4],
        },
        "load": {
            "path": str(artifact_path),
            "state_dict_key": "state_dict",
            "weights_only": True,
            "strict": True,
        },
    }
    torch.save(
        {
            "format": STANDARD_CHECKPOINT_FORMAT,
            "state_dict": model.state_dict(),
            "meta": {
                "model_id": "glic-test",
                "run_id": "tiny",
                "model": model_definition(config),
            },
        },
        artifact_path,
    )

    loaded = load_standard_model(config)

    assert isinstance(loaded, GLIC)
    assert loaded.groups == [4, 4, 4, 4]
    assert any(key.startswith("latent_codec.hyper.") for key in loaded.state_dict())
    assert not any(key.startswith("latent_codec.z.") for key in loaded.state_dict())
    assert not loaded.training


def test_glic_reuses_the_shared_auxt_blocks_and_base_forward():
    pytest.importorskip("pytorch_wavelets")
    from compressai.layers.wave import DWT2D, IDWT2D
    from compressai.models._helpers.auxt import OLP, WLS, iWLS
    from compressai.models.base import SimpleVAECompressionModel
    from compressai.models.glic import GLIC

    model = GLIC(N=16, M=16, groups=[4, 4, 4, 4])

    assert GLIC.forward is SimpleVAECompressionModel.forward
    assert any(isinstance(module, OLP) for module in model.modules())
    assert isinstance(model.g_a.AuxT_enc[0], WLS)
    assert isinstance(model.g_s.AuxT_dec[0], iWLS)
    assert not any(key.endswith("identity_matrix") for key in model.state_dict())
    assert any(".olp.linear.weight" in key for key in model.state_dict())
    assert not any(".OLP.linear.weight" in key for key in model.state_dict())
    assert isinstance(model.g_a.AuxT_enc[0].dwt, DWT2D)
    assert isinstance(model.g_s.AuxT_dec[0].idwt, IDWT2D)
    assert torch.isfinite(model.ortho_loss())


def test_glic_converter_preserves_projection_weights_and_drops_old_filters():
    converter = load_file_symbol(
        "tools/checkpoints/converters/glic.py", "convert_glic_state_dict"
    )
    state_dict = {
        "g_a.AuxT_enc.0.OLP.linear.weight": torch.ones(8, 12),
        "g_a.AuxT_enc.0.OLP.linear.bias": torch.zeros(8),
        "g_a.AuxT_enc.0.dwt.w_ll": torch.zeros(1),
        "g_a.AuxT_enc.0.dwt.w_lh": torch.zeros(1),
        "g_s.AuxT_dec.0.OLP.linear.weight": torch.ones(12, 8),
        "g_s.AuxT_dec.0.idwt.filters": torch.zeros(1),
        "latent_codec.hyper.entropy_bottleneck.quantiles": torch.zeros(3),
    }

    converted = converter(state_dict)

    assert "g_a.AuxT_enc.0.olp.linear.weight" in converted
    assert "g_a.AuxT_enc.0.olp.linear.bias" in converted
    assert "g_s.AuxT_dec.0.olp.linear.weight" in converted
    assert "latent_codec.hyper.entropy_bottleneck.quantiles" in converted
    assert not any(key.endswith(("w_ll", "w_lh", "filters")) for key in converted)


def test_glic_card_dispatches_every_label_to_actual_and_estimate(monkeypatch):
    config = load_config(GLIC_PLAN)
    points = eval_v3.card_points(config, None)
    calls = []

    class NoopModel(torch.nn.Module):
        def to(self, *args, **kwargs):
            return self

    def fake_evaluate_dataset_mode(model, config, dataset, mode, **kwargs):
        calls.append((config["run_id"], dataset, mode))
        return {
            "metrics": {
                "payload_bpp": 1.0,
                "psnr": 30.0,
                "ms_ssim": 0.9,
            }
        }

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
        "mse-l0017",
        "mse-l0035",
        "mse-l0067",
        "mse-l013",
        "mse-l025",
        "mse-l05",
    }
