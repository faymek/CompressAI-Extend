from pathlib import Path
from types import SimpleNamespace

import pytest
import tomllib
import torch

from compressai.checkpoints import STANDARD_CHECKPOINT_FORMAT, load_standard_model
from compressai.evaluation import batch as eval_v3
from compressai.model_config import load_config, model_definition

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CMIC_PLAN = PROJECT_ROOT / "conf" / "plan" / "cmic-mse.yaml"


def _cmic_module_with_stubbed_scan(monkeypatch):
    pytest.importorskip("pywt")
    from compressai.models import cmic

    def scan(input_tensor, *_args, **_kwargs):
        return torch.zeros_like(input_tensor)

    monkeypatch.setattr(cmic, "_require_selective_scan", lambda: scan)
    return cmic


def test_cmic_card_keeps_raw_checkpoint_loading_converter_free():
    config = load_config(CMIC_PLAN)
    points = dict(eval_v3.card_points(config, None))

    assert list(points) == [
        "mse-l0017",
        "mse-l0025",
        "mse-l0035",
        "mse-l0067",
        "mse-l013",
        "mse-l025",
        "mse-l05",
    ]
    assert all("converter" not in point["prepare"] for point in points.values())
    assert all(
        point["prepare"]["source"]["state_dict_key"] is None
        for point in points.values()
    )
    assert all(point["load"]["prepare_pretrained"] for point in points.values())


def test_cmic_card_is_one_complete_cuda_mse_curve_with_isolated_uv_group():
    config = load_config(CMIC_PLAN)

    assert config["id"] == "cmic"
    assert config["card"]["objective"] == "mse"
    assert config["card"]["runtime"]["uv_group"] == "lic-cmic"
    assert config["eval"]["required_device"] == "cuda"
    assert config["eval"]["input_multiple"] == 64
    assert config["eval"]["padding"] == "trailing"
    assert config["eval"]["padding_mode"] == "replicate"

    with (PROJECT_ROOT / "pyproject.toml").open("rb") as handle:
        pyproject = tomllib.load(handle)
    assert "lic-cmic" in pyproject["dependency-groups"]
    assert "cmic" in pyproject["project"]["optional-dependencies"]
    for dependency_set in (
        pyproject["dependency-groups"]["lic-cmic"],
        pyproject["project"]["optional-dependencies"]["cmic"],
    ):
        assert "mamba-ssm" in dependency_set
        assert "causal-conv1d" in dependency_set
        assert any(value.startswith("PyWavelets") for value in dependency_set)
        assert "pytorch_wavelets" not in dependency_set
        assert not any("basicsr" in value.lower() for value in dependency_set)
    assert pyproject["tool"]["uv"]["extra-build-dependencies"]["mamba-ssm"] == ["torch"]
    assert pyproject["tool"]["uv"]["extra-build-variables"]["mamba-ssm"] == {
        "MAMBA_FORCE_BUILD": "TRUE"
    }


def test_cmic_reports_a_missing_selective_scan_dependency(monkeypatch):
    from compressai.models import cmic

    monkeypatch.setattr(cmic, "selective_scan_fn", None)
    monkeypatch.setattr(cmic, "_MAMBA_IMPORT_ERROR", ImportError("not installed"))
    with pytest.raises(ModuleNotFoundError, match="lic-cmic"):
        cmic._require_selective_scan()


def test_cmic_standard_artifact_strict_loads_with_legacy_raw_layout(
    monkeypatch, tmp_path
):
    cmic = _cmic_module_with_stubbed_scan(monkeypatch)
    from compressai.layers.wave.pywavelets import PyWaveletsDWT2D, PyWaveletsIDWT2D
    from compressai.models._helpers.auxt import OLP
    from compressai.models.base import SimpleVAECompressionModel

    model = cmic.CMIC(N=16, M=16, groups=[4, 4, 4, 4]).cpu().eval()
    artifact_path = tmp_path / "cmic-tiny.caext.pth"
    config = {
        "id": "cmic-test",
        "run_id": "tiny",
        "model": {
            "type": "compressai.models.cmic.CMIC",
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
                "model_id": "cmic-test",
                "run_id": "tiny",
                "model": model_definition(config),
            },
        },
        artifact_path,
    )

    loaded = load_standard_model(config)

    assert isinstance(loaded, cmic.CMIC)
    assert cmic.CMIC.forward is SimpleVAECompressionModel.forward
    assert isinstance(loaded.g_a.AuxT_enc[0].dwt, PyWaveletsDWT2D)
    assert isinstance(loaded.g_s.AuxT_dec[0].idwt, PyWaveletsIDWT2D)
    assert any(isinstance(module, OLP) for module in loaded.modules())
    keys = loaded.state_dict()
    assert any(".OLP.linear.weight" in key for key in keys)
    assert any(key.endswith(".dwt.w_ll") for key in keys)
    assert any(key.endswith(".idwt.filters") for key in keys)
    assert any(key.startswith("latent_codec.hyper.") for key in keys)
    assert not any(key.startswith("latent_codec.z.") for key in keys)
    assert not loaded.training


def test_cmic_card_dispatches_every_label_to_actual_and_estimate(monkeypatch):
    config = load_config(CMIC_PLAN)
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
        "mse-l0025",
        "mse-l0035",
        "mse-l0067",
        "mse-l013",
        "mse-l025",
        "mse-l05",
    }
