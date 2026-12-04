import os

from pathlib import Path
from types import SimpleNamespace

import pytest
import tomllib
import torch

from compressai.checkpoints import STANDARD_CHECKPOINT_FORMAT, load_standard_model
from compressai.evaluation import batch as eval_v3
from compressai.model_config import load_config, model_definition

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MAMBAIC_PLAN = PROJECT_ROOT / "conf" / "plan" / "mambaic-mse.yaml"
RAW_CHECKPOINT = (
    PROJECT_ROOT / "weights" / "raw" / "mambaic" / "checkpoint-l025.pth.tar"
)


def test_mambaic_card_keeps_raw_checkpoint_loading_converter_free():
    config = load_config(MAMBAIC_PLAN)
    points = dict(eval_v3.card_points(config, None))

    assert list(points) == ["mse-l025"]
    point = points["mse-l025"]
    assert "converter" not in point["prepare"]
    assert point["prepare"]["source"]["state_dict_key"] == "state_dict"
    assert point["load"]["prepare_pretrained"] is True
    assert point["model"] == {
        "type": "compressai.models.mambaic.MambaIC",
        "depths": [2, 2, 9, 2],
        "drop_path_rate": 0.1,
        "N": 128,
        "M": 320,
        "num_slices": 5,
        "max_support_slices": 5,
    }


def test_mambaic_card_has_an_isolated_vmamba_runtime_group():
    config = load_config(MAMBAIC_PLAN)
    assert config["card"]["runtime"]["uv_group"] == "lic-mambaic"
    assert config["eval"]["required_device"] == "cuda"
    assert config["eval"]["input_multiple"] == 128
    assert config["eval"]["padding"] == "symmetric"
    assert config["eval"]["min_input_size"] == 256

    with (PROJECT_ROOT / "pyproject.toml").open("rb") as handle:
        pyproject = tomllib.load(handle)
    assert "lic-mambaic" in pyproject["dependency-groups"]
    assert "mambaic" in pyproject["project"]["optional-dependencies"]
    for dependencies in (
        pyproject["dependency-groups"]["lic-mambaic"],
        pyproject["project"]["optional-dependencies"]["mambaic"],
    ):
        assert "selective-scan" in dependencies
        assert any(value.startswith("ninja") for value in dependencies)
        assert not any("timm" in value.lower() for value in dependencies)
    vmamba_source = pyproject["tool"]["uv"]["sources"]["selective-scan"]
    assert vmamba_source["rev"] == "5cb8c1428e658eac023513f967d9f202a6687b8e"
    assert vmamba_source["subdirectory"] == "kernels/selective_scan"
    assert pyproject["tool"]["uv"]["extra-build-dependencies"]["selective-scan"] == [
        "torch",
        "wheel>=0.45",
    ]


def test_mambaic_card_marks_accepted_rate_gaps_as_known_problems():
    config = load_config(MAMBAIC_PLAN)
    reproduction = config["card"]["reproduction"]
    acceptances = config["eval"]["rate_gap_acceptances"]["mse-l025"]

    assert reproduction["status"] == "integrated"
    assert reproduction["standard_batch"] == "complete-user-accepted-rate-boundary"
    assert reproduction["known_issues"] == [
        {
            "id": "estimated-actual-rate-consistency",
            "severity": "problem",
            "status": "user-accepted",
            "labels": ["mse-l025"],
            "affected_datasets": {
                "CLIC20-pro-val": {
                    "observed_relative_gap_percent": 8.950450042693342,
                    "threshold_percent": 3.0,
                },
                "Tecnick": {
                    "observed_relative_gap_percent": 4.181855615447621,
                    "threshold_percent": 3.0,
                },
            },
            "note": (
                "The above-default gaps are accepted only for this card and label; "
                "they remain known problems rather than automatic passes."
            ),
        }
    ]
    assert acceptances["CLIC20-pro-val"]["user_accepted"] is True
    assert acceptances["Tecnick"]["user_accepted"] is True


def test_mambaic_standard_artifact_strict_loads_without_vmamba_import(tmp_path):
    from compressai.models.mambaic import MambaIC

    model = MambaIC(N=8, M=20, depths=[1, 1, 1, 1]).cpu().eval()
    artifact_path = tmp_path / "mambaic-tiny.caext.pth"
    config = {
        "id": "mambaic-test",
        "run_id": "tiny",
        "model": {
            "type": "compressai.models.mambaic.MambaIC",
            "N": 8,
            "M": 20,
            "depths": [1, 1, 1, 1],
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
                "model_id": "mambaic-test",
                "run_id": "tiny",
                "model": model_definition(config),
            },
        },
        artifact_path,
    )

    loaded = load_standard_model(config)
    keys = loaded.state_dict()
    assert isinstance(loaded, MambaIC)
    assert any(key.startswith("context_vss_1.") for key in keys)
    assert any(key.startswith("context_vss.0.") for key in keys)
    assert not loaded.training


def test_mambaic_card_dispatches_its_label_to_actual_and_estimate(monkeypatch):
    config = load_config(MAMBAIC_PLAN)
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

    for label, point in eval_v3.card_points(config, None):
        eval_v3.evaluate_point(label, point, datasets, ("actual", "estimate"), args)

    assert calls == [
        ("mse-l025", dataset, mode)
        for dataset in datasets
        for mode in ("actual", "estimate")
    ]


@pytest.mark.slow
def test_mambaic_raw_checkpoint_actual_roundtrip_when_explicitly_enabled():
    if os.environ.get("MAMBAIC_INTEGRATION") != "1":
        pytest.skip(
            "set MAMBAIC_INTEGRATION=1 to run the released CUDA checkpoint gate"
        )
    pytest.importorskip("selective_scan_cuda_core")
    if not torch.cuda.is_available():
        pytest.skip("MambaIC actual-coding gate requires CUDA")
    if not RAW_CHECKPOINT.is_file():
        pytest.skip("released MambaIC raw checkpoint is not available")

    from compressai.models.mambaic import MambaIC

    payload = torch.load(RAW_CHECKPOINT, map_location="cpu", weights_only=True)
    model = MambaIC().cuda().eval()
    model.load_state_dict(payload["state_dict"], strict=True)
    model.update(force=True)
    image = torch.rand(1, 3, 256, 256, device="cuda")
    with torch.inference_mode():
        encoded = model.compress(image)
        decoded = model.decompress(encoded["strings"], encoded["shape"])["x_hat"]
    assert decoded.shape == image.shape
    assert torch.isfinite(decoded).all()
