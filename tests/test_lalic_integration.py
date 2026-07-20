import tomllib

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from my import eval_v3
from my.model_zoo import (
    STANDARD_CHECKPOINT_FORMAT,
    load_config,
    load_file_symbol,
    load_standard_model,
    model_definition,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
LALIC_PLAN = PROJECT_ROOT / "conf" / "plan" / "lalic-mse.yaml"


def test_lalic_converter_normalizes_only_explicit_author_compatibility_keys():
    converter = load_file_symbol(
        "examples/convert_lalic_checkpoint.py", "convert_lalic_state_dict"
    )
    converted = converter(
        {
            "module.g_a.0.weight": torch.ones(1),
            "module.block.downsample.weight": torch.ones(1),
            "module.entropy_bottleneck.matrices.0": torch.ones(1),
        }
    )

    assert set(converted) == {
        "g_a.0.weight",
        "block.skip.weight",
        "entropy_bottleneck._matrix0",
    }


def test_lalic_card_is_one_complete_cuda_mse_curve_with_isolated_uv_group():
    config = load_config(LALIC_PLAN)
    points = dict(eval_v3.card_points(config, None))

    assert config["id"] == "lalic"
    assert config["card"]["objective"] == "mse"
    assert config["card"]["runtime"]["uv_group"] == "lic-lalic"
    assert config["eval"]["required_device"] == "cuda"
    assert list(points) == [
        "mse-l0018",
        "mse-l0035",
        "mse-l0067",
        "mse-l013",
        "mse-l025",
        "mse-l0483",
    ]
    assert all(point["load"]["prepare_pretrained"] for point in points.values())
    assert all(point["prepare"]["source"]["sha256"] for point in points.values())
    assert all(
        point["load"]["path"].startswith("weights/lalic/") for point in points.values()
    )

    with (PROJECT_ROOT / "pyproject.toml").open("rb") as handle:
        pyproject = tomllib.load(handle)
    assert "lic-lalic" in pyproject["dependency-groups"]
    assert "lalic" in pyproject["project"]["optional-dependencies"]


def test_lalic_standard_artifact_strict_loads_without_native_side_effects(
    monkeypatch, tmp_path
):
    from compressai.models import lalic

    def unexpected_extension_load():
        raise AssertionError("strict loading must not JIT-compile BiWKV4")

    monkeypatch.setattr(lalic, "load_biwkv4", unexpected_extension_load)
    model = lalic.LALIC(
        N=16,
        M=16,
        dims=[16, 16, 16, 16, 16, 16],
        depths=[0, 0, 0, 0],
        groups=[4, 4, 4, 4],
        use_ckpt=False,
    )
    artifact_path = tmp_path / "lalic-tiny.caext.pth"
    config = {
        "id": "lalic-test",
        "run_id": "tiny",
        "model": {
            "type": "compressai.models.lalic.LALIC",
            "N": 16,
            "M": 16,
            "dims": [16, 16, 16, 16, 16, 16],
            "depths": [0, 0, 0, 0],
            "groups": [4, 4, 4, 4],
            "use_ckpt": False,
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
                "model_id": "lalic-test",
                "run_id": "tiny",
                "model": model_definition(config),
            },
        },
        artifact_path,
    )

    loaded = load_standard_model(config)

    assert isinstance(loaded, lalic.LALIC)
    assert loaded.groups == [4, 4, 4, 4]
    assert any(key.startswith("latent_codec.hyper.") for key in loaded.state_dict())
    assert not any(key.startswith("latent_codec.z.") for key in loaded.state_dict())
    assert not loaded.training
    with pytest.raises(RuntimeError, match="inference-only"):
        loaded.train()


def test_lalic_rejects_incompatible_architecture_arguments(monkeypatch):
    from compressai.models import lalic

    monkeypatch.setattr(lalic, "load_biwkv4", lambda: None)
    with pytest.raises(ValueError, match="M must equal dims\\[3\\]"):
        lalic.LALIC(M=16, dims=[16, 16, 16, 32, 16, 16])
    with pytest.raises(ValueError, match="groups must sum to M"):
        lalic.LALIC(
            N=16,
            M=16,
            dims=[16, 16, 16, 16, 16, 16],
            depths=[0, 0, 0, 0],
            groups=[4, 4, 4],
        )


def test_lalic_card_dispatches_every_label_to_actual_and_estimate(monkeypatch):
    config = load_config(LALIC_PLAN)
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
    monkeypatch.setattr(eval_v3, "load_standard_model", lambda config: NoopModel())
    monkeypatch.setattr(eval_v3, "sha256_file", lambda path: "test-artifact")
    monkeypatch.setattr(eval_v3, "evaluate_dataset_mode", fake_evaluate_dataset_mode)
    args = SimpleNamespace(device="cuda", max_images=None, verbose=False)
    datasets = ["Kodak", "CLIC20-pro-val", "Tecnick"]

    for label, point in points:
        eval_v3.evaluate_point(label, point, datasets, ("actual", "estimate"), args)

    assert len(calls) == len(points) * len(datasets) * 2
    assert {mode for _, _, mode in calls} == {"actual", "estimate"}
    assert {run_id for run_id, _, _ in calls} == {
        "mse-l0018",
        "mse-l0035",
        "mse-l0067",
        "mse-l013",
        "mse-l025",
        "mse-l0483",
    }
