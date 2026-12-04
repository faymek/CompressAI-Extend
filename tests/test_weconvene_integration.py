import os

from pathlib import Path
from types import SimpleNamespace

import pytest
import tomllib
import torch

from compressai.evaluation import batch as eval_v3
from compressai.model_config import load_config

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WECONVENE_PLAN = PROJECT_ROOT / "conf" / "plan" / "weconvene-mse.yaml"
RAW_CHECKPOINT = (
    PROJECT_ROOT / "weights" / "raw" / "weconvene" / "0.013checkpoint_best.pth.tar"
)
LABELS = [
    "mse-l0025",
    "mse-l0035",
    "mse-l0067",
    "mse-l013",
    "mse-l025",
    "mse-l05",
]


def test_weconvene_card_is_a_converter_free_six_point_mse_curve():
    config = load_config(WECONVENE_PLAN)
    points = dict(eval_v3.card_points(config, None))

    assert list(points) == LABELS
    for label, point in points.items():
        assert point["run_id"] == label
        assert point["point"]["label"] == label
        assert point["load"]["prepare_pretrained"] is True
        assert point["prepare"]["source"]["state_dict_key"] == "state_dict"
        assert "converter" not in point["prepare"]
        assert point["model"] == {
            "type": "compressai.models.weconvene.WeConvene",
            "config": [2, 2, 2, 2, 2, 2],
            "head_dim": [8, 16, 32, 32, 16, 8],
            "drop_path_rate": 0.0,
            "N": 128,
            "M": 320,
            "num_slices": 5,
            "max_support_slices": 5,
            "wavelet": "haar",
        }


def test_weconvene_card_has_its_own_pywavelets_runtime_group():
    config = load_config(WECONVENE_PLAN)
    assert config["card"]["runtime"]["uv_group"] == "lic-weconvene"
    assert config["eval"]["required_device"] == "cuda"
    assert config["eval"]["input_multiple"] == 128
    assert config["eval"]["padding"] == "symmetric"
    assert config["eval"]["padding_mode"] == "constant"

    with (PROJECT_ROOT / "pyproject.toml").open("rb") as handle:
        pyproject = tomllib.load(handle)
    for dependencies in (
        pyproject["dependency-groups"]["lic-weconvene"],
        pyproject["project"]["optional-dependencies"]["weconvene"],
    ):
        assert dependencies == ["PyWavelets>=1.4,<2"]
        assert not any("timm" in value.lower() for value in dependencies)
        assert not any("pytorch_wavelets" in value.lower() for value in dependencies)


def test_weconvene_release_state_layout_uses_shared_pywavelets_layers():
    pytest.importorskip("pywt")
    from compressai.models.weconvene import WeConvene

    model = WeConvene().cpu().eval()
    state = model.state_dict()
    assert len(state) == 1542
    assert set(key for key in state if key.startswith("dwt.")) == {
        "dwt.w_ll",
        "dwt.w_lh",
        "dwt.w_hl",
        "dwt.w_hh",
    }
    assert tuple(state["idwt.filters"].shape) == (4, 1, 2, 2)
    assert tuple(state["lrp_transforms_real.0.0.weight"].shape) == (224, 384, 3, 3)
    assert tuple(state["lrp_transforms_imag.0.0.weight"].shape) == (224, 832, 3, 3)
    with pytest.raises(ValueError, match="N=128 and M=320"):
        WeConvene(N=64, M=160)


def test_weconvene_card_dispatches_all_labels_to_actual_and_estimate(monkeypatch):
    config = load_config(WECONVENE_PLAN)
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
        (label, dataset, mode)
        for label in LABELS
        for dataset in datasets
        for mode in ("actual", "estimate")
    ]


@pytest.mark.slow
def test_weconvene_raw_checkpoint_actual_roundtrip_when_explicitly_enabled():
    if os.environ.get("WECONVENE_INTEGRATION") != "1":
        pytest.skip(
            "set WECONVENE_INTEGRATION=1 to run the released CUDA checkpoint gate"
        )
    pytest.importorskip("pywt")
    if not torch.cuda.is_available():
        pytest.skip("WeConvene actual-coding gate requires CUDA")
    if not RAW_CHECKPOINT.is_file():
        pytest.skip("released WeConvene raw checkpoint is not available")

    from compressai.models.weconvene import WeConvene

    state = torch.load(RAW_CHECKPOINT, map_location="cpu", weights_only=True)[
        "state_dict"
    ]
    model = WeConvene().cuda().eval()
    model.load_state_dict(state, strict=True)
    model.update(force=True)
    image = torch.rand(1, 3, 256, 256, device="cuda")
    with torch.inference_mode():
        encoded = model.compress(image)
        decoded = model.decompress(encoded["strings"], encoded["shape"])["x_hat"]
    assert decoded.shape == image.shape
    assert torch.isfinite(decoded).all()
    assert [len(group) for group in encoded["strings"]] == [1, 1, 1]
