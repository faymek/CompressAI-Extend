"""Regression coverage for the model-local FlashGMM compatibility path."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from compressai.model_config import expand_multi_run, load_config
from compressai.models.flashgmm import FlashGMMCheng2020AnchorCheckerboardGMMv2
from compressai.models.flashgmm import coder as flashgmm_coder

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PLAN_PATH = PROJECT_ROOT / "conf/plan/flashgmm-cheng2020-gmmv2-mse.yaml"
RAW_Q013 = (
    PROJECT_ROOT
    / "weights/raw/flashgmm/0.013Cheng2020AnchorCheckerboardGMMv2_checkpoint_best.pth.tar"
)


def _raw_state_dict() -> dict[str, torch.Tensor]:
    checkpoint = torch.load(RAW_Q013, map_location="cpu", weights_only=True)
    return checkpoint["state_dict"]


def _model_from_raw() -> FlashGMMCheng2020AnchorCheckerboardGMMv2:
    model = FlashGMMCheng2020AnchorCheckerboardGMMv2(N=192, K=4)
    model.load_state_dict(_raw_state_dict(), strict=True)
    return model


def test_flashgmm_raw_checkpoint_strict_loads_without_converter() -> None:
    model = _model_from_raw()
    state_keys = set(model.state_dict())
    assert "latent_codec.hyper.entropy_bottleneck.quantiles" in state_keys
    assert "latent_codec.z.entropy_bottleneck.quantiles" not in state_keys
    assert model.latent_codec.y.y.gaussian_mixture_conditional.K == 4


def test_flashgmm_scalar_rans_roundtrip_all_explicit_approximations() -> None:
    torch.manual_seed(7)
    symbols = torch.randint(-8, 9, (257,), dtype=torch.int32)
    symbols[0] = 123
    symbols[1] = -456
    scales = torch.rand(257, 4).mul_(3).add_(0.11)
    means = torch.randn(257, 4)
    weights = torch.softmax(torch.randn(257, 4), dim=1)

    for approximation in ("polya", "a-and-s", "logistic"):
        bitstream = flashgmm_coder.encode(
            symbols,
            scales,
            means,
            weights,
            approximation=approximation,
        )
        decoded = flashgmm_coder.decode(
            bitstream,
            scales,
            means,
            weights,
            maximum_abs_value=500,
            approximation=approximation,
        )
        torch.testing.assert_close(decoded, symbols)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA inference")
def test_flashgmm_cuda_actual_coding_roundtrip_uses_model_local_extension() -> None:
    model = _model_from_raw().eval().cuda()
    model.update(force=True)
    x = torch.rand(1, 3, 128, 128, device="cuda")

    with torch.inference_mode():
        forward = model(x)
        coded = model.compress(x)
        decoded = model.decompress(coded["strings"], coded["shape"])

    assert decoded["x_hat"].shape == x.shape
    assert torch.isfinite(decoded["x_hat"]).all()
    torch.testing.assert_close(decoded["x_hat"], forward["x_hat"], atol=2e-6, rtol=0)
    assert len(coded["strings"]) == 3
    assert all(isinstance(stream, tuple) for stream in coded["strings"][:2])


def test_flashgmm_card_keeps_the_coder_model_local_and_converter_free() -> None:
    config = load_config(PLAN_PATH)
    assert config["card"]["runtime"]["uv_group"] == "none"
    assert config["model"]["approximation"] == "polya"
    assert all(
        "converter" not in point["prepare"] for _, point in expand_multi_run(config)
    )
