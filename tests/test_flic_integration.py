from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import tomllib
import torch

from compressai.evaluation import batch as eval_v3
from compressai.model_config import expand_multi_run, load_config

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FLIC_PLAN = PROJECT_ROOT / "conf" / "plan" / "flic-mse.yaml"


def test_flic_card_is_one_complete_cuda_mse_curve_with_bundled_coder():
    config = load_config(FLIC_PLAN)
    points = dict(expand_multi_run(config))

    assert config["id"] == "flic"
    assert config["card"]["objective"] == "mse"
    assert config["card"]["runtime"]["uv_group"] == "none"
    assert config["eval"]["required_device"] == "cuda"
    assert config["eval"]["input_multiple"] == 256
    assert config["eval"]["padding"] == "symmetric"
    assert config["eval"]["padding_mode"] == "constant"
    assert config["model"]["use_tca_cache"] is False
    assert config["model"]["range_backend"] == "batch"
    assert list(points) == [
        "mse-l0018",
        "mse-l0035",
        "mse-l0067",
        "mse-l013",
        "mse-l025",
        "mse-l0483",
    ]
    assert all(point["load"]["prepare_pretrained"] for point in points.values())
    assert all("converter" not in point["prepare"] for point in points.values())
    assert all(point["prepare"]["source"]["sha256"] for point in points.values())
    assert all(
        point["load"]["path"].startswith("weights/flic/") for point in points.values()
    )

    with (PROJECT_ROOT / "pyproject.toml").open("rb") as handle:
        pyproject = tomllib.load(handle)
    assert pyproject["project"]["optional-dependencies"]["flic"] == ["range-coder==1.1"]
    assert pyproject["dependency-groups"]["lic-flic"] == ["range-coder==1.1"]


def test_flic_legacy_entropy_key_normalization_strict_loads_without_range_coder():
    from compressai.models.flic import FrequencyAwareTransFormer

    model = FrequencyAwareTransFormer()
    assert model.use_tca_cache is False
    assert model.range_backend == "batch"
    standard = model.state_dict()
    raw = OrderedDict()
    for key, value in standard.items():
        legacy_key = key
        for modern, legacy in (
            ("entropy_bottleneck.matrices.", "entropy_bottleneck._matrix"),
            ("entropy_bottleneck.biases.", "entropy_bottleneck._bias"),
            ("entropy_bottleneck.factors.", "entropy_bottleneck._factor"),
        ):
            if key.startswith(modern):
                legacy_key = legacy + key.removeprefix(modern)
                break
        raw[legacy_key] = value

    assert any(key.startswith("entropy_bottleneck._matrix") for key in raw)
    model.load_state_dict(raw, strict=True)
    normalized = model.normalize_legacy_state_dict(raw)
    assert (
        normalized["entropy_bottleneck.matrices.0"]
        is raw["entropy_bottleneck._matrix0"]
    )

    prepared = OrderedDict(standard)
    prefix = "gaussian_conditional._entropy_model."
    prepared[prefix + "_offset"] = torch.zeros(2, dtype=torch.int32)
    prepared[prefix + "_quantized_cdf"] = torch.zeros(2, 3, dtype=torch.int32)
    prepared[prefix + "_cdf_length"] = torch.ones(2, dtype=torch.int32)
    prepared[prefix + "_indexes_table"] = torch.zeros(1, 2, 2)
    prepared[prefix + "_prior_mean"] = torch.zeros(1, 2)
    prepared[prefix + "_prior_scale"] = torch.ones(1, 2)
    fresh = FrequencyAwareTransFormer()
    fresh.load_state_dict(prepared, strict=True)
    assert fresh.gaussian_conditional._entropy_model._quantized_cdf.shape == (2, 3)


def test_flic_batch_range_codec_round_trips_dynamic_cdf_rows():
    pytest.importorskip("compressai._flic_range")
    from compressai.models.flic.range_codec import encode_sequence, open_decoder

    cdf = np.asarray(
        [[0, 2, 5, 65536], [0, 3, 11, 65536], [0, 1, 7, 65536]],
        dtype=np.int32,
    )
    symbols = np.asarray([1, 0, 2], dtype=np.int32)
    bitstream = encode_sequence(symbols, cdf)
    decoded = open_decoder(bitstream).decode_many(cdf, 16)

    assert decoded.dtype == np.int32
    assert np.array_equal(decoded, symbols)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="FLIC cache is CUDA-only")
def test_flic_tca_cache_matches_the_uncached_causal_prediction_on_cuda():
    from compressai.models.flic.tca import TCA_EntropyModel

    torch.manual_seed(7)
    model = TCA_EntropyModel(dim=80, depth=2, ratio=1, slices=5).cuda().eval()
    y = torch.randn(1, 80, 8, 8, device="cuda")
    hyper = torch.randn(1, 160, 8, 8, device="cuda")
    full = model(hyper, y)
    state = model.begin_incremental(hyper)
    channels = 16
    cached_groups = [model.advance_incremental(state, None)]
    cached_groups.extend(
        model.advance_incremental(
            state, y[:, (index - 1) * channels : index * channels]
        )
        for index in range(1, 5)
    )
    cached = tuple(
        torch.cat([group[index] for group in cached_groups], 1) for index in range(3)
    )
    torch.cuda.synchronize()
    assert all(
        torch.allclose(left, right, rtol=2e-4, atol=2e-4)
        for left, right in zip(full, cached)
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="FLIC CDF path is CUDA-only")
def test_flic_cuda_cdf_rows_are_valid_fixed_precision_tables():
    from compressai.models.flic.model import FrequencyAwareTransFormer

    model = object.__new__(FrequencyAwareTransFormer)
    torch.nn.Module.__init__(model)
    model.lower_bound = 0.01
    means = torch.tensor([[[[0.2, -0.3]], [[0.4, 0.1]]]], device="cuda")
    scales = torch.tensor([[[[0.3, 1.2]], [[0.7, 0.5]]]], device="cuda")
    minmax = 3
    rows = model._cdf_rows(means, scales, minmax)

    assert rows.shape == (1, 2, 2, 2 * minmax + 2)
    assert rows.dtype == np.int32
    assert np.all(rows[..., 0] == 0)
    assert np.all(rows[..., -1] == 1 << 16)
    assert np.all(np.diff(rows, axis=-1) >= 0)
    author_rows = model._author_cdf_rows(means, scales, minmax)
    assert np.abs(rows.astype(np.int64) - author_rows.astype(np.int64)).max() <= 8


@pytest.mark.skipif(not torch.cuda.is_available(), reason="FLIC CDF path is CUDA-only")
def test_flic_author_cdf_rows_remain_available_for_stream_diagnostics():
    from compressai.models.flic.model import FrequencyAwareTransFormer

    model = object.__new__(FrequencyAwareTransFormer)
    torch.nn.Module.__init__(model)
    model.lower_bound = 0.01
    means = torch.tensor([[[[0.2, -0.3]], [[0.4, 0.1]]]], device="cuda")
    scales = torch.tensor([[[[0.3, 1.2]], [[0.7, 0.5]]]], device="cuda")
    minmax = 3
    rows = model._author_cdf_rows(means, scales, minmax)
    samples = np.arange(0, 2 * minmax + 1)
    expected = np.empty_like(rows)
    for height in range(means.size(-2)):
        for width in range(means.size(-1)):
            for channel in range(means.size(1)):
                pmf = model._likelihood(
                    torch.tensor(samples, device="cuda"),
                    scales[0, channel, height, width],
                    means[0, channel, height, width] + minmax,
                )
                pmf = np.clip(pmf.cpu().numpy(), 1.0 / 65536.0, 1.0)
                pmf = np.round(pmf / np.sum(pmf) * 65536.0)
                expected[height, width, channel] = np.asarray(
                    [0, *[int(value) for value in np.add.accumulate(pmf)]],
                    dtype=np.int64,
                )
    assert np.array_equal(rows, expected)


def test_flic_card_dispatches_every_label_to_actual_and_estimate(monkeypatch):
    config = load_config(FLIC_PLAN)
    points = eval_v3.card_points(config, None)
    calls = []

    class NoopModel(torch.nn.Module):
        def to(self, *args, **kwargs):
            return self

    def fake_evaluate_dataset_mode(model, config, dataset, mode, **kwargs):
        calls.append((config["run_id"], dataset, mode))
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
    assert {mode for _, _, mode in calls} == {"actual", "estimate"}
    assert {run_id for run_id, _, _ in calls} == {
        "mse-l0018",
        "mse-l0035",
        "mse-l0067",
        "mse-l013",
        "mse-l025",
        "mse-l0483",
    }
