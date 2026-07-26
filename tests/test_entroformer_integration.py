import json
import os
import tomllib

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import compressai.models.entroformer as entroformer_module

from compressai.models.entroformer import (
    Entroformer,
    _finite_cdf_from_pmf,
    _from_tokens,
    _TransDecoder,
    _TransHyperScale,
)
from examples.convert_entroformer_checkpoint import validate_entroformer_tensor_export
from my import eval_v3
from my.model_zoo import (
    expand_multi_run,
    instantiate_model,
    load_config,
    load_standard_model,
)
from my.validate_eval_v3_result import validate_result

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PLAN = PROJECT_ROOT / "conf" / "plan" / "entroformer-unidirectional-mse.yaml"


def test_entroformer_card_is_one_safe_nine_point_cuda_mse_curve():
    config = load_config(PLAN)
    points = dict(expand_multi_run(config))

    assert config["id"] == "entroformer"
    assert config["card"]["objective"] == "mse"
    assert config["card"]["runtime"]["uv_group"] == "lic-entroformer"
    reproduction = config["card"]["reproduction"]
    assert reproduction["status"] == "integrated"
    assert reproduction["standard_batch"] == {
        "status": "complete-user-accepted-rate-boundary",
        "result": "results/entroformer-unidirectional-mse.json",
        "sha256": "31618646edc67c87811c4b00b4e4229f58146fa349fc6be40108eff0e6cca0b5",
        "records": 2970,
        "validator": "my.validate_eval_v3_result",
        "rate_gap_percent_range": [0.04036506218018153, 9.740965719219211],
    }
    assert reproduction["integrated_points"] == [
        "mse-l001",
        "mse-l002",
        "mse-l005",
        "mse-l01",
        "mse-l02",
        "mse-l05",
        "mse-l1",
        "mse-l2",
        "mse-l3",
    ]
    assert reproduction["remaining_points"] == []
    assert {
        (issue["labels"][0], dataset)
        for issue in reproduction["known_issues"]
        if issue["status"] == "user-accepted"
        for dataset in issue["affected_datasets"]
    } == {
        ("mse-l001", "Kodak"),
        ("mse-l001", "CLIC20-pro-val"),
        ("mse-l001", "Tecnick"),
        ("mse-l002", "Kodak"),
        ("mse-l002", "CLIC20-pro-val"),
        ("mse-l002", "Tecnick"),
        ("mse-l005", "CLIC20-pro-val"),
    }
    assert config["eval"]["required_device"] == "cuda"
    assert config["eval"]["input_multiple"] == 64
    assert config["eval"]["padding"] == "symmetric"
    assert config["eval"]["actual_coding_protocol"] == "standard"
    assert list(points) == [
        "mse-l001",
        "mse-l002",
        "mse-l005",
        "mse-l01",
        "mse-l02",
        "mse-l05",
        "mse-l1",
        "mse-l2",
        "mse-l3",
    ]
    assert all(point["load"]["prepare_pretrained"] for point in points.values())
    assert all(
        point["prepare"]["converter"]
        == {
            "file": "examples/convert_entroformer_checkpoint.py",
            "function": "validate_entroformer_tensor_export",
        }
        for point in points.values()
    )
    assert all(
        point["prepare"]["source"]["weights_only"] is True
        and "/extracted/" in point["prepare"]["source"]["path"]
        and point["prepare"]["source"]["raw_provenance"]["export_boundary"]
        == "isolated-author-environment"
        for point in points.values()
    )

    with (PROJECT_ROOT / "pyproject.toml").open("rb") as handle:
        pyproject = tomllib.load(handle)
    assert "lic-entroformer" in pyproject["dependency-groups"]
    assert "entroformer" in pyproject["project"]["optional-dependencies"]
    assert "torchac==0.9.3" in pyproject["dependency-groups"]["lic-entroformer"]


def test_entroformer_complete_result_keeps_accepted_gaps_explicit_when_available():
    result_path = PROJECT_ROOT / "results" / "entroformer-unidirectional-mse.json"
    if not result_path.is_file():
        pytest.skip("Entroformer complete result is unavailable")

    with result_path.open(encoding="utf-8") as handle:
        summary = validate_result(load_config(PLAN), json.load(handle))

    assert (
        summary["mse-l001"]["CLIC20-pro-val"]["rate_gap_status"]
        == "user-accepted-problem"
    )
    assert summary["mse-l002"]["Tecnick"]["rate_gap_status"] == "user-accepted-problem"
    assert (
        summary["mse-l005"]["CLIC20-pro-val"]["rate_gap_status"]
        == "user-accepted-problem"
    )
    assert summary["mse-l3"]["Tecnick"]["rate_gap_status"] == "passed"


def test_entroformer_safe_tensor_export_strict_loads_when_available():
    point = dict(expand_multi_run(load_config(PLAN)))["mse-l001"]
    source = PROJECT_ROOT / point["prepare"]["source"]["path"]
    if not source.is_file():
        pytest.skip("Entroformer safe tensor export is unavailable")

    payload = torch.load(source, map_location="cpu", weights_only=True)
    state_dict = validate_entroformer_tensor_export(payload["state_dict"])
    model = instantiate_model(point).eval()
    result = model.load_state_dict(state_dict, strict=True)

    assert isinstance(model, Entroformer)
    assert payload["format"] == "entroformer-author-tensor-export/v1"
    assert not result.missing_keys
    assert not result.unexpected_keys
    assert len(state_dict) == 180


def test_entroformer_tensor_export_validator_rejects_unsafe_or_incomplete_data():
    with pytest.raises(TypeError, match="string tensor"):
        validate_entroformer_tensor_export({"encode.weight": object()})
    with pytest.raises(KeyError, match="unexpected module prefixes"):
        validate_entroformer_tensor_export({"wrong.weight": torch.ones(1)})


def test_entroformer_finite_cdf_reserves_every_symbol():
    probabilities = torch.rand(4, 256)
    cdf = _finite_cdf_from_pmf(probabilities)

    assert cdf.dtype == torch.int32
    assert torch.equal(cdf[:, 0], torch.zeros(4, dtype=torch.int32))
    assert torch.equal(cdf[:, -1], torch.full((4,), 1 << 16, dtype=torch.int32))
    assert torch.all(torch.diff(cdf, dim=-1) >= 1)


def test_entroformer_causal_cache_matches_dense_decoder_prefixes():
    torch.manual_seed(1)
    decoder = _TransDecoder(
        4,
        0,
        dim=8,
        depth=2,
        heads=2,
        dim_head=4,
        mlp_ratio=2,
        dropout=0.0,
        position_num=5,
        attn_topk=3,
    ).eval()
    value = torch.randn(1, 4, 3, 4)

    with torch.no_grad():
        expected = decoder(value)
        cache = decoder.init_coding_cache(
            3, 4, batch=1, dtype=value.dtype, device=value.device
        )
        predictions = []
        for row in range(3):
            for column in range(4):
                predictions.append(decoder.coding_prediction(cache))
                decoder.append_coding_symbol(
                    cache, value[:, :, row : row + 1, column : column + 1]
                )
        actual = _from_tokens(torch.cat(predictions, dim=1), 3, 4)

    assert cache.position == 12
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


def test_entroformer_chunked_attention_matches_dense_context_and_hyper(monkeypatch):
    torch.manual_seed(2)
    context = _TransDecoder(
        4,
        0,
        dim=8,
        depth=2,
        heads=2,
        dim_head=4,
        mlp_ratio=2,
        dropout=0.0,
        position_num=5,
        attn_topk=3,
    ).eval()
    hyper = _TransHyperScale(
        4,
        2,
        scale=2,
        down=False,
        dim=8,
        depth=6,
        heads=2,
        dim_head=4,
        mlp_ratio=2,
        dropout=0.0,
        position_num=7,
        attn_topk=3,
    ).eval()
    context_value = torch.randn(1, 4, 3, 4)
    hyper_value = torch.randn(1, 4, 2, 2)

    with torch.no_grad():
        monkeypatch.setattr(entroformer_module, "_FULL_ATTENTION_TOKEN_LIMIT", 10_000)
        dense_context = context(context_value)
        dense_hyper = hyper(hyper_value)
        monkeypatch.setattr(entroformer_module, "_FULL_ATTENTION_TOKEN_LIMIT", 10)
        chunked_context = context(context_value)
        chunked_hyper = hyper(hyper_value)

    torch.testing.assert_close(chunked_context, dense_context, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(chunked_hyper, dense_hyper, atol=1e-5, rtol=1e-5)


def test_entroformer_standard_artifact_fresh_strict_loads_when_available():
    point = dict(expand_multi_run(load_config(PLAN)))["mse-l001"]
    artifact = PROJECT_ROOT / point["load"]["path"]
    if not artifact.is_file():
        pytest.skip("Entroformer standard artifact is unavailable")

    loaded = load_standard_model(point)

    assert isinstance(loaded, Entroformer)
    assert not loaded.training


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="Entroformer coding requires CUDA"
)
def test_entroformer_actual_rans_round_trip_when_explicitly_enabled():
    if os.environ.get("ENTROFORMER_INTEGRATION") != "1":
        pytest.skip("set ENTROFORMER_INTEGRATION=1 to run the CUDA coding probe")

    point = dict(expand_multi_run(load_config(PLAN)))["mse-l001"]
    artifact = PROJECT_ROOT / point["load"]["path"]
    if not artifact.is_file():
        pytest.skip("Entroformer standard artifact is unavailable")

    model = load_standard_model(point).cuda().eval()
    image = torch.rand(1, 3, 64, 64, device="cuda")
    with torch.inference_mode():
        encoded = model.compress(image)
        decoded = model.decompress(encoded["strings"], encoded["shape"])["x_hat"]
    torch.cuda.synchronize()

    assert decoded.shape == image.shape
    assert torch.isfinite(decoded).all()
    assert len(encoded["strings"]) == 1
    assert isinstance(encoded["strings"][0], bytes)


def test_entroformer_card_dispatches_every_label_to_actual_and_estimate(monkeypatch):
    config = load_config(PLAN)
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
    monkeypatch.setattr(eval_v3, "load_standard_model", lambda config: NoopModel())
    monkeypatch.setattr(eval_v3, "sha256_file", lambda path: "test-artifact")
    monkeypatch.setattr(eval_v3, "evaluate_dataset_mode", fake_evaluate_dataset_mode)
    args = SimpleNamespace(device="cuda", max_images=None, verbose=False)
    datasets = ["Kodak", "CLIC20-pro-val", "Tecnick"]

    for label, point in points:
        eval_v3.evaluate_point(label, point, datasets, ("actual", "estimate"), args)

    assert len(calls) == 9 * 3 * 2
    assert {mode for _, _, mode in calls} == {"actual", "estimate"}
    assert {run_id for run_id, _, _ in calls} == {
        "mse-l001",
        "mse-l002",
        "mse-l005",
        "mse-l01",
        "mse-l02",
        "mse-l05",
        "mse-l1",
        "mse-l2",
        "mse-l3",
    }
