import os

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from PIL import Image

from compressai.ans import BufferedRansEncoder
from compressai.models.dpict import DPICT, _DPICTMain, _DPICTPost, _rans64_stream_bytes
from my import eval_v3
from my.dpict_checkpoint import combine_dpict_state_dicts
from my.model_zoo import (
    expand_multi_run,
    load_config,
    load_standard_model,
    resolve_project_path,
)
from my.prepare_checkpoint import load_raw_checkpoint

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PLAN = PROJECT_ROOT / "conf" / "plan" / "dpict-mse-progressive.yaml"


def test_dpict_card_is_one_complete_progressive_mse_curve():
    config = load_config(PLAN)
    points = dict(expand_multi_run(config))
    prefix_indexes = [
        point["point"]["runtime"]["prefix_index"] for point in points.values()
    ]

    assert config["id"] == "dpict-mse-progressive"
    assert config["card"]["objective"] == "mse"
    assert config["card"]["runtime"]["uv_group"] == "none"
    assert config["eval"]["required_device"] == "cuda"
    assert config["eval"]["progressive_batch"] == "dpict-tritplanes"
    assert config["eval"]["actual_coding_protocol"] == "standard"
    assert len(points) == 163
    assert list(points)[:2] == ["q00_048", "q00_047"]
    assert list(points)[-2:] == ["q05_002", "q05_001"]
    assert prefix_indexes == list(range(162, -1, -1))
    assert config["eval"]["progressive_common_prefix_count"] == 163
    assert config["eval"]["progressive_source_prefix_counts"] == [163, 164]
    assert (
        config["eval"]["estimated_rate_protocol"] == "coder-exact-rans-fragment-length"
    )
    assert all(
        point["load"]["path"] == "weights/dpict/dpict-mse-progressive.caext.pth"
        for point in points.values()
    )
    assert all(point["load"]["prepare_pretrained"] for point in points.values())
    converter = next(iter(points.values()))["prepare"]["converter"]
    assert converter["function"] == "combine_dpict_state_dicts"
    assert set(converter["additional_sources"]) == {"post2", "post3"}


def test_dpict_rans_length_estimator_matches_buffered_encoder():
    cdf = [0, 8192, 32768, 65535, 65536]
    symbols = [-1, 0, 1, -1, 1, 0, -1, 0, 1]
    cdfs = [cdf] * len(symbols)

    encoder = BufferedRansEncoder()
    encoder.encode_with_indexes(
        symbols,
        list(range(len(symbols))),
        cdfs,
        [len(cdf)] * len(symbols),
        [-1] * len(symbols),
    )

    assert _rans64_stream_bytes(cdfs, symbols) == len(encoder.flush())


def test_dpict_operational_estimate_keeps_ideal_likelihood_available():
    encoded = {
        "z_strings": [b"zans"],
        "y_rans_estimated_bytes": [8, 12],
        "z_estimated_bits": 24.0,
        "y_estimated_bits": [8.0, 16.0],
    }

    assert DPICT.progressive_estimated_bits(encoded, 1) == 8.0 * (8 + 4 + 8 + 12)
    assert DPICT.progressive_ideal_estimated_bits(encoded, 1) == 48.0


def test_dpict_raw_components_and_combined_converter_strict_load_when_available():
    config = load_config(PLAN)
    point = dict(expand_multi_run(config))["q00_048"]
    source = point["prepare"]["source"]
    path = resolve_project_path(source["path"])
    if not path.is_file():
        pytest.skip("DPICT raw checkpoints are unavailable")

    main_checkpoint = load_raw_checkpoint(path, source)
    additional = point["prepare"]["converter"]["additional_sources"]
    post_states = {}
    for name, source_cfg in additional.items():
        source_path = resolve_project_path(source_cfg["path"])
        if not source_path.is_file():
            pytest.skip(f"DPICT raw {name} checkpoint is unavailable")
        post_states[name] = load_raw_checkpoint(source_path, source_cfg)["state_dict"]

    assert (
        not _DPICTMain()
        .load_state_dict(main_checkpoint["state_dict"], strict=True)
        .missing_keys
    )
    assert (
        not _DPICTPost().load_state_dict(post_states["post2"], strict=True).missing_keys
    )
    assert (
        not _DPICTPost().load_state_dict(post_states["post3"], strict=True).missing_keys
    )

    combined = combine_dpict_state_dicts(main_checkpoint["state_dict"], post_states)
    result = DPICT().load_state_dict(combined, strict=True)
    assert not result.missing_keys
    assert not result.unexpected_keys
    assert all(key.startswith(("main.", "post2.", "post3.")) for key in combined)


def test_dpict_standard_artifact_fresh_strict_load_when_available():
    config = load_config(PLAN)
    points = dict(expand_multi_run(config))
    standard = resolve_project_path(points["q00_048"]["load"]["path"])
    if not standard.is_file():
        pytest.skip("DPICT standard artifact is unavailable")

    model = load_standard_model(points["q00_048"])
    assert isinstance(model, DPICT)
    assert model.N == 192
    assert model._runtime == {"prefix_index": 162, "postprocess": "main"}
    low_model = load_standard_model(points["q05_001"])
    assert low_model._runtime == {"prefix_index": 0, "postprocess": "post3"}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="DPICT coding requires CUDA")
def test_dpict_actual_progressive_round_trip_when_explicitly_enabled():
    if os.environ.get("DPICT_INTEGRATION") != "1":
        pytest.skip("set DPICT_INTEGRATION=1 to run the CUDA coding probe")

    config = load_config(PLAN)
    model = load_standard_model(config).cuda().eval()
    image = torch.rand(1, 3, 64, 64, device="cuda")
    with torch.inference_mode():
        encoded = model.encode_progressive(image)
        prefixes = list(model.decode_progressive(encoded))
        packed = model.compress(image)
        decoded = model.decompress(packed["strings"], packed["shape"])["x_hat"]
    torch.cuda.synchronize()

    assert prefixes
    assert len(prefixes) == model.progressive_prefix_count(encoded)
    assert decoded.shape == image.shape
    assert torch.isfinite(decoded).all()
    assert model.progressive_payload_bytes(encoded, 0) > 8
    assert model.progressive_estimated_bits(
        encoded, 0
    ) == 8.0 * model.progressive_payload_bytes(encoded, 0)
    assert model.progressive_ideal_estimated_bits(encoded, 0) > 0


def test_dpict_batch_evaluator_aligns_variable_source_prefixes_to_common_curve(
    monkeypatch, tmp_path
):
    image_path = tmp_path / "sample.png"
    Image.new("RGB", (192, 192)).save(image_path)

    class FakeProgressive(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encodes = 0
            self.decodes = 0
            self.image = None

        def encode_progressive(self, image):
            self.encodes += 1
            self.image = image
            return {"image": image}

        def decode_progressive(self, encoded):
            self.decodes += 1
            yield torch.zeros_like(encoded["image"])
            yield torch.zeros_like(encoded["image"])
            yield torch.zeros_like(encoded["image"])

        @staticmethod
        def progressive_prefix_count(encoded):
            return 3

        @staticmethod
        def progressive_payload_bytes(encoded, index):
            return 12 + index

        @staticmethod
        def progressive_estimated_bits(encoded, index):
            return float((12 + index) * 8)

        @staticmethod
        def reconstruct_progressive(y_hat, postprocess):
            return y_hat

    model = FakeProgressive()
    eval_cfg = {
        "required_device": "cuda",
        "progressive_batch": "dpict-tritplanes",
        "progressive_common_prefix_count": 2,
        "progressive_source_prefix_counts": [2, 3],
        "input_multiple": 1,
        "padding": "trailing",
        "padding_mode": "constant",
        "metric_round_to_8bit": False,
        "estimated_actual_rate_gap_tolerance_percent": 3.0,
    }
    points = [
        (
            "high",
            {
                "run_id": "fake",
                "model": {"type": "fake"},
                "load": {"path": "weights/fake.pth"},
                "eval": eval_cfg,
                "point": {"runtime": {"prefix_index": 1, "postprocess": "main"}},
            },
        ),
        (
            "low",
            {
                "run_id": "fake",
                "model": {"type": "fake"},
                "load": {"path": "weights/fake.pth"},
                "eval": eval_cfg,
                "point": {"runtime": {"prefix_index": 0, "postprocess": "main"}},
            },
        ),
    ]
    monkeypatch.setattr(
        eval_v3, "resolve_eval_device", lambda requested, config: torch.device("cpu")
    )
    monkeypatch.setattr(eval_v3, "load_standard_model", lambda config: model)
    monkeypatch.setattr(eval_v3, "sha256_file", lambda path: "test-artifact")
    monkeypatch.setattr(
        eval_v3, "resolve_dataset", lambda config, value: (value, tmp_path)
    )
    monkeypatch.setattr(eval_v3, "list_images", lambda root: [image_path])
    monkeypatch.setattr(eval_v3, "synchronize", lambda device: None)
    monkeypatch.setattr(
        eval_v3.torch.cuda, "reset_peak_memory_stats", lambda device: None
    )
    monkeypatch.setattr(eval_v3.torch.cuda, "max_memory_allocated", lambda device: 0)
    monkeypatch.setattr(eval_v3.torch.cuda, "empty_cache", lambda: None)

    results = eval_v3.evaluate_progressive_card(
        points,
        ["Kodak"],
        ("actual", "estimate"),
        SimpleNamespace(device="cuda", max_images=None, verbose=False),
    )

    assert model.encodes == 1
    assert model.decodes == 1
    for label in ("high", "low"):
        modes = results[label]["datasets"]["Kodak"]
        assert len(modes["actual"]["records"]) == 1
        assert len(modes["estimate"]["records"]) == 1

    high_record = results["high"]["datasets"]["Kodak"]["actual"]["records"][0]
    low_record = results["low"]["datasets"]["Kodak"]["actual"]["records"][0]
    assert high_record["source_prefix_index"] == 2
    assert high_record["common_prefix_index"] == 1
    assert low_record["source_prefix_index"] == 1
    assert low_record["common_prefix_index"] == 0
