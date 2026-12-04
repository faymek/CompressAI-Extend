import os

from pathlib import Path

import numpy as np
import pytest
import torch

from compressai.ans import BufferedRansEncoder
from compressai.checkpoints import load_standard_model
from compressai.evaluation.image import count_payload_bytes
from compressai.model_config import expand_multi_run, load_config, resolve_project_path
from compressai.models.dpict import DPICT, _DPICTMain, _DPICTPost, _rans64_stream_bytes
from tools.checkpoints.converters.dpict import combine_dpict_state_dicts
from tools.checkpoints.prepare import load_raw_checkpoint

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
    assert config["eval"]["actual_coding_protocol"] == "standard"
    assert len(points) == 163
    assert list(points)[:2] == ["q00_048", "q00_047"]
    assert list(points)[-2:] == ["q05_002", "q05_001"]
    assert prefix_indexes == list(range(162, -1, -1))
    assert "progressive_batch" not in config["eval"]
    assert "progressive_common_prefix_count" not in config["eval"]
    assert "progressive_source_prefix_counts" not in config["eval"]
    assert (
        config["eval"]["estimated_rate_protocol"]
        == "author-continuous-pmf-likelihood-standard-forward-rate"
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


def test_dpict_rans_length_estimator_matches_bypass_encoder():
    cdf = [0, 8192, 32768, 65535, 65536]
    symbols = [-2, -1, 0, 1, 2, 9]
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


def test_dpict_standard_payload_is_the_normal_strings_tree():
    encoded = {
        "strings": [[b"one", b"two"], [b"zans"]],
        "z_shape": (17, 19),
        "prefix_label": "q00_048",
    }

    assert count_payload_bytes(encoded["strings"]) == 10


def test_dpict_runtime_maps_the_source_only_q06_prefix_before_common_points():
    model = DPICT()

    model.configure_runtime({"prefix_index": 0, "postprocess": "post3"})
    assert model._selected_source_prefix_index(163) == 0
    assert model._selected_source_prefix_index(164) == 1

    model.configure_runtime({"prefix_index": 162, "postprocess": "main"})
    assert model._selected_source_prefix_index(163) == 162
    assert model._selected_source_prefix_index(164) == 163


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
def test_dpict_standard_round_trip_when_explicitly_enabled():
    if os.environ.get("DPICT_INTEGRATION") != "1":
        pytest.skip("set DPICT_INTEGRATION=1 to run the CUDA coding probe")

    points = dict(expand_multi_run(load_config(PLAN)))
    model = load_standard_model(points["q00_048"]).cuda().eval()
    image = torch.rand(1, 3, 64, 64, device="cuda")
    with torch.inference_mode():
        packed = model.compress(image)
        decoded = model.decompress(packed["strings"], packed["shape"])["x_hat"]
        estimate = model(image)
        diagnostic = model._encode_selected_prefix(image)
    torch.cuda.synchronize()

    assert isinstance(packed["strings"], list)
    assert len(packed["strings"]) == 2
    assert all(isinstance(stream, bytes) for stream in packed["strings"][0])
    assert all(isinstance(stream, bytes) for stream in packed["strings"][1])
    assert decoded.shape == image.shape
    assert torch.isfinite(decoded).all()
    assert count_payload_bytes(packed["strings"]) > 0
    assert diagnostic["coder_exact_bits"] == 8.0 * count_payload_bytes(
        packed["strings"]
    )
    assert estimate["estimated_bits"] > 0
    assert torch.allclose(estimate["x_hat"], decoded)
