from argparse import Namespace
from pathlib import Path

import pytest
import torch
import yaml

from compressai.checkpoints import STANDARD_CHECKPOINT_FORMAT, load_standard_model
from compressai.model_config import (
    NON_EXECUTABLE_PLAN_STATUSES,
    expand_multi_run,
    load_config,
    model_definition,
    select_multi_run,
)
from tools.checkpoints.prepare import prepare_config

NATIVE_PLAN_NAMES = (
    "bmshj2018-hyperprior.yaml",
    "bmshj2018-hyperprior-msssim.yaml",
    "mbt2018.yaml",
    "mbt2018-msssim.yaml",
    "cheng2020-attn.yaml",
    "cheng2020-attn-msssim.yaml",
    "cheng2020-anchor-checkerboard.yaml",
    "cheng2020-anchor-checkerboard-msssim.yaml",
    "cca-mse.yaml",
    "dcae-mse.yaml",
    "dcae-msssim.yaml",
    "elic-official.yaml",
    "elic-official-msssim.yaml",
    "elic-chandelier.yaml",
    "stf-mse.yaml",
    "tcm-small.yaml",
    "tcm-large-mse-l05.yaml",
    "tcm-base.yaml",
    "mlicpp-mse-l025.yaml",
    "mlicpp-2023-old.yaml",
    "mlicpp-2023-old-msssim.yaml",
    "mlic.yaml",
    "mlic-msssim.yaml",
    "mlicplus.yaml",
    "mlicplus-msssim.yaml",
)

NON_EXECUTABLE_NATIVE_PLAN_NAMES = (
    "cheng2020-anchor-checkerboard.yaml",
    "cheng2020-anchor-checkerboard-msssim.yaml",
    "elic-official.yaml",
    "elic-official-msssim.yaml",
    "mlic.yaml",
    "mlic-msssim.yaml",
    "mlicplus.yaml",
    "mlicplus-msssim.yaml",
    "tcm-base.yaml",
)


def test_native_cards_do_not_use_thin_model_group_configs():
    project_root = Path(__file__).resolve().parents[1]
    model_group = project_root / "conf" / "model"

    assert not list(model_group.glob("*.yaml"))


def test_native_plan_ids_are_unique():
    project_root = Path(__file__).resolve().parents[1]
    ids = []

    for plan_name in NATIVE_PLAN_NAMES:
        plan_path = project_root / "conf" / "plan" / plan_name
        config = load_config(plan_path)
        ids.append(config["id"])

    assert len(ids) == len(set(ids))


def test_waiting_card_is_rejected_before_checkpoint_loading():
    project_root = Path(__file__).resolve().parents[1]
    config = load_config(
        project_root / "conf" / "plan" / "cheng2020-anchor-checkerboard.yaml"
    )

    with pytest.raises(RuntimeError, match="status='waiting-weight'"):
        load_standard_model(config)


@pytest.mark.parametrize("plan_name", NON_EXECUTABLE_NATIVE_PLAN_NAMES)
def test_non_executable_native_card_has_inventory_metadata(plan_name):
    project_root = Path(__file__).resolve().parents[1]
    raw = yaml.safe_load(
        (project_root / "conf" / "plan" / plan_name).read_text(encoding="utf-8")
    )
    card = raw["card"]

    assert raw["status"] in NON_EXECUTABLE_PLAN_STATUSES
    assert not {"load", "multi_run", "prepare"} & set(raw)
    assert card["checkpoint"]["status"] == "unavailable"

    reproduction = card["reproduction"]
    assert reproduction["status"] == raw["status"]
    assert reproduction["reference_type"] == "unavailable"
    assert reproduction["source_equivalence"] == "not-run-no-checkpoint"
    assert reproduction["actual_coding"] == "not-run-no-checkpoint"
    assert reproduction["validated_points"] == []
    assert reproduction["integrated_points"] == []
    assert reproduction["remaining_points"] == []
    assert reproduction["next_required_evidence"]


@pytest.mark.parametrize("plan_name", NATIVE_PLAN_NAMES)
def test_native_plan_declares_complete_cuda_rate_protocol(plan_name):
    project_root = Path(__file__).resolve().parents[1]
    plan_path = project_root / "conf" / "plan" / plan_name
    raw = yaml.safe_load(plan_path.read_text(encoding="utf-8"))
    config = load_config(plan_path)

    assert "defaults" not in raw
    assert config["model"]["type"]
    if config.get("status") not in NON_EXECUTABLE_PLAN_STATUSES:
        assert config["load"]["prepare_pretrained"] is True
    assert config["eval"]["required_device"] == "cuda"
    assert config["eval"]["padding"] in {"symmetric", "trailing"}
    assert config["eval"]["aggregation"] == "per-image-macro-average"
    assert config["eval"]["payload_denominator"] == "original-pixels"
    assert config["eval"]["estimated_actual_rate_gap_tolerance_percent"] == 3.0
    assert set(config["eval"]["datasets"]) == {
        "Kodak",
        "CLIC20-pro-val",
        "Tecnick",
    }
    if config.get("status") in NON_EXECUTABLE_PLAN_STATUSES:
        assert not {"load", "multi_run", "prepare"} & set(raw)
        if "reported_curve" in config["card"]:
            assert config["card"]["reported_curve"]["executable"] is False
        return

    multi_run = raw.get("multi_run")
    if multi_run is None:
        assert raw["load"]["path"].startswith("weights/")
        assert raw["prepare"]["source"]["path"].startswith("weights/raw/")
        assert raw["prepare"]["converter"]["file"]
        return

    prepare = raw["prepare"]
    for label, point in multi_run.items():
        assert point["standard"].startswith("weights/")
        assert not {"raw", "source", "converter", "prepare"} & set(point)
        assert prepare[label]["source"]["path"].startswith("weights/raw/")


def test_expand_multi_run_deep_merges_patches_and_removes_control_key():
    config = {
        "id": "demo",
        "run_id": "base",
        "load": {"path": "base.pth", "strict": True},
        "multi_run": {
            "base": None,
            "high": {
                "run_id": "high",
                "load": {"path": "high.pth"},
            },
        },
    }

    expanded = expand_multi_run(config)

    assert [label for label, _ in expanded] == ["base", "high"]
    assert expanded[0][1]["run_id"] == "base"
    assert expanded[1][1]["run_id"] == "high"
    assert expanded[1][1]["load"] == {"path": "high.pth", "strict": True}
    assert all("multi_run" not in point for _, point in expanded)


def test_expand_multi_run_absent_means_single_run():
    assert expand_multi_run({"id": "demo"}) == []


def test_select_multi_run_returns_one_materialized_point():
    config = {
        "id": "demo",
        "run_id": "base",
        "model": {"type": "torch.nn.Identity", "width": 128},
        "multi_run": {
            "low": {"run_id": "low"},
            "high": {"run_id": "high", "model": {"width": 192}},
        },
    }

    selected = select_multi_run(config, "high")

    assert selected["run_id"] == "high"
    assert selected["model"]["width"] == 192
    assert "multi_run" not in selected


def test_select_multi_run_rejects_unknown_label():
    config = {"multi_run": {"q1": {"run_id": "q1"}}}

    with pytest.raises(KeyError, match="available labels: q1"):
        select_multi_run(config, "q2")


def test_pretrained_plan_materializes_default_and_all_points(tmp_path):
    plan = tmp_path / "pretrained.yaml"
    plan.write_text(
        """
id: demo
card:
  objective: mse
model:
  type: torch.nn.Identity
  width: 192
load:
  prepare_pretrained: true
  default: low
multi_run:
  low: {lambda: 0.01, standard: standard-low.pth}
  high:
    lambda: 0.02
    standard: standard-high.pth
    model: {width: 320}
prepare:
  _defaults:
    converter: {file: converter.py, function: convert}
    load:
      allowed_missing_suffixes: [relative_position_index]
  low:
    source: {path: raw-low.pth, url: low, sha256: aaa}
  high:
    source: {path: raw-high.pth, url: high, sha256: bbb}
eval:
  input_multiple: 128
  min_input_size: 256
""",
        encoding="utf-8",
    )

    config = load_config(plan)
    assert config["run_id"] == "low"
    assert config["point"] == {"label": "low", "lambda": 0.01}
    assert config["load"]["path"] == "standard-low.pth"
    assert config["prepare"]["smoke"]["size"] == 256

    expanded = expand_multi_run(config)
    assert [label for label, _ in expanded] == ["low", "high"]
    assert expanded[1][1]["run_id"] == "high"
    assert expanded[0][1]["model"]["width"] == 192
    assert expanded[1][1]["model"]["width"] == 320
    assert "model" not in expanded[1][1]["point"]
    assert expanded[1][1]["prepare"]["source"]["path"] == "raw-high.pth"
    assert "multi_run" not in expanded[1][1]
    assert "_prepare_catalog" not in expanded[1][1]


def test_load_standard_model_prepares_missing_artifact(monkeypatch, tmp_path):
    standard_path = tmp_path / "prepared.pth"
    config = {
        "id": "demo",
        "run_id": "low",
        "model": {"type": "torch.nn.Identity"},
        "load": {
            "path": str(standard_path),
            "prepare_pretrained": True,
            "state_dict_key": "state_dict",
            "weights_only": True,
            "strict": True,
        },
        "prepare": {"source": {"path": "unused"}},
    }
    calls = []

    def fake_prepare_config(received, args):
        calls.append((received, args))
        torch.save(
            {
                "format": STANDARD_CHECKPOINT_FORMAT,
                "state_dict": {},
                "meta": {
                    "model_id": "demo",
                    "run_id": "low",
                    "model": model_definition(config),
                },
            },
            standard_path,
        )

    monkeypatch.setattr("tools.checkpoints.prepare.prepare_config", fake_prepare_config)

    model = load_standard_model(config)

    assert isinstance(model, torch.nn.Identity)
    assert len(calls) == 1
    assert standard_path.is_file()


def test_prepare_config_reuses_raw_state_without_converter(monkeypatch, tmp_path):
    raw_path = tmp_path / "raw.pth"
    standard_path = tmp_path / "prepared.pth"
    source_model = torch.nn.Linear(2, 3)
    torch.save({"state_dict": source_model.state_dict()}, raw_path)

    monkeypatch.setattr(
        torch.nn.Linear,
        "update",
        lambda self, force=True: bool(force),
        raising=False,
    )
    config = {
        "id": "direct-raw",
        "run_id": "low",
        "model": {
            "type": "torch.nn.Linear",
            "in_features": 2,
            "out_features": 3,
        },
        "load": {
            "path": str(standard_path),
            "prepare_pretrained": True,
            "state_dict_key": "state_dict",
            "weights_only": True,
            "strict": True,
        },
        "prepare": {
            "source": {
                "path": str(raw_path),
                "state_dict_key": "state_dict",
                "weights_only": True,
            },
            "load": {"strict": True},
            "update": {"force": True},
        },
    }

    result = prepare_config(
        config,
        Namespace(
            device="cuda",
            skip_smoke=True,
            force=False,
            multi_run=False,
            run_label=None,
        ),
    )

    checkpoint = torch.load(standard_path, map_location="cpu", weights_only=True)
    assert result["model_type"] == "Linear"
    assert checkpoint["meta"]["converter"] == {"kind": "none"}
    loaded = load_standard_model(config)
    assert all(
        torch.equal(loaded.state_dict()[key], value)
        for key, value in source_model.state_dict().items()
    )


def test_load_standard_model_uses_existing_artifact_without_prepare(
    monkeypatch,
    tmp_path,
):
    standard_path = tmp_path / "existing.pth"
    config = {
        "id": "demo",
        "run_id": "existing",
        "model": {
            "type": "torch.nn.Linear",
            "in_features": 2,
            "out_features": 3,
        },
        "load": {
            "path": str(standard_path),
            "prepare_pretrained": True,
            "state_dict_key": "state_dict",
            "weights_only": True,
            "strict": True,
        },
        "prepare": {"source": {"path": "must-not-be-read"}},
    }
    source_model = torch.nn.Linear(2, 3)
    torch.save(
        {
            "format": STANDARD_CHECKPOINT_FORMAT,
            "state_dict": source_model.state_dict(),
            "meta": {
                "model_id": "demo",
                "run_id": "existing",
                "model": model_definition(config),
            },
        },
        standard_path,
    )

    def forbidden_prepare(*args, **kwargs):
        raise AssertionError("prepare must not run for an existing standard artifact")

    monkeypatch.setattr("tools.checkpoints.prepare.prepare_config", forbidden_prepare)

    model = load_standard_model(config)

    assert isinstance(model, torch.nn.Linear)
    assert all(
        torch.equal(model.state_dict()[key], value)
        for key, value in source_model.state_dict().items()
    )


def test_existing_standard_still_enforces_strict_state_load(monkeypatch, tmp_path):
    standard_path = tmp_path / "incompatible.pth"
    config = {
        "id": "demo",
        "run_id": "incompatible",
        "model": {
            "type": "torch.nn.Linear",
            "in_features": 2,
            "out_features": 3,
        },
        "load": {
            "path": str(standard_path),
            "prepare_pretrained": True,
            "state_dict_key": "state_dict",
            "weights_only": True,
            "strict": True,
        },
        "prepare": {"source": {"path": "must-not-be-read"}},
    }
    state_dict = torch.nn.Linear(2, 3).state_dict()
    state_dict["unexpected"] = torch.zeros(1)
    torch.save(
        {
            "format": STANDARD_CHECKPOINT_FORMAT,
            "state_dict": state_dict,
            "meta": {
                "model_id": "demo",
                "run_id": "incompatible",
                "model": model_definition(config),
            },
        },
        standard_path,
    )

    def forbidden_prepare(*args, **kwargs):
        raise AssertionError("prepare must not run for an existing standard artifact")

    monkeypatch.setattr("tools.checkpoints.prepare.prepare_config", forbidden_prepare)

    with pytest.raises(RuntimeError, match=r"unexpected=\['unexpected'\]"):
        load_standard_model(config)


def test_published_card_points_all_have_materialized_hub_filenames():
    root = Path(__file__).resolve().parents[1]
    count = 0
    for path in (root / "conf/plan").glob("*.yaml"):
        config = load_config(path)
        if not config.get("load", {}).get("hub"):
            continue
        for label, point in (
            expand_multi_run(config)
            if config.get("multi_run")
            else [(config.get("run_id", "default"), config)]
        ):
            hub = point["load"]["hub"]
            assert hub["filename"].endswith(".caext.pth"), (path.name, label)
            assert hub.get("operating_point", label) == label
            assert not point.get("prepare", {}).get("hub"), (path.name, label)
            count += 1
    assert count >= 441
