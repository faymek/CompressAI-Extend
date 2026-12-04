"""Published weights must work in the normal evaluator without raw artifacts."""

import json

from argparse import Namespace
from pathlib import Path

import pytest

from compressai.checkpoints import load_evaluation_model
from compressai.evaluation import batch
from compressai.evaluation.image import evaluate_config
from compressai.model_config import select_multi_run


def test_public_evaluation_codes_pure_state_dict_without_raw_files(published_card):
    config, _, _, _, calls, _ = published_card
    args = Namespace(
        dataset="example",
        device="cpu",
        max_images=None,
        revision="frozen-weights",
        cache_dir=None,
        local_files_only=False,
        weights=None,
    )
    for mode in ("actual", "estimate"):
        args.mode = mode
        result = evaluate_config(config, args)
        assert result["metrics"]["payload_bpp"] > 0
        assert result["records"][0]["original_size"] == [161, 163]
        assert result["records"][0]["padded_size"] == [192, 192]
        assert result["artifact"]["source"] == "hub"
        assert result["artifact"]["operating_point"] == "q1"
    assert all(c["revision"] == "frozen-weights" for c in calls)
    assert all(
        c["allow_patterns"] == ["manifest.json", "Test/model.caext.pth"] for c in calls
    )


def test_shared_public_weight_selects_card_runtime_and_supports_local_snapshot(
    published_card,
):
    config, snapshot, _, _, calls, _ = published_card
    point = select_multi_run(config, "q2")
    model, artifact = load_evaluation_model(point, source=str(snapshot))
    assert model.selected_quality == 2
    assert artifact["operating_point"] == "q2"
    assert artifact["source"] == "snapshot"
    assert calls == []


def test_public_evaluation_rejects_manifest_card_mismatch(published_card):
    config, snapshot, manifest, entry, _, _ = published_card
    entry["loading"][0]["runtime"] = {"quality": 99}
    manifest.write_text(json.dumps({"checkpoints": [entry]}))
    with pytest.raises(ValueError, match="runtime.*does not match"):
        load_evaluation_model(config, source=str(snapshot))


@pytest.mark.parametrize("failure", ["point", "mode"])
def test_batch_reports_all_points_then_exits_nonzero(
    published_card, monkeypatch, tmp_path, failure
):
    _, _, _, _, _, card = published_card
    result_path = tmp_path / "result.json"
    calls = []
    monkeypatch.setattr(batch.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(batch.torch.cuda, "empty_cache", lambda: None)

    def evaluate(label, *args, **kwargs):
        calls.append(label)
        if label == "q1" and failure == "point":
            raise RuntimeError("deliberate point failure")
        modes = {
            mode: {"metrics": {"payload_bpp": 1.0}} for mode in ("actual", "estimate")
        }
        if label == "q1":
            modes["actual"] = {
                "status": "failed",
                "error_type": "RuntimeError",
                "error": "deliberate coding failure",
            }
        return {"device": "cuda", "datasets": {"example": modes}}

    monkeypatch.setattr(batch, "evaluate_point", evaluate)
    with pytest.raises(SystemExit, match="Evaluation failed"):
        batch.main([str(card), "--result", str(result_path)])
    assert calls == ["q1", "q2"]
    result = json.loads(result_path.read_text())
    assert list(result["points"]) == ["q1", "q2"]
    assert (
        result["points"]["q2"]["datasets"]["example"]["actual"]["metrics"][
            "payload_bpp"
        ]
        == 1.0
    )


@pytest.mark.parametrize("max_images", [0, -1])
def test_image_evaluation_rejects_empty_requested_subsets(published_card, max_images):
    config, *_ = published_card
    args = Namespace(dataset="example", max_images=max_images)
    with pytest.raises(ValueError, match="max-images must be positive"):
        evaluate_config(config, args)


def test_image_evaluation_rejects_nonfinite_reported_quality(
    published_card, monkeypatch
):
    from compressai.evaluation import image

    config, *_ = published_card
    monkeypatch.setattr(
        image, "measure_quality", lambda *a, **k: {"psnr": float("nan"), "ms_ssim": 0.9}
    )
    args = Namespace(dataset="example", device="cpu", mode="estimate", max_images=1)
    with pytest.raises(RuntimeError, match="non-finite metrics"):
        evaluate_config(config, args)


def test_local_evaluation_does_not_hash_weights(published_card, monkeypatch):
    import torch

    import compressai.checkpoints as checkpoints

    config, snapshot, _, entry, _, _ = published_card
    point = select_multi_run(config, "q1")
    path = Path(point["load"]["path"])
    path.parent.mkdir(parents=True)
    torch.save(
        {
            "format": "compressai-extend/v1",
            "meta": {
                "model_id": point["id"],
                "run_id": point["run_id"],
                "model": point["model"],
            },
            "state_dict": torch.load(snapshot / entry["file"], weights_only=True),
        },
        path,
    )

    def forbidden(*args, **kwargs):
        raise AssertionError("Local evaluation must not hash the checkpoint")

    monkeypatch.setattr(checkpoints, "sha256_file", forbidden)
    model, artifact = load_evaluation_model(point, source="local")
    assert not model.training
    assert artifact == {"source": "local", "path": str(path.resolve())}
