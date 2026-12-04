import torch

from tools.reproduction.verify_model_zoo_source import (
    compare_state_dicts,
    load_raw_model,
    source_gate_passed,
    streams_equal,
    verify_reference_code_identity,
)


def test_source_gate_passes_exact_without_repeat_bound():
    assert source_gate_passed(
        state_exact=True,
        stream_mismatches=0,
        shape_mismatches=0,
        maxima={"forward": 0.0, "likelihood": 0.0, "actual": 0.0},
    ) == (True, "exact")


def test_source_gate_accepts_only_deltas_covered_by_repeat_bound():
    common = {
        "state_exact": True,
        "stream_mismatches": 0,
        "shape_mismatches": 0,
        "maxima": {"forward": 2e-7, "likelihood": 2e-4, "actual": 2e-7},
    }
    assert source_gate_passed(
        **common,
        repeat_maxima={"forward": 2e-7, "likelihood": 3e-4, "actual": 2e-7},
    ) == (True, "cuda-self-repeat-bound")
    assert source_gate_passed(
        **common,
        repeat_maxima={"forward": 2e-7, "likelihood": 1e-4, "actual": 2e-7},
    ) == (False, None)


def test_source_gate_repeat_bound_never_waives_stream_mismatch():
    assert source_gate_passed(
        state_exact=True,
        stream_mismatches=1,
        shape_mismatches=0,
        maxima={"forward": 1e-7},
        repeat_maxima={"forward": 1e-6},
    ) == (False, None)


def test_streams_equal_handles_nested_model_zoo_payloads():
    left = [[b"abc"], [b"def", b"ghi"]]
    assert streams_equal(left, left)
    assert not streams_equal(left, [[b"abc"], [b"def", b"changed"]])


def test_compare_state_dicts_reports_exact_and_mismatch():
    source = torch.nn.Linear(2, 2)
    standard = torch.nn.Linear(2, 2)
    standard.load_state_dict(source.state_dict())
    assert compare_state_dicts(source, standard)["exact"]

    with torch.no_grad():
        standard.weight.add_(1)
    result = compare_state_dicts(source, standard)
    assert not result["exact"]
    assert result["mismatch_keys"] == ["weight"]


def test_load_raw_model_reuses_state_without_converter(monkeypatch, tmp_path):
    class UpdateableLinear(torch.nn.Linear):
        def update(self, force=True):
            return bool(force)

    raw_path = tmp_path / "raw.pth"
    source_model = UpdateableLinear(2, 3)
    torch.save({"state_dict": source_model.state_dict()}, raw_path)
    monkeypatch.setattr(
        "tools.reproduction.verify_model_zoo_source.instantiate_model",
        lambda config: UpdateableLinear(2, 3),
    )

    loaded, provenance = load_raw_model(
        {
            "model": {"type": "test.UpdateableLinear"},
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
    )

    assert provenance["path"] == str(raw_path)
    assert all(
        torch.equal(loaded.state_dict()[key], value)
        for key, value in source_model.state_dict().items()
    )


def test_reference_code_identity_uses_locked_revision(monkeypatch):
    calls = []

    class Result:
        returncode = 0

    def fake_run(command, cwd, check):
        calls.append((command, cwd, check))
        return Result()

    monkeypatch.setattr(
        "tools.reproduction.verify_model_zoo_source.subprocess.run", fake_run
    )
    result = verify_reference_code_identity(
        {
            "card": {"implementation": {"revision": "abc123"}},
            "model": {"type": "compressai.models.waseda.Cheng2020Attention"},
        }
    )
    assert result["identical"] is True
    assert result["revision"] == "abc123"
    assert "compressai/models/google.py" in result["paths"]
    assert "compressai/models/waseda.py" in result["paths"]
    assert calls[0][0][:5] == ["git", "diff", "--quiet", "abc123", "--"]
