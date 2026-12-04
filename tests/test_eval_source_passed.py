import json
import subprocess
import sys

import pytest

from tools.reproduction.eval_source_passed import main, source_passed_labels


def test_source_passed_labels_preserves_declared_curve_order():
    source = {
        "labels": ["q2", "q1", "q3"],
        "points": {
            "q1": {"passed": False},
            "q2": {"passed": True},
            "q3": {"passed": True},
        },
    }
    assert source_passed_labels(source) == ["q2", "q3"]


def test_main_delegates_passed_labels_to_eval_v3(tmp_path, monkeypatch):
    source_path = tmp_path / "source.json"
    source_path.write_text(
        json.dumps(
            {
                "reference_type": "official-model-zoo",
                "labels": ["q1", "q2", "q3"],
                "points": {
                    "q1": {"passed": True},
                    "q2": {"passed": False},
                    "q3": {"passed": True},
                },
            }
        ),
        encoding="utf-8",
    )
    calls = []

    def fake_run(command, check):
        calls.append((command, check))

    monkeypatch.setattr(subprocess, "run", fake_run)
    result_path = tmp_path / "result.json"
    main(
        [
            str(source_path),
            "conf/plan/example.yaml",
            "--result",
            str(result_path),
            "--require-reference-type",
            "official-model-zoo",
        ]
    )

    assert calls == [
        (
            [
                sys.executable,
                "-m",
                "compressai.evaluation.batch",
                "conf/plan/example.yaml",
                "--labels",
                "q1",
                "q3",
                "--datasets",
                "Kodak",
                "CLIC20-pro-val",
                "Tecnick",
                "--mode",
                "both",
                "--result",
                str(result_path),
            ],
            True,
        )
    ]


def test_main_skips_when_no_source_point_passed(tmp_path, monkeypatch, capsys):
    source_path = tmp_path / "source.json"
    source_path.write_text(
        json.dumps(
            {
                "reference_type": "author-source-rerun",
                "points": {"q1": {"passed": False}},
            }
        ),
        encoding="utf-8",
    )

    def unexpected_run(*args, **kwargs):
        raise AssertionError("eval_v3 must not run without a source-passed label")

    monkeypatch.setattr(subprocess, "run", unexpected_run)
    main(
        [
            str(source_path),
            "conf/plan/example.yaml",
            "--result",
            str(tmp_path / "result.json"),
            "--require-reference-type",
            "author-source-rerun",
        ]
    )
    assert "No source-passed labels" in capsys.readouterr().out


def test_main_rejects_wrong_reference_type(tmp_path, monkeypatch):
    source_path = tmp_path / "source.json"
    source_path.write_text(
        json.dumps(
            {
                "reference_type": "official-model-zoo",
                "points": {"q1": {"passed": True}},
            }
        ),
        encoding="utf-8",
    )

    def unexpected_run(*args, **kwargs):
        raise AssertionError("eval_v3 must not run for a mismatched reference")

    monkeypatch.setattr(subprocess, "run", unexpected_run)
    with pytest.raises(ValueError, match="reference type mismatch"):
        main(
            [
                str(source_path),
                "conf/plan/example.yaml",
                "--result",
                str(tmp_path / "result.json"),
                "--require-reference-type",
                "author-source-rerun",
            ]
        )
