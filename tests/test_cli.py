from __future__ import annotations

import json
from pathlib import Path

from model_drift_watch.cli import main

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = str(ROOT / "examples" / "reference.csv")
CURRENT_OK = str(ROOT / "examples" / "current_ok.csv")
CURRENT_DRIFTED = str(ROOT / "examples" / "current_drifted.csv")
SPEC = str(ROOT / "examples" / "spec.json")


def test_cli_no_drift_ok(tmp_path: Path, capsys) -> None:
    out = tmp_path / "drift.json"
    md = tmp_path / "drift.md"
    code = main(
        [
            "--reference", REFERENCE,
            "--current", CURRENT_OK,
            "--spec", SPEC,
            "--out", str(out),
            "--markdown", str(md),
        ]
    )
    assert code == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["drift_detected"] is False
    assert "NO DRIFT" in md.read_text(encoding="utf-8")
    assert "OK:" in capsys.readouterr().out


def test_cli_detects_drift_and_returns_one(tmp_path: Path) -> None:
    out = tmp_path / "drift.json"
    code = main(
        [
            "--reference", REFERENCE,
            "--current", CURRENT_DRIFTED,
            "--spec", SPEC,
            "--out", str(out),
        ]
    )
    assert code == 1
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["drift_detected"] is True
    assert "age" in report["drifted_features"]


def test_cli_no_fail_reports_drift_but_returns_zero() -> None:
    code = main(
        [
            "--reference", REFERENCE,
            "--current", CURRENT_DRIFTED,
            "--spec", SPEC,
            "--no-fail",
        ]
    )
    assert code == 0


def test_cli_usage_error_returns_two(tmp_path: Path) -> None:
    ref = tmp_path / "small.csv"
    ref.write_text("age,plan\n25,basic\n", encoding="utf-8")
    code = main(["--reference", str(ref), "--current", str(ref)])
    assert code == 2
