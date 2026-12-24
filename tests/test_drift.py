from __future__ import annotations

import pytest

from model_drift_watch.drift import (
    ks_statistic,
    numeric_psi,
    categorical_psi,
    infer_kind,
    load_spec,
    load_table,
)


def test_numeric_psi_is_zero_for_identical_distribution() -> None:
    values = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
    assert numeric_psi(values, values, bins=5) == pytest.approx(0.0, abs=1e-12)


def test_numeric_psi_and_ks_detect_shift() -> None:
    reference = [float(i) for i in range(1, 21)]
    shifted = [float(i + 15) for i in range(1, 21)]
    assert numeric_psi(reference, shifted, bins=5) > 0.2
    assert ks_statistic(reference, shifted) == pytest.approx(0.75)


def test_ks_identical_is_zero() -> None:
    values = [3.0, 1.0, 2.0, 3.0]
    assert ks_statistic(values, values) == 0.0


def test_categorical_psi_reports_unseen_category() -> None:
    reference = ["basic", "pro", "basic", "pro"]
    current = ["enterprise", "enterprise", "unlimited", "unlimited"]
    psi, unseen = categorical_psi(reference, current)
    assert psi > 0.2
    assert unseen == ["enterprise", "unlimited"]


def test_parse_and_infer_types() -> None:
    rows = [
        {"age": "25", "city": "IN"},
        {"age": "31", "city": "US"},
    ]
    assert infer_kind(rows, "age") == "numeric"
    assert infer_kind(rows, "city") == "categorical"


def test_load_table_rejects_empty_csv(tmp_path) -> None:
    path = tmp_path / "empty.csv"
    path.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="header"):
        load_table(path)


def test_load_spec_rejects_unknown_feature(tmp_path) -> None:
    rows = [{"age": "25", "plan": "basic"}]
    spec_path = tmp_path / "spec.json"
    spec_path.write_text('{"features":{"missing":"numeric"}}', encoding="utf-8")
    with pytest.raises(ValueError, match="not found"):
        load_spec(spec_path, rows)


def test_load_spec_infers_and_ignores(tmp_path) -> None:
    rows = [{"id": "1", "age": "25", "plan": "basic"}]
    spec_path = tmp_path / "spec.json"
    spec_path.write_text('{"ignore":["id"],"thresholds":{"psi":0.3}}', encoding="utf-8")
    spec = load_spec(spec_path, rows)
    assert "id" not in spec.features
    assert spec.features["age"].kind == "numeric"
    assert spec.features["plan"].kind == "categorical"
    assert spec.features["age"].thresholds.psi == 0.3
