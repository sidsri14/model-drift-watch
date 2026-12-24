from __future__ import annotations

from model_drift_watch.drift import DriftSpec, FeatureSpec, Thresholds, analyze_drift


def _rows(n: int = 12):
    plans = ["basic", "pro"] * (n // 2)
    rows = []
    for i in range(n):
        rows.append(
            {
                "age": str(20 + i),
                "plan": plans[i % len(plans)],
                "spend": str(10.0 + i * 5),
            }
        )
    return rows


def test_no_drift_on_similar_data() -> None:
    rows = _rows()
    spec = DriftSpec(
        features={
            "age": FeatureSpec("age", "numeric"),
            "plan": FeatureSpec("plan", "categorical"),
            "spend": FeatureSpec("spend", "numeric"),
        },
        min_sample=10,
    )
    report = analyze_drift(rows, rows, spec)
    assert report["drift_detected"] is False
    assert report["drifted_features"] == []
    assert all(row["drifted"] is False for row in report["features"])


def test_detects_numeric_shift_and_missing_delta() -> None:
    ref = _rows()
    cur = [dict(row) for row in ref]
    for row in cur:
        row["age"] = str(int(row["age"]) + 40)
    for row in cur[:4]:
        row["spend"] = ""
    spec = DriftSpec(
        features={
            "age": FeatureSpec("age", "numeric", Thresholds(psi=0.2, ks=0.2)),
            "spend": FeatureSpec("spend", "numeric", Thresholds(psi=5.0, ks=1.0, missing_delta=0.1)),
        },
        min_sample=10,
    )
    report = analyze_drift(ref, cur, spec)
    features = {row["feature"]: row for row in report["features"]}
    assert report["drift_detected"] is True
    assert "age" in report["drifted_features"]
    assert features["age"]["psi"] > 0.2
    assert "spend" in report["drifted_features"]
    assert features["spend"]["missing_delta"] > 0.1


def test_detects_unseen_category() -> None:
    ref = _rows()
    cur = [dict(row) for row in ref]
    for row in cur[:6]:
        row["plan"] = "enterprise"
    spec = DriftSpec(
        features={"plan": FeatureSpec("plan", "categorical", Thresholds(psi=0.2))},
        min_sample=10,
    )
    report = analyze_drift(ref, cur, spec)
    row = report["features"][0]
    assert row["drifted"] is True
    assert row["unseen_categories"] == ["enterprise"]


def test_missing_feature_in_current_raises() -> None:
    ref = _rows()
    cur = [{"age": "21", "plan": "basic"} for _ in range(12)]
    spec = DriftSpec(features={"spend": FeatureSpec("spend", "numeric")}, min_sample=10)
    try:
        analyze_drift(ref, cur, spec)
    except ValueError as exc:
        assert "missing feature column" in str(exc)
    else:
        raise AssertionError("expected ValueError")
