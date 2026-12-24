"""Drift metrics and feature analysis."""

from __future__ import annotations

import bisect
import csv
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

DEFAULT_EPSILON = 1e-6


@dataclass(frozen=True)
class Thresholds:
    psi: float = 0.2
    ks: float = 0.15
    missing_delta: float = 0.10


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    kind: str  # "numeric" | "categorical"
    thresholds: Thresholds = field(default_factory=Thresholds)


@dataclass(frozen=True)
class DriftSpec:
    features: dict[str, FeatureSpec]
    bins: int = 10
    min_sample: int = 20
    epsilon: float = DEFAULT_EPSILON


@dataclass(frozen=True)
class FeatureReport:
    feature: str
    kind: str
    psi: float
    ks: float | None
    missing_rate_reference: float
    missing_rate_current: float
    drifted: bool
    reasons: list[str]
    unseen_categories: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "feature": self.feature,
            "kind": self.kind,
            "psi": round(self.psi, 6),
            "missing_rate_reference": round(self.missing_rate_reference, 6),
            "missing_rate_current": round(self.missing_rate_current, 6),
            "missing_delta": round(abs(self.missing_rate_current - self.missing_rate_reference), 6),
            "drifted": self.drifted,
            "reasons": self.reasons,
        }
        if self.ks is not None:
            result["ks"] = round(self.ks, 6)
        if self.unseen_categories:
            result["unseen_categories"] = self.unseen_categories
        return result


def load_table(path: str | Path) -> tuple[list[str], list[dict[str, str]]]:
    with Path(path).open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError(f"{path}: CSV requires a header row")
        rows = [dict(row) for row in reader]
    if not rows:
        raise ValueError(f"{path}: CSV has no data rows")
    return list(reader.fieldnames), rows


def parse_float(raw: str | None) -> float | None:
    if raw is None:
        return None
    text = raw.strip()
    if not text or text.lower() in {"na", "nan", "null", "none"}:
        return None
    try:
        value = float(text)
    except ValueError:
        return None
    if math.isnan(value) or math.isinf(value):
        return None
    return value


def infer_kind(rows: Sequence[Mapping[str, str]], feature: str) -> str:
    seen = 0
    numeric = 0
    for row in rows:
        raw = row.get(feature)
        if raw is None or raw.strip() == "":
            continue
        seen += 1
        if parse_float(raw) is not None:
            numeric += 1
    if seen > 0 and numeric == seen:
        return "numeric"
    return "categorical"


def load_spec(path: str | Path | None, reference_rows: Sequence[Mapping[str, str]]) -> DriftSpec:
    data: dict[str, Any] = {}
    if path is not None:
        import json

        loaded = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            raise ValueError("spec must be a JSON object")
        data = loaded
    default_thresholds = Thresholds(
        psi=float((data.get("thresholds") or {}).get("psi", 0.2)),
        ks=float((data.get("thresholds") or {}).get("ks", 0.15)),
        missing_delta=float((data.get("thresholds") or {}).get("missing_delta", 0.10)),
    )
    ignored = set(data.get("ignore") or [])
    raw_features = data.get("features") or {}
    if not isinstance(raw_features, dict):
        raise ValueError("spec.features must be an object")
    columns = list(reference_rows[0].keys()) if reference_rows else []
    features: dict[str, FeatureSpec] = {}
    for name in raw_features:
        if name not in columns:
            raise ValueError(f"configured feature {name!r} not found in reference CSV")
    for name in columns:
        if name in ignored:
            continue
        configured = raw_features.get(name)
        if isinstance(configured, str):
            kind = configured
            override = {}
        elif isinstance(configured, dict):
            kind = str(configured.get("kind") or infer_kind(reference_rows, name))
            override = configured.get("thresholds") or {}
        else:
            kind = infer_kind(reference_rows, name)
            override = {}
        if kind not in {"numeric", "categorical"}:
            raise ValueError(f"feature {name!r}: kind must be numeric or categorical")
        thresholds = Thresholds(
            psi=float(override.get("psi", default_thresholds.psi)),
            ks=float(override.get("ks", default_thresholds.ks)),
            missing_delta=float(override.get("missing_delta", default_thresholds.missing_delta)),
        )
        features[name] = FeatureSpec(name=name, kind=kind, thresholds=thresholds)
    if not features:
        raise ValueError("no features selected for drift analysis")
    return DriftSpec(
        features=features,
        bins=int(data.get("bins", 10)),
        min_sample=int(data.get("min_sample", 20)),
        epsilon=float(data.get("epsilon", DEFAULT_EPSILON)),
    )


def quantile_edges(values: Sequence[float], bins: int) -> list[float]:
    if not values:
        return []
    ordered = sorted(values)
    edges: list[float] = []
    for i in range(bins + 1):
        position = (len(ordered) - 1) * i / bins
        low = math.floor(position)
        high = math.ceil(position)
        if low == high:
            value = ordered[low]
        else:
            weight = position - low
            value = ordered[low] * (1 - weight) + ordered[high] * weight
        edges.append(value)
    return sorted(set(edges))


def bin_counts(values: Sequence[float], edges: Sequence[float]) -> list[int]:
    if not edges:
        return [len(values)]
    if len(edges) == 1:
        return [len(values)]
    counts = [0] * (len(edges) - 1)
    for value in values:
        index = bisect.bisect_right(edges, value) - 1
        index = max(0, min(index, len(counts) - 1))
        counts[index] += 1
    return counts


def _psi_from_counts(
    ref_counts: Sequence[int],
    cur_counts: Sequence[int],
    *,
    epsilon: float,
    ref_total: int | None = None,
    cur_total: int | None = None,
) -> float:
    ref_total = ref_total if ref_total is not None else sum(ref_counts)
    cur_total = cur_total if cur_total is not None else sum(cur_counts)
    if ref_total == 0 or cur_total == 0:
        return 0.0
    total = 0.0
    for ref_count, cur_count in zip(ref_counts, cur_counts):
        ref_p = max(ref_count / ref_total, epsilon)
        cur_p = max(cur_count / cur_total, epsilon)
        total += (cur_p - ref_p) * math.log(cur_p / ref_p)
    return total


def numeric_psi(reference: Sequence[float], current: Sequence[float], bins: int = 10, epsilon: float = DEFAULT_EPSILON) -> float:
    if not reference or not current:
        return 0.0
    edges = quantile_edges(reference, max(1, bins))
    if len(edges) == 1:
        return 0.0
    return _psi_from_counts(bin_counts(reference, edges), bin_counts(current, edges), epsilon=epsilon)


def ks_statistic(reference: Sequence[float], current: Sequence[float]) -> float:
    if not reference or not current:
        return 0.0
    ref = sorted(reference)
    cur = sorted(current)
    i = j = 0
    max_diff = 0.0
    n_ref = len(ref)
    n_cur = len(cur)
    while i < n_ref and j < n_cur:
        if ref[i] <= cur[j]:
            value = ref[i]
        else:
            value = cur[j]
        while i < n_ref and ref[i] <= value:
            i += 1
        while j < n_cur and cur[j] <= value:
            j += 1
        diff = abs(i / n_ref - j / n_cur)
        if diff > max_diff:
            max_diff = diff
    return max_diff


def categorical_psi(reference: Sequence[str], current: Sequence[str], epsilon: float = DEFAULT_EPSILON) -> tuple[float, list[str]]:
    if not reference or not current:
        return 0.0, []
    ref_counts: dict[str, int] = {}
    cur_counts: dict[str, int] = {}
    for value in reference:
        ref_counts[value] = ref_counts.get(value, 0) + 1
    for value in current:
        cur_counts[value] = cur_counts.get(value, 0) + 1
    categories = sorted(set(ref_counts) | set(cur_counts))
    psi = _psi_from_counts(
        [ref_counts.get(cat, 0) for cat in categories],
        [cur_counts.get(cat, 0) for cat in categories],
        epsilon=epsilon,
        ref_total=len(reference),
        cur_total=len(current),
    )
    unseen = sorted(cat for cat in cur_counts if cat not in ref_counts)
    return psi, unseen


def _missing_rate(rows: Sequence[Mapping[str, str]], feature: str) -> float:
    if not rows:
        return 0.0
    missing = sum(1 for row in rows if row.get(feature) is None or row.get(feature, "").strip() == "")
    return missing / len(rows)


def analyze_feature(
    spec: FeatureSpec,
    reference_rows: Sequence[Mapping[str, str]],
    current_rows: Sequence[Mapping[str, str]],
    drift_spec: DriftSpec,
) -> FeatureReport:
    ref_missing = _missing_rate(reference_rows, spec.name)
    cur_missing = _missing_rate(current_rows, spec.name)
    missing_delta = abs(cur_missing - ref_missing)
    reasons: list[str] = []
    if missing_delta > spec.thresholds.missing_delta:
        reasons.append(
            f"missing-rate delta {missing_delta:.4f} > {spec.thresholds.missing_delta:.4f}"
        )
    if spec.kind == "numeric":
        ref_values = [
            value
            for value in (parse_float(row.get(spec.name)) for row in reference_rows)
            if value is not None
        ]
        cur_values = [
            value
            for value in (parse_float(row.get(spec.name)) for row in current_rows)
            if value is not None
        ]
        psi = numeric_psi(ref_values, cur_values, drift_spec.bins, drift_spec.epsilon)
        ks = ks_statistic(ref_values, cur_values)
        if psi > spec.thresholds.psi:
            reasons.append(f"PSI {psi:.4f} > {spec.thresholds.psi:.4f}")
        if ks > spec.thresholds.ks:
            reasons.append(f"KS {ks:.4f} > {spec.thresholds.ks:.4f}")
        return FeatureReport(
            feature=spec.name,
            kind="numeric",
            psi=psi,
            ks=ks,
            missing_rate_reference=ref_missing,
            missing_rate_current=cur_missing,
            drifted=bool(reasons),
            reasons=reasons,
        )
    ref_categories = [
        (row.get(spec.name) or "").strip() for row in reference_rows if (row.get(spec.name) or "").strip()
    ]
    cur_categories = [
        (row.get(spec.name) or "").strip() for row in current_rows if (row.get(spec.name) or "").strip()
    ]
    psi, unseen = categorical_psi(ref_categories, cur_categories, drift_spec.epsilon)
    if psi > spec.thresholds.psi:
        reasons.append(f"PSI {psi:.4f} > {spec.thresholds.psi:.4f}")
    if unseen:
        reasons.append(f"unseen categories: {unseen[:5]}")
    return FeatureReport(
        feature=spec.name,
        kind="categorical",
        psi=psi,
        ks=None,
        missing_rate_reference=ref_missing,
        missing_rate_current=cur_missing,
        drifted=bool(reasons),
        reasons=reasons,
        unseen_categories=unseen,
    )


def analyze_drift(
    reference_rows: Sequence[Mapping[str, str]],
    current_rows: Sequence[Mapping[str, str]],
    spec: DriftSpec,
) -> dict[str, Any]:
    reference_columns = set(reference_rows[0].keys()) if reference_rows else set()
    current_columns = set(current_rows[0].keys()) if current_rows else set()
    for feature in spec.features:
        if feature not in current_columns:
            raise ValueError(f"current CSV is missing feature column {feature!r}")
    reports = [
        analyze_feature(feature_spec, reference_rows, current_rows, spec)
        for feature_spec in spec.features.values()
        if feature_spec.name in reference_columns
    ]
    return {
        "reference_rows": len(reference_rows),
        "current_rows": len(current_rows),
        "min_sample": spec.min_sample,
        "bins": spec.bins,
        "drift_detected": any(report.drifted for report in reports),
        "drifted_features": [report.feature for report in reports if report.drifted],
        "features": [report.to_dict() for report in reports],
    }
