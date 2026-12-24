# model-drift-watch

Dependency-free Python CLI for **tabular input drift monitoring**. Compare a reference batch against a current batch, compute PSI / KS / missing-rate deltas, and fail CI when drift exceeds thresholds.

Independent prototype; not deployed in production. No data is uploaded or persisted beyond local report files.

## Why

Model behavior changes when the inputs change. `model-drift-watch` gives MLOps and platform teams a small, inspectable gate before inference or retraining:

- numeric features: quantile-binned **PSI** and two-sample **KS**
- categorical features: category **PSI** plus explicit **unseen category** reporting
- missingness: absolute **missing-rate delta**
- per-feature thresholds and type overrides in JSON
- JSON + Markdown reports; exit code `0` ok / `1` drift / `2` usage or sample-size error

## Quick start

Requires Python 3.11+.

```bash
python -m pytest -q
python -m model_drift_watch \
  --reference examples/reference.csv \
  --current examples/current_ok.csv \
  --spec examples/spec.json \
  --out report-ok.json --markdown report-ok.md
```

Example output:

```text
OK: 0/4 features drifted; rows=12/12
```

Drift example:

```bash
python -m model_drift_watch \
  --reference examples/reference.csv \
  --current examples/current_drifted.csv \
  --spec examples/spec.json \
  --out report-drift.json --markdown report-drift.md
```

```text
DRIFT: 4/4 features drifted; rows=12/12
  [age] PSI 10.1589 > 0.2000; KS 1.0000 > 0.2000
  [plan] PSI 12.9479 > 0.2000; unseen categories: ['unlimited']
  [spend] PSI 10.1589 > 0.2000; KS 1.0000 > 0.2000
  [country] PSI 9.0722 > 0.2000
```

Local test run (**16 passed**):

```text
16 passed in 0.09s
```

## Spec

`examples/spec.json`:

```json
{
  "bins": 5,
  "min_sample": 10,
  "thresholds": {"psi": 0.2, "ks": 0.2, "missing_delta": 0.15},
  "ignore": ["id"],
  "features": {
    "age": "numeric",
    "plan": "categorical"
  }
}
```

Features not listed are inferred (numeric if every non-empty reference value parses as a finite float, otherwise categorical). Per-feature overrides are supported:

```json
{"features": {"age": {"kind": "numeric", "thresholds": {"psi": 0.1, "ks": 0.1}}}}
```

## Metrics and caveats

- **PSI**: `sum((current_share - reference_share) * ln(current_share / reference_share))` over shared bins/categories with epsilon smoothing. Quantile edges are computed from the reference batch.
- **KS**: maximum absolute difference between the two empirical CDFs.
- **Unseen categories** are treated as drift even if numeric PSI is small.
- Small batches and discrete integer values make bin-boundary PSI sensitive; the CLI enforces `min_sample` and the spec lets you tune `bins` and thresholds. It does not replace statistical validation or a feature store monitor.

## CI

See `.github/workflows/ci.yml`: runs tests and the no-drift example, uploading `report-ok.json`.

## Project layout

```text
model_drift_watch/
  cli.py       argparse entry point + exit codes
  drift.py     CSV loading, spec parsing, PSI/KS/categorical/missing analysis
  report.py    JSON + Markdown rendering
examples/      reference, no-drift, drifted CSVs + spec
tests/         metrics, analysis, CLI
```

## Limits

- CSV-only batch inputs; no streaming, warehouse, or online serving integration.
- No alert transport (Slack/PagerDuty) or persistent trend database; reports are local artifacts for CI/automation.
- Drift does not prove model quality regression by itself; pair with evaluation gates such as `llm-eval-gate`.
