"""CLI for model-drift-watch."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from .drift import analyze_drift, load_spec, load_table
from .report import render_markdown


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="model-drift-watch",
        description="Compare reference and current feature batches and fail CI when drift exceeds thresholds.",
    )
    parser.add_argument("--reference", required=True, help="reference baseline CSV")
    parser.add_argument("--current", required=True, help="current batch CSV")
    parser.add_argument("--spec", default=None, help="optional JSON feature/spec thresholds")
    parser.add_argument("--out", default=None, help="write JSON report path")
    parser.add_argument("--markdown", default=None, help="write Markdown report path")
    parser.add_argument(
        "--no-fail",
        action="store_true",
        help="exit 0 even when drift is detected (report only)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        _, reference_rows = load_table(args.reference)
        _, current_rows = load_table(args.current)
        spec = load_spec(args.spec, reference_rows)
        if len(reference_rows) < spec.min_sample:
            raise ValueError(
                f"reference sample size {len(reference_rows)} is below min_sample {spec.min_sample}"
            )
        if len(current_rows) < spec.min_sample:
            raise ValueError(
                f"current sample size {len(current_rows)} is below min_sample {spec.min_sample}"
            )
        report = analyze_drift(reference_rows, current_rows, spec)
        if args.out:
            Path(args.out).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        if args.markdown:
            Path(args.markdown).write_text(render_markdown(report), encoding="utf-8")
        status = "DRIFT" if report["drift_detected"] else "OK"
        print(
            f"{status}: {len(report['drifted_features'])}/{len(report['features'])} "
            f"features drifted; rows={report['reference_rows']}/{report['current_rows']}"
        )
        for row in report["features"]:
            if row["drifted"]:
                print(f"  [{row['feature']}] " + "; ".join(row["reasons"]))
        if report["drift_detected"] and not args.no_fail:
            return 1
        return 0
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
