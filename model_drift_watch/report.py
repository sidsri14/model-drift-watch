"""JSON and Markdown report rendering."""

from __future__ import annotations

from typing import Any


def render_markdown(report: dict[str, Any]) -> str:
    status = "DRIFT DETECTED" if report["drift_detected"] else "NO DRIFT"
    lines = [
        f"# Model Drift Report — {status}",
        "",
        f"- Reference rows: {report['reference_rows']}",
        f"- Current rows: {report['current_rows']}",
        f"- Drifted features: {', '.join(report['drifted_features']) or 'none'}",
        "",
        "## Features",
        "",
        "| Feature | Kind | PSI | KS | Missing delta | Drifted | Reasons |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in report["features"]:
        ks = "" if row.get("ks") is None else f"{row['ks']:.4f}"
        reasons = "; ".join(row["reasons"])
        lines.append(
            f"| {row['feature']} | {row['kind']} | {row['psi']:.4f} | {ks} | "
            f"{row['missing_delta']:.4f} | {'yes' if row['drifted'] else 'no'} | {reasons} |"
        )
    lines.extend(
        [
            "",
            "## Method",
            "",
            "- Numeric PSI uses quantile bins from the reference distribution and epsilon smoothing.",
            "- KS is the two-sample empirical CDF distance.",
            "- Categorical PSI compares category proportions and flags unseen categories.",
            "- Missing delta is the absolute difference in empty-value rates.",
        ]
    )
    return "\n".join(lines).rstrip() + "\n"
