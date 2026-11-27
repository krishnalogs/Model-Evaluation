from __future__ import annotations

import base64
import html
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def write_report(
    comparison: pd.DataFrame,
    examples: pd.DataFrame,
    output_dir: str | Path,
    metrics: Sequence[str],
) -> Path:
    destination = Path(output_dir)
    chart_path = destination / "metrics.png"
    metric_names = [
        metric for metric in metrics
        if metric in comparison.columns and comparison[metric].notna().any()
    ]
    if metric_names:
        chart = comparison.set_index("model_name")[metric_names].plot(
            kind="bar", figsize=(max(8, len(comparison) * 1.5), 5), ylim=(0, 1),
            title="Model quality metrics", rot=20,
        )
        chart.set_ylabel("Score")
        chart.figure.tight_layout()
        chart.figure.savefig(chart_path, dpi=150)
        plt.close(chart.figure)

    failures = examples.loc[examples["status"] == "error", [
        "example_id", "model_name", "prompt", "error"
    ]]
    image = ""
    if chart_path.exists():
        encoded = base64.b64encode(chart_path.read_bytes()).decode("ascii")
        image = f'<img alt="Model metric comparison chart" src="data:image/png;base64,{encoded}">'
    report_path = destination / "report.html"
    report_path.write_text(
        "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">"
        "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">"
        "<title>LLM evaluation report</title>"
        "<style>body{font:15px system-ui;max-width:1100px;margin:2rem auto;padding:0 1rem}"
        "table{border-collapse:collapse;width:100%;margin:1rem 0}th,td{border:1px solid #ddd;"
        "padding:.5rem;text-align:left}th{background:#f3f4f6}img{max-width:100%}"
        "pre{white-space:pre-wrap;overflow-wrap:anywhere}</style></head><body>"
        "<h1>LLM evaluation report</h1>"
        f"<p>Compared {len(comparison)} models across {examples['example_id'].nunique()} "
        f"sampled examples. Failed generations: {(examples['status'] == 'error').sum()}.</p>"
        f"<h2>Comparison</h2>{comparison.to_html(index=False, escape=True, float_format=lambda x: f'{x:.4f}')}"
        f"<h2>Quality metrics</h2>{image or '<p>No successful metric scores are available.</p>'}"
        f"<h2>Generation errors ({len(failures)})</h2>"
        f"{failures.to_html(index=False, escape=True)}"
        "<p>Per-example responses and scores are in <code>per_example.csv</code>.</p>"
        "</body></html>",
        encoding="utf-8",
    )
    return report_path
