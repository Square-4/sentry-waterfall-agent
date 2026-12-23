"""Summarize repeated live runs (results/live_run_*.json) as medians and ranges.

Usage:
    python summarize_runs.py
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

RESULTS_DIR = Path(__file__).resolve().parent / "results"

METRICS = [
    ("Total time (s)", "total_latency_s"),
    ("Model calls", "chat_attempts_total"),
    ("Failed model calls", "failed_calls"),
    ("Waiting on timeouts (s)", "timeout_wait_s"),
    ("Answers from a swapped model", "model_mismatches"),
    ("Tool calls", "tool_calls_total"),
    ("Failed tool calls", "tool_calls_failed"),
    ("Biggest single prompt (tokens)", "peak_prompt_tokens"),
    ("Input tokens", "input_tokens_total"),
    ("Output tokens", "output_tokens_total"),
]


def add_failure_metrics(run: dict) -> dict:
    """Count every failed attempt (timeouts, 429s, other errors) and the time lost to timeouts."""
    failed = [
        a
        for a in run.get("attempts_log", [])
        if a["status"] != "ok" and not a["status"].startswith("skipped")
    ]
    run["failed_calls"] = len(failed)
    run["timeout_wait_s"] = sum(
        a["latency_s"] for a in failed if "timeout" in (a["error_message"] or "").lower()
    )
    return run


def load_runs() -> dict[str, list[dict]]:
    runs: dict[str, list[dict]] = {"buggy": [], "fixed": []}
    for path in sorted(RESULTS_DIR.glob("live_run_*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        for mode in runs:
            if mode in data:
                runs[mode].append(add_failure_metrics(data[mode]))
    return runs


def fmt(values: list[float]) -> str:
    if not values:
        return "-"
    med = statistics.median(values)
    lo, hi = min(values), max(values)
    as_int = all(float(v).is_integer() for v in values)
    if as_int:
        return f"{med:,.0f} ({lo:,.0f}-{hi:,.0f})"
    return f"{med:,.1f} ({lo:,.1f}-{hi:,.1f})"


def main() -> None:
    runs = load_runs()
    n_b, n_f = len(runs["buggy"]), len(runs["fixed"])
    print(f"Live runs: {n_b} buggy, {n_f} fixed. Median (min-max).\n")
    print(f"| | Buggy (n={n_b}) | Fixed (n={n_f}) |")
    print("|---|---:|---:|")
    for label, key in METRICS:
        b = [float(r.get(key, 0)) for r in runs["buggy"]]
        f = [float(r.get(key, 0)) for r in runs["fixed"]]
        print(f"| {label} | {fmt(b)} | {fmt(f)} |")
    swapped_answers = sum(r.get("model_mismatches", 0) for r in runs["buggy"])
    all_answers = sum(len(r.get("winning_slots", [])) for r in runs["buggy"])
    print(f"\nBuggy runs: {swapped_answers} of {all_answers} answers came from a swapped model.")


if __name__ == "__main__":
    main()
