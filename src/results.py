"""Saving each run: one row on the scoreboard CSV + the full text report.
Adapted from the course's ETAI-Pipeline src/results.py (week 7)."""

import os

import pandas as pd
import yaml


def save_scores(path: str, row: dict) -> pd.DataFrame:
    """Appends one run to the CSV at `path` (created if needed) and returns all runs."""
    runs = pd.read_csv(path, dtype={"run": str}) if os.path.exists(path) else pd.DataFrame()
    runs = pd.concat([runs, pd.DataFrame([row])], ignore_index=True)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    runs.to_csv(path, index=False)
    return runs


def save_run(results_dir: str, run: str, settings: dict, report_text: str) -> str:
    """Writes `results_dir/run_<run>.txt`: the settings used (as YAML) + the report."""
    os.makedirs(results_dir, exist_ok=True)
    path = os.path.join(results_dir, f"run_{run}.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"Run: {run}\n" + yaml.safe_dump(settings, sort_keys=False) + "=" * 60 + "\n\n" + report_text)
    return path
