"""A minimal experiment log: one CSV row per (run, model, compound).

The MVP's stand-in for an experiment tracker such as MLflow: every `f1se train`
appends its scores with the time, the git commit and the settings, so a number
can always be traced back to the code that produced it.
"""

import subprocess
from pathlib import Path

import pandas as pd


def git_commit() -> str:
    """Short commit hash, suffixed -dirty if the tree has uncommitted changes."""
    try:
        result = subprocess.run(
            ["git", "describe", "--always", "--dirty"],
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return result.stdout.strip()


def log_run(results: pd.DataFrame, path: Path, **settings: object) -> Path:
    """Append the results table to the CSV at `path`, creating it if needed.

    `results` is `TrainResult.results`; `settings` (e.g. pit_mode) become columns.
    """
    rows = results.reset_index()
    meta = {
        "run_at_utc": pd.Timestamp.now(tz="UTC").floor("s").isoformat(),
        "commit": git_commit(),
        **{key: str(value) for key, value in settings.items()},
    }
    rows = pd.concat([pd.DataFrame([meta] * len(rows)), rows], axis=1)

    path.parent.mkdir(parents=True, exist_ok=True)
    rows.to_csv(path, mode="a", header=not path.exists(), index=False)
    return path
