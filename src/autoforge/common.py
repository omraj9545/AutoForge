from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import tempfile
import time
from pathlib import Path
from typing import Any

from . import __version__

PACKAGES = ("numpy", "scipy", "pandas", "scikit-learn", "optuna", "skops")


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def positive_index(config: dict, classes: list[str]) -> int:
    """Use the configured nonrenewal outcome for retention diagnostics."""
    if config.get("retention"):
        return classes.index(config["retention"]["positive"])
    return 1


def rank_candidates(trials, task):
    """Rank one run consistently, including checkpoints with legacy timing."""
    completed = [
        t for t in trials if t["status"] == "completed" and t["family"] != "baseline"
    ]
    legacy = any(t.get("trial_seconds") is None for t in completed)

    def ranking_key(trial):
        elapsed = trial["fit_seconds"]
        if legacy and trial.get("trial_seconds") is not None:
            elapsed = trial["trial_seconds"]
        score = trial["cv_mean"]
        return (-score if task == "classification" else score, elapsed)

    return sorted(completed, key=ranking_key)


def versions() -> dict:
    return {
        "autoforge": __version__,
        "python": ".".join(platform.python_version_tuple()[:2]),
        **{name: importlib.metadata.version(name) for name in PACKAGES},
    }


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_bytes(path: Path, value: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(value)
        # Windows readers/antivirus can briefly hold a file without delete sharing.
        # Retry atomic publication rather than falling back to partially written JSON.
        for attempt in range(10):
            try:
                os.replace(name, path)
                break
            except PermissionError:
                if attempt == 9:
                    raise
                time.sleep(min(0.01 * 2**attempt, 0.2))
    finally:
        Path(name).unlink(missing_ok=True)


def write_json(path: Path, value: Any) -> None:
    write_bytes(path, canonical(value).encode("utf-8"))
