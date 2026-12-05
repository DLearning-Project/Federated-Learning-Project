"""Run records: one folder per run in results/runs/<run_id>/ (see TRAINING.md, "Run records")."""
from __future__ import annotations

import json
import subprocess
import sys
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import envinfo

HERE = Path(__file__).resolve().parent
RUNS_DIR = HERE / "results" / "runs"


def _git_user() -> str | None:
    try:
        out = subprocess.run(["git", "config", "user.name"], cwd=HERE, capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


@contextmanager
def keep_awake():
    """Ask Windows not to sleep while the block runs (no settings changed; ends with the
    block or the process). Closing the lid can still sleep the laptop. Yields whether
    the request was made."""
    active = False
    if sys.platform == "win32":
        import ctypes
        es_continuous, es_system_required = 0x80000000, 0x00000001
        active = bool(ctypes.windll.kernel32.SetThreadExecutionState(es_continuous | es_system_required))
    try:
        yield active
    finally:
        if active:
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def start_record(name: str, goal: str, operator: str | None = None) -> dict:
    now = datetime.now(timezone.utc)
    return {
        "run_id": f"{now:%Y%m%d-%H%M%S}_{name}",
        "experiment": name,
        "started_at": now.isoformat(timespec="seconds"),
        "who": {"operator": operator or _git_user(), "goal": goal},
        "env": envinfo.collect_env(),
    }


def run_dir(record: dict, root: Path = RUNS_DIR) -> Path:
    d = Path(root) / record["run_id"]
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_json(path: Path, obj) -> Path:
    """Write JSON with LF line endings so the file hash is the same on every OS."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=2, default=str)
        f.write("\n")
    return path
