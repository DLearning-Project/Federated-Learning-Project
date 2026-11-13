"""Break a run's per-window scores down by background file, vessel distance and
far-and-weak flag, at the run's chosen threshold and at 0.5.

  .venv/Scripts/python.exe breakdown.py results/runs/<run_id> [--split val]

Reads <run_dir>/<split>_scores.csv and record.json, joins the split manifest,
and writes <run_dir>/<split>_breakdown.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import dataset
import runs


def false_alarms_by_file(df: pd.DataFrame, threshold: float) -> dict:
    noise = df[df["label"] == 0]
    out = {}
    for clip_id, g in noise.groupby("clip_id", sort=True):
        out[clip_id] = {"windows": int(len(g)), "false_alarm_share": float((g["score"] >= threshold).mean())}
    return out


def vessel_recall(df: pd.DataFrame, threshold: float) -> dict:
    ves = df[df["label"] == 1]
    hit = ves["score"] >= threshold
    by_dist = {d: {"clips": int(len(g)), "recall": float((g["score"] >= threshold).mean())}
               for d, g in ves.groupby("closest_distance", sort=True)}
    far_weak = ves["all_far_weak"].astype(str).str.lower() == "true"
    return {
        "all": {"clips": int(len(ves)), "recall": float(hit.mean())},
        "by_closest_distance": by_dist,
        "all_far_weak": {"clips": int(far_weak.sum()), "recall": float(hit[far_weak].mean()) if far_weak.any() else None},
    }


def score_quantiles(df: pd.DataFrame) -> dict:
    qs = (1, 5, 10, 25, 50, 75, 90, 95, 99)
    return {name: {f"p{q}": float(v) for q, v in zip(qs, np.percentile(df[df["label"] == lab]["score"], qs))}
            for lab, name in ((0, "no_vessel"), (1, "vessel"))}


def run(run_dir: Path, split: str, threshold: float | None = None, scores_name: str | None = None,
        out_name: str | None = None) -> Path:
    """threshold defaults to record.json's selection; files default to <split>_scores.csv /
    <split>_breakdown.json."""
    run_dir = Path(run_dir)
    rec = json.loads((run_dir / "record.json").read_text(encoding="utf-8"))
    scores_name = scores_name or f"{split}_scores.csv"
    scores = pd.read_csv(run_dir / scores_name, dtype={"offset_s": str})
    manifest = pd.DataFrame(dataset.load_manifest())
    manifest = manifest[manifest["split"] == split][["clip_id", "offset_s", "closest_distance", "all_far_weak", "group"]]
    df = scores.merge(manifest, on=["clip_id", "offset_s"], how="left", validate="one_to_one")
    assert len(df) == len(scores) and df["group"].notna().all()
    threshold = rec["selection"]["threshold"] if threshold is None else threshold
    out = {
        "run_id": rec["run_id"],
        "split": split,
        "scores": scores_name,
        "made_at": runs.now_iso(),
        "code_git": runs.envinfo.git_info(dataset.HERE),
        "threshold": threshold,
        "background_groups": sorted(df[df["label"] == 0]["group"].unique().tolist()),
        "score_quantiles": score_quantiles(df),
        "at_threshold": {"false_alarms_by_file": false_alarms_by_file(df, threshold),
                         "vessel_recall": vessel_recall(df, threshold)},
        "at_0.5": {"false_alarms_by_file": false_alarms_by_file(df, 0.5),
                   "vessel_recall": vessel_recall(df, 0.5)},
        "reproduce": f".venv/Scripts/python.exe breakdown.py {run_dir.relative_to(dataset.HERE).as_posix()} --split {split}",
    }
    return runs.save_json(run_dir / (out_name or f"{split}_breakdown.json"), out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    args = ap.parse_args()
    print(run(Path(args.run_dir).resolve(), args.split))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
