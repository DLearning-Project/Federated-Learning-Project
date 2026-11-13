"""Phase 3 step 6-7: evaluate a selected run on the TEST split, once.

  .venv/Scripts/python.exe evaluate.py results/runs/<run_id>

Uses the run's selected checkpoint (hash checked) and its validation threshold;
nothing here is tuned on test. Refuses to run if the run already has
test_scores.csv. Writes into the run folder:

  test_scores.csv       one row per window
  test_breakdown.json   per background file, per distance, far-and-weak (breakdown.py)
  test_evaluation.json  window metrics + buoy-style metrics + environment
  test_plots.png        ROC curve and confusion matrix

Buoy-style metrics use an alert rule fixed in advance (not tuned): alert when
k of the last n windows score at or above the threshold (default 2 of 3).
  - false alarms per hour: alert events (runs of alerting windows) in the
    background files, in time order, per hour of background audio;
  - share of vessel passes detected: a pass is the clips of one recording with
    the same source label and segment number, ordered by clip number (assumed
    back to back in time); detected if the rule fires anywhere in the pass.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

import breakdown
import dataset
import qiandao
import runs
import train

WINDOW_SECONDS = dataset.CLIP_SECONDS


def alerts_k_of_n(above: np.ndarray, k: int, n: int) -> np.ndarray:
    """alert[i] = at least k of windows i-n+1 .. i are above the threshold."""
    above = np.asarray(above, bool).astype(int)
    csum = np.concatenate([[0], np.cumsum(above)])
    i = np.arange(len(above))
    counts = csum[i + 1] - csum[np.maximum(0, i - n + 1)]
    return counts >= k


def count_events(alerts: np.ndarray) -> int:
    """Number of separate alert runs (rising edges)."""
    a = np.asarray(alerts, bool)
    return int(a[0]) + int(np.sum(a[1:] & ~a[:-1])) if len(a) else 0


def background_false_alarms(df: pd.DataFrame, threshold: float, k: int, n: int) -> dict:
    noise = df[df["label"] == 0].assign(_t=lambda d: d["offset_s"].astype(float))
    by_file, events, windows = {}, 0, 0
    for clip_id, g in noise.sort_values(["clip_id", "_t"]).groupby("clip_id", sort=True):
        e = count_events(alerts_k_of_n(g["score"].to_numpy() >= threshold, k, n))
        by_file[clip_id] = {"windows": int(len(g)), "events": e}
        events += e
        windows += len(g)
    hours = windows * WINDOW_SECONDS / 3600
    return {"rule": f"{k} of {n}", "events": events, "windows": windows, "hours": hours,
            "false_alarms_per_hour": events / hours if hours else float("nan"), "by_file": by_file}


def _pass_key(row) -> tuple:
    p = qiandao.parse_ship_stem(Path(row["clip_id"]).stem)
    return p["recording_ts"], row["sources"], p["n"], p["idx"]


def vessel_passes(df: pd.DataFrame, threshold: float, k: int, n: int) -> dict:
    ves = df[df["label"] == 1].copy()
    keys = ves.apply(_pass_key, axis=1, result_type="expand")
    ves[["_rec", "_src", "_n", "_idx"]] = keys
    rows, lengths = [], []
    for (rec, src, seg), g in ves.groupby(["_rec", "_src", "_n"], sort=True):
        g = g.sort_values("_idx")
        detected = bool(alerts_k_of_n(g["score"].to_numpy() >= threshold, k, n).any())
        rows.append({"pass": f"{rec}|{src}|{seg}", "clips": len(g), "detected": detected,
                     "closest_distance": g["closest_distance"].iloc[0]})
        lengths.append(len(g))
    p = pd.DataFrame(rows)
    by_dist = {}
    for d, g in p.groupby("closest_distance", sort=True):
        by_dist[d] = {"passes": int(len(g)), "detected": int(g["detected"].sum()), "share": float(g["detected"].mean())}
    return {
        "rule": f"{k} of {n}",
        "passes": int(len(p)),
        "detected": int(p["detected"].sum()),
        "detected_share": float(p["detected"].mean()),
        "passes_shorter_than_k": int((p["clips"] < k).sum()),
        "pass_length_clips": {"min": int(min(lengths)), "median": float(np.median(lengths)), "max": int(max(lengths))},
        "by_closest_distance": by_dist,
        "missed": p.loc[~p["detected"], ["pass", "clips", "closest_distance"]].to_dict("records"),
    }


def guard_single_evaluation(run_dir: Path) -> None:
    if (Path(run_dir) / "test_scores.csv").exists():
        raise RuntimeError(f"{run_dir} was already evaluated on test (test_scores.csv exists); "
                           "the test split is evaluated once per run")


def plot_test(scores: np.ndarray, labels: np.ndarray, m: dict, path: Path) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve
    fpr, tpr, _ = roc_curve(labels, scores)
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4))
    a.plot(fpr, tpr)
    a.plot([0, 1], [0, 1], color="0.7", ls="--")
    pt_fpr = 1 - m["recall_no_vessel"]
    a.scatter([pt_fpr], [m["recall_vessel"]], color="C3", zorder=3, label=f"threshold {m['threshold']:.3f}")
    a.set_xlabel("false-alarm share (no-vessel windows)"); a.set_ylabel("vessel windows detected")
    a.set_title(f"Test ROC (AUC {m['roc_auc']:.3f})"); a.legend()
    c = m["confusion"]
    grid = np.array([[c["tn"], c["fp"]], [c["fn"], c["tp"]]])
    b.imshow(grid, cmap="Blues")
    for (i, j), v in np.ndenumerate(grid):
        b.text(j, i, str(v), ha="center", va="center", fontsize=13)
    b.set_xticks([0, 1], ["no vessel", "vessel"]); b.set_yticks([0, 1], ["no vessel", "vessel"])
    b.set_xlabel("predicted"); b.set_ylabel("true"); b.set_title("Test windows at the threshold")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def evaluate_run(run_dir: Path, k: int = 2, n: int = 3) -> Path:
    import model as model_mod

    run_dir = Path(run_dir)
    guard_single_evaluation(run_dir)
    rec = json.loads((run_dir / "record.json").read_text(encoding="utf-8"))
    sel = rec["selection"]
    ckpt = dataset.HERE / sel["checkpoint"]
    sha = model_mod.sha256_file(ckpt)
    if sha != sel["checkpoint_sha256"]:
        raise ValueError(f"checkpoint {ckpt} has SHA-256 {sha}, record says {sel['checkpoint_sha256']}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = model_mod.VesselDetector()
    net.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    net.to(device)
    cache = dataset.build_cache(dataset.MANIFEST, dataset.DATA_ROOT, dataset.CACHE_DIR, "test")
    loader = DataLoader(dataset.WaveformDataset(cache), batch_size=rec["training"]["batch_size"], shuffle=False)
    scores, labels = train.predict(net, loader, device, amp=True)
    train.save_scores_csv(run_dir / "test_scores.csv", cache, scores, labels)  # written first: marks "evaluated"

    threshold = sel["threshold"]
    m_thr = train.window_metrics(scores, labels, threshold)
    m_half = train.window_metrics(scores, labels, 0.5)
    breakdown.run(run_dir, "test")

    table = pd.read_csv(run_dir / "test_scores.csv", dtype={"offset_s": str})
    man = pd.DataFrame(dataset.load_manifest())
    man = man[man["split"] == "test"][["clip_id", "offset_s", "sources", "closest_distance"]]
    table = table.merge(man, on=["clip_id", "offset_s"], how="left", validate="one_to_one")
    buoy = {}
    for kk, nn in ((k, n), (1, 1)):
        buoy[f"{kk}_of_{nn}"] = {"background": background_false_alarms(table, threshold, kk, nn),
                                 "vessel_passes": vessel_passes(table, threshold, kk, nn)}
    plot_test(scores, labels, m_thr, run_dir / "test_plots.png")

    out = {
        "run_id": rec["run_id"],
        "split": "test",
        "evaluated_at": runs.now_iso(),
        "env": runs.envinfo.collect_env(),
        "checkpoint": sel["checkpoint"], "checkpoint_sha256": sha,
        "threshold": threshold, "threshold_from": "validation (record.json selection)",
        "class_counts": np.bincount(labels, minlength=2).tolist(),
        "window_metrics_at_threshold": m_thr,
        "window_metrics_at_0.5": m_half,
        "buoy": buoy,
        "buoy_notes": [
            f"Alert rule {k} of {n} fixed before evaluation, not tuned; 1 of 1 (every window) shown for comparison.",
            "Background files are hand-picked clean recordings, so false alarms per hour are optimistic for a real buoy.",
            "Ship recordings contain only labeled vessel segments, so passes cannot measure false alarms.",
            "Clips of one pass are assumed back to back in time (3 s each); the names do not give absolute times.",
        ],
        "breakdown": "test_breakdown.json",
        "reproduce": f".venv/Scripts/python.exe evaluate.py {run_dir.relative_to(dataset.HERE).as_posix()} --k {k} --n {n}",
    }
    return runs.save_json(run_dir / "test_evaluation.json", out)


def main() -> int:
    ap = argparse.ArgumentParser(description="Evaluate a run on the test split (once)")
    ap.add_argument("run_dir")
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--n", type=int, default=3)
    args = ap.parse_args()
    print(evaluate_run(Path(args.run_dir).resolve(), args.k, args.n))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
