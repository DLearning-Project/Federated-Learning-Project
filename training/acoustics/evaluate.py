"""Phase 3 step 6-7: float32 validation threshold, then evaluate a selected run on TEST, once.

  .venv/Scripts/python.exe evaluate.py rescore-val results/runs/<run_id>   # float32 threshold
  .venv/Scripts/python.exe evaluate.py test results/runs/<run_id>          # once
  .venv/Scripts/python.exe evaluate.py rules results/runs/<run_id>         # alert rules, validation

rescore-val scores validation with the selected checkpoint in float32 and picks
the threshold there (selection_fp32.json); training-time selection scored in
bfloat16. test uses the run's selected checkpoint (hash checked) and the
float32 validation threshold; nothing here is tuned on test. It refuses to run
if the run already has test_scores.csv, and lists earlier (archived) test
evaluations in its output. Writes into the run folder:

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


def _pass_groups(df: pd.DataFrame) -> list[pd.DataFrame]:
    """Each vessel pass's windows in time order (same grouping as vessel_passes)."""
    ves = df[df["label"] == 1].copy()
    ves[["_rec", "_src", "_n", "_idx"]] = ves.apply(_pass_key, axis=1, result_type="expand")
    return [g.sort_values("_idx").reset_index(drop=True)
            for _, g in ves.groupby(["_rec", "_src", "_n"], sort=True)]


def _background_groups(df: pd.DataFrame) -> list[pd.DataFrame]:
    noise = df[df["label"] == 0].assign(_t=lambda d: d["offset_s"].astype(float))
    return [g.sort_values("_t").reset_index(drop=True) for _, g in noise.groupby("clip_id", sort=True)]


def close_rule_metrics(df: pd.DataFrame, t_on: float, k: int, n: int, t_off: float, m: int,
                       max_windows: int) -> dict:
    """One event rule (infer.track_events) on validation-style scores.

    passes: events per pass; a pass with more than one event was split by a dip.
    background: false events and how long they stay open (stage 2 runs while an event is open).
    synthetic_close_s: each pass followed by a background file (pass i -> file i mod count); seconds
    from the end of the pass to the window that closes its event (None if it is still open at the end
    of the file). The join is synthetic: no recording in the data goes from a vessel to background."""
    import infer
    passes, bgs = _pass_groups(df), _background_groups(df)
    rows, delays, still_open = [], [], 0
    for i, g in enumerate(passes):
        e = infer.track_events(g["score"].to_numpy(), t_on, k, n, t_off, m, max_windows)
        rows.append({"events": int(len(set(e[e > 0].tolist()))), "windows": int(len(g)),
                     "windows_in_event": int((e > 0).sum()),
                     "closest_distance": g["closest_distance"].iloc[0]})
        if e[-1] == 0:
            continue
        bg = bgs[i % len(bgs)]["score"].to_numpy()
        joined = infer.track_events(np.concatenate([g["score"].to_numpy(), bg]), t_on, k, n, t_off, m, max_windows)
        last = len(g) - 1
        after = joined[last + 1:] == joined[last]
        if after.all():
            still_open += 1
        else:
            # windows after the pass still in the event (the closing window is one of them), times 3 s:
            # from the end of the pass to the end of the closing window
            delays.append(int(np.argmin(after)) * WINDOW_SECONDS)
    p = pd.DataFrame(rows)
    bg_events = bg_windows = bg_in_event = 0
    for g in bgs:
        e = infer.track_events(g["score"].to_numpy(), t_on, k, n, t_off, m, max_windows)
        bg_events += int(len(set(e[e > 0].tolist())))
        bg_windows += len(g)
        bg_in_event += int((e > 0).sum())
    hours = bg_windows * WINDOW_SECONDS / 3600
    d = np.array(delays, float)
    return {
        "t_on": t_on, "k": k, "n": n, "t_off": t_off, "m": m, "max_windows": max_windows,
        "passes": int(len(p)), "passes_detected": int((p["events"] > 0).sum()),
        "passes_split": int((p["events"] > 1).sum()),
        "extra_events_in_passes": int((p["events"] - 1).clip(lower=0).sum()),
        "share_of_pass_windows_in_event": float(p["windows_in_event"].sum() / p["windows"].sum()),
        "background": {"events": bg_events, "windows": bg_windows, "hours": hours,
                       "false_events_per_hour": bg_events / hours if hours else float("nan"),
                       "windows_in_event": bg_in_event,
                       "minutes_open_per_hour": (bg_in_event * WINDOW_SECONDS / 60) / hours if hours else float("nan")},
        "synthetic_close_s": ({"median": float(np.median(d)), "p90": float(np.percentile(d, 90)),
                               "max": float(d.max()), "joins": int(len(d))} if len(d) else None),
        "synthetic_still_open_at_file_end": still_open,
    }


def vessel_passes(df: pd.DataFrame, threshold: float, k: int, n: int) -> dict:
    ves = df[df["label"] == 1].copy()
    keys = ves.apply(_pass_key, axis=1, result_type="expand")
    ves[["_rec", "_src", "_n", "_idx"]] = keys
    rows, lengths = [], []
    for (rec, src, seg), g in ves.groupby(["_rec", "_src", "_n"], sort=True):
        g = g.sort_values("_idx")
        alerts = alerts_k_of_n(g["score"].to_numpy() >= threshold, k, n)
        detected = bool(alerts.any())
        rows.append({"pass": f"{rec}|{src}|{seg}", "clips": len(g), "detected": detected,
                     "closest_distance": g["closest_distance"].iloc[0],
                     "seconds_to_alert": (int(np.argmax(alerts)) + 1) * WINDOW_SECONDS if detected else None})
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
        "earliest_possible_s": float(k * WINDOW_SECONDS),
        "seconds_to_alert": _latency(p.loc[p["detected"], "seconds_to_alert"].to_numpy(float)),
        "by_closest_distance": by_dist,
        "missed": p.loc[~p["detected"], ["pass", "clips", "closest_distance"]].to_dict("records"),
    }


def _latency(seconds: np.ndarray) -> dict | None:
    """Seconds from the first window of a pass to the first alert (end of the alerting window)."""
    if not len(seconds):
        return None
    return {"median": float(np.median(seconds)), "p90": float(np.percentile(seconds, 90)),
            "max": float(seconds.max())}


def compare_rules(df: pd.DataFrame, threshold: float, rules: list[tuple[int, int]]) -> list[dict]:
    """False alarms per hour, passes detected and time to alert for each k-of-n rule, same scores."""
    out = []
    for k, n in rules:
        bg = background_false_alarms(df, threshold, k, n)
        vp = vessel_passes(df, threshold, k, n)
        out.append({"rule": f"{k} of {n}", "k": k, "n": n,
                    "earliest_possible_s": vp["earliest_possible_s"],
                    "false_alarms_per_hour": bg["false_alarms_per_hour"], "background_events": bg["events"],
                    "background_hours": bg["hours"],
                    "passes": vp["passes"], "passes_detected": vp["detected"],
                    "passes_detected_share": vp["detected_share"],
                    "seconds_to_alert": vp["seconds_to_alert"], "missed": vp["missed"]})
    return out


def previous_test_evaluations(run_dir: Path) -> list[str]:
    """Archived earlier test evaluations of this run (test_<tag>_evaluation.json)."""
    return sorted(p.name for p in Path(run_dir).glob("test_*_evaluation.json"))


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


def _load_selected(run_dir: Path):
    import model as model_mod
    rec = json.loads((run_dir / "record.json").read_text(encoding="utf-8"))
    sel = rec["selection"]
    ckpt = dataset.HERE / sel["checkpoint"]
    sha = model_mod.sha256_file(ckpt)
    if sha != sel["checkpoint_sha256"]:
        raise ValueError(f"checkpoint {ckpt} has SHA-256 {sha}, record says {sel['checkpoint_sha256']}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = model_mod.VesselDetector(outputs=len(rec.get("data", {}).get("outputs") or [None]))
    net.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    return rec, net.to(device), device, sha


def _score(split: str, net, device: str, batch_size: int):
    cache = dataset.build_cache(dataset.MANIFEST, dataset.DATA_ROOT, dataset.CACHE_DIR, split)
    loader = DataLoader(dataset.WaveformDataset(cache), batch_size=batch_size, shuffle=False)
    scores, labels = train.predict(net, loader, device)
    return cache, scores, labels


def rescore_validation(run_dir: Path) -> Path:
    """Float32 validation scores and threshold for the selected checkpoint (selection_fp32.json)."""
    run_dir = Path(run_dir)
    if (run_dir / "selection_fp32.json").exists():
        raise RuntimeError(f"{run_dir / 'selection_fp32.json'} already exists")
    rec, net, device, sha = _load_selected(run_dir)
    cache, scores, labels = _score("val", net, device, rec["training"]["batch_size"])
    train.save_scores_csv(run_dir / "val_scores_fp32.csv", cache, scores, labels)
    threshold = train.choose_threshold(scores, labels)
    breakdown.run(run_dir, "val", threshold=threshold, scores_name="val_scores_fp32.csv",
                  out_name="val_breakdown_fp32.json")
    out = {
        "run_id": rec["run_id"],
        "made_at": runs.now_iso(),
        "env": runs.envinfo.collect_env(),
        "why": "Training-time scoring used bfloat16 autocast (a few hundred distinct validation scores, ties at "
               "the threshold). This re-scores validation in float32, as the exported model will run.",
        "checkpoint": rec["selection"]["checkpoint"], "checkpoint_sha256": sha,
        "rule": "threshold = max validation balanced accuracy (train.choose_threshold)",
        "threshold": threshold,
        "distinct_scores": int(len(np.unique(scores))),
        "val_at_threshold": train.window_metrics(scores, labels, threshold),
        "val_at_0.5": train.window_metrics(scores, labels, 0.5),
        "bfloat16_selection_threshold": rec["selection"]["threshold"],
        "val_scores": "val_scores_fp32.csv",
        "breakdown": "val_breakdown_fp32.json",
        "reproduce": f".venv/Scripts/python.exe evaluate.py rescore-val {run_dir.relative_to(dataset.HERE).as_posix()}",
    }
    return runs.save_json(run_dir / "selection_fp32.json", out)


def _scores_with_manifest(scores_csv: Path, split: str) -> pd.DataFrame:
    table = pd.read_csv(scores_csv, dtype={"offset_s": str})
    man = pd.DataFrame(dataset.load_manifest())
    man = man[man["split"] == split][["clip_id", "offset_s", "sources", "closest_distance"]]
    return table.merge(man, on=["clip_id", "offset_s"], how="left", validate="one_to_one")


DEFAULT_RULES = [(1, 1), (2, 2), (2, 3), (3, 3), (3, 4), (3, 5), (4, 5)]


def compare_rules_on_validation(run_dir: Path, rules=DEFAULT_RULES) -> Path:
    """Alert rules on the float32 validation scores at the float32 validation threshold (no test data)."""
    run_dir = Path(run_dir)
    selection = json.loads((run_dir / "selection_fp32.json").read_text(encoding="utf-8"))
    table = _scores_with_manifest(run_dir / "val_scores_fp32.csv", "val")
    out = {
        "run_id": selection["run_id"],
        "split": "val",
        "made_at": runs.now_iso(),
        "code_git": runs.envinfo.git_info(dataset.HERE),
        "scores": "val_scores_fp32.csv",
        "threshold": selection["threshold"], "threshold_from": "selection_fp32.json",
        "window_seconds": WINDOW_SECONDS,
        "rules": compare_rules(table, selection["threshold"], rules),
        "notes": [
            "Windows are 3 s and do not overlap, so k of n can first fire k * 3 s after a pass starts.",
            "seconds_to_alert counts from the first labeled clip of a pass to the end of the window that "
            "fires; the label start is not the moment the sound first reaches the hydrophone.",
            "Background files are hand-picked clean recordings, so false alarms per hour are optimistic.",
        ],
        "reproduce": f".venv/Scripts/python.exe evaluate.py rules {run_dir.relative_to(dataset.HERE).as_posix()}",
    }
    return runs.save_json(run_dir / "val_alert_rules.json", out)


def event_classification(stage1: pd.DataFrame, stage2_scores: pd.DataFrame, t_on: float, k: int, n: int,
                         t_off: float, m: int, max_windows: int, thresholds: dict) -> dict:
    """Per vessel pass, as the node would run: stage 1 events (infer.track_events) on the pass's windows;
    stage 2 only on windows inside an event; each output's classification = running mean over the
    event windows (infer.classify_events), taken at the pass's last event window. A pass's label is
    its clips' label (one source list per pass); masked labels are not graded. Passes without an event
    are counted, not graded (stage 2 never runs on them)."""
    import infer
    import stage2
    names = list(thresholds)
    s2 = stage2_scores.astype({"offset_s": str}).set_index(["clip_id", "offset_s"])
    thr = np.array([thresholds[nm] for nm in names], float)
    result = {nm: {g: {"yes": {"passes": 0, "correct": 0}, "no": {"passes": 0, "correct": 0}}
                   for g in ("all", "single_vessel", "multiple_vessels")} for nm in names}
    passes = with_event = 0
    for g in _pass_groups(stage1):
        keys = list(zip(g["clip_id"], g["offset_s"].astype(str)))
        if not all(key in s2.index for key in keys):
            continue  # pass left out of stage 2 (no known label)
        passes += 1
        events = infer.track_events(g["score"].to_numpy(), t_on, k, n, t_off, m, max_windows)
        if not (events > 0).any():
            continue
        with_event += 1
        rows = s2.loc[keys]
        probs = rows[[f"score_{nm}" for nm in names]].to_numpy(float)
        inside = events > 0
        mean = probs[inside].mean(axis=0)  # all event windows of the pass (= running mean at its last one)
        last_event = events[inside][-1]
        if (events[inside] != last_event).any():  # a split pass: use the last event's own running mean
            mean = probs[events == last_event].mean(axis=0)
        group = "single_vessel" if stage2.vessel_count(g["sources"].iloc[0]) == 1 else "multiple_vessels"
        for j, nm in enumerate(names):
            y = int(rows[f"label_{nm}"].iloc[0])
            if y < 0:
                continue
            ok = int((mean[j] >= thr[j]) == bool(y))
            for grp in ("all", group):
                cell = result[nm][grp]["yes" if y == 1 else "no"]
                cell["passes"] += 1
                cell["correct"] += ok
    return {"passes": passes, "passes_with_event": with_event, **result}


def event_classification_on_validation(stage1_run: Path, stage2_run: Path) -> Path:
    """event_classification on validation with the stage 1 open and close rules (val_close_rules.json
    choice) and stage 2's validation thresholds; writes val_event_classification.json in the stage 2 run."""
    return _event_classification_record(stage1_run, stage2_run, "val", "val_scores_fp32.csv", "val_scores.csv")


def _event_classification_record(stage1_run: Path, stage2_run: Path, split: str, stage1_scores: str,
                                 stage2_scores: str) -> Path:
    stage1_run, stage2_run = Path(stage1_run), Path(stage2_run)
    sel = json.loads((stage1_run / "selection_fp32.json").read_text(encoding="utf-8"))
    rec2 = json.loads((stage2_run / "record.json").read_text(encoding="utf-8"))
    t1 = _scores_with_manifest(stage1_run / stage1_scores, split)
    t2 = pd.read_csv(stage2_run / stage2_scores, dtype={"offset_s": str})
    rule = {"k": 4, "n": 5, "t_off": sel["threshold"], "m": 4, "max_windows": int(MAX_EVENT_S // WINDOW_SECONDS)}
    res = event_classification(t1, t2, sel["threshold"], rule["k"], rule["n"], rule["t_off"], rule["m"],
                               rule["max_windows"], rec2["selection"]["threshold"])
    for nm in rec2["selection"]["threshold"]:
        for grp in res[nm].values():
            for cell in grp.values():
                cell["accuracy"] = cell["correct"] / cell["passes"] if cell["passes"] else None
    out = {"stage2_run": rec2["run_id"], "stage1_run": sel["run_id"], "split": split,
           "scores": {"stage1": stage1_scores, "stage2": stage2_scores}, "made_at": runs.now_iso(),
           "code_git": runs.envinfo.git_info(dataset.HERE), "t_on": sel["threshold"], "event_rule": rule,
           "thresholds": rec2["selection"]["threshold"], **res,
           "notes": ["One pass = one recording's labeled clip sequence with one source list (evaluate._pass_groups).",
                     "Classification = per output, mean stage 2 probability over the pass's event windows, against "
                     "the output's validation threshold (contract event_classification rule).",
                     "Few passes: read these as a check, not a precise rate."],
           "reproduce": f".venv/Scripts/python.exe evaluate.py event-classes "
                        f"{stage1_run.relative_to(dataset.HERE).as_posix()} "
                        f"{stage2_run.relative_to(dataset.HERE).as_posix()}"}
    return runs.save_json(stage2_run / f"{split}_event_classification.json", out)


CRAFT_TEST_FILES = ("test_scores.csv", "test_portia_scores.csv", "test_craft_evaluation.json")


def evaluate_craft_test(stage1_run: Path, stage2_run: Path) -> Path:
    """The one-time test evaluation of a two-output stage 2 run, with settings fixed on validation:
    QiandaoEar22 test per window (thresholds from validation) and per pass (stage 1 test scores,
    open 4 of 5, close t_off = t_on and m = 4, running mean), and PORTIA test (report only).
    Refuses if any test output already exists; test_scores.csv is written first."""
    import portia
    import stage2
    from torch.utils.data import DataLoader
    stage1_run, stage2_run = Path(stage1_run), Path(stage2_run)
    done = [f for f in CRAFT_TEST_FILES if (stage2_run / f).exists()]
    if done:
        raise RuntimeError(f"{stage2_run.name} was already test-evaluated ({', '.join(done)})")
    rec, net, device, sha = _load_selected(stage2_run)
    names, thr = rec["data"]["outputs"], rec["selection"]["threshold"]
    bs = rec["training"]["batch_size"]

    cache = stage2.view("test", "craft")
    scores, labels = train.predict(net, DataLoader(dataset.WaveformDataset(cache), batch_size=bs, shuffle=False),
                                   device)
    train.save_scores_csv(stage2_run / "test_scores.csv", cache, scores, labels, outputs=names)  # marks evaluated
    pcache = portia.build_cache(pd.read_csv(portia.SELECTION_CSV), "test")
    ps, pl = train.predict(net, DataLoader(dataset.WaveformDataset(pcache), batch_size=bs, shuffle=False), device)
    train.save_scores_csv(stage2_run / "test_portia_scores.csv", pcache, ps, pl, outputs=names)

    thresholds = [thr[n] for n in names]
    window = train.output_metrics(scores, labels, thresholds, names)
    stage2.craft_breakdown(stage2_run, "test", scores_name="test_scores.csv")
    _event_classification_record(stage1_run, stage2_run, "test", "test_scores.csv", "test_scores.csv")
    portia.breakdown(stage2_run, "test", scores_name="test_portia_scores.csv", out_name="test_portia_breakdown.json")
    out = {
        "run_id": rec["run_id"], "split": "test", "evaluated_at": runs.now_iso(), "env": runs.envinfo.collect_env(),
        "scoring": "float32 (train.predict)", "checkpoint": rec["selection"]["checkpoint"],
        "checkpoint_sha256": sha, "thresholds": thr, "thresholds_from": "record.json selection (validation)",
        "stage1_run": stage1_run.name,
        "event_rule": {"open": "4 of 5 >= t_on", "t_off": "t_on", "m": 4, "max_event_s": MAX_EVENT_S},
        "window_metrics_at_thresholds": window,
        "breakdown": "test_craft_breakdown.json", "per_pass": "test_event_classification.json",
        "portia": "test_portia_breakdown.json (report only: the run was not trained on PORTIA)",
        "notes": ["Settings (model, thresholds, event rules) were all fixed on validation before this evaluation.",
                  "Masked labels (-1) are not graded.",
                  "Single-vessel results rest on few passes; see the per-pass record."],
        "reproduce": f".venv/Scripts/python.exe evaluate.py craft-test {stage1_run.relative_to(dataset.HERE).as_posix()} "
                     f"{stage2_run.relative_to(dataset.HERE).as_posix()}",
    }
    return runs.save_json(stage2_run / "test_craft_evaluation.json", out)


CLOSE_T_OFF = [0.5, 0.7, 0.8, 0.9]   # plus t_on itself
CLOSE_M = [1, 2, 3, 4, 5, 6]
MAX_EVENT_S = 600.0                   # safety cap, not tuned (decided 2026-11-16)


def compare_close_rules_on_validation(run_dir: Path, k: int = 4, n: int = 5) -> Path:
    """Event close rules (t_off, m) on the stage 1 float32 validation scores, open rule k of n at the
    float32 validation threshold; writes val_close_rules.json (no test data)."""
    run_dir = Path(run_dir)
    selection = json.loads((run_dir / "selection_fp32.json").read_text(encoding="utf-8"))
    t_on = selection["threshold"]
    table = _scores_with_manifest(run_dir / "val_scores_fp32.csv", "val")
    max_windows = int(MAX_EVENT_S // WINDOW_SECONDS)
    grid = [close_rule_metrics(table, t_on, k, n, t_off, m, max_windows)
            for t_off in sorted({*CLOSE_T_OFF, t_on}) for m in CLOSE_M]
    out = {
        "run_id": selection["run_id"], "split": "val", "made_at": runs.now_iso(),
        "code_git": runs.envinfo.git_info(dataset.HERE),
        "scores": "val_scores_fp32.csv", "t_on": t_on, "t_on_from": "selection_fp32.json",
        "open_rule": f"{k} of {n}", "max_event_s": MAX_EVENT_S, "window_seconds": WINDOW_SECONDS,
        "rule": "infer.track_events: open when k of the last n windows (since the last close) >= t_on; close at "
                "the window that makes m in a row < t_off, or at max_event_s; the closing window is in the event",
        "grid": grid,
        "notes": [
            "passes_split: passes that a dip in the scores splits into more than one event (each extra event "
            "would be a new detection at C2).",
            "background: false events and minutes per hour with an event open; stage 2 runs during those minutes.",
            "synthetic_close_s: each validation pass joined to a validation background file (pass i -> file i mod "
            "count); seconds from the end of the pass to the end of the closing window. Synthetic: no recording "
            "in the dataset goes from a vessel to background, and real vessels fade out gradually.",
            "Background files are hand-picked clean recordings, so false events are optimistic for a real buoy.",
            "max_event_s is a safety cap, not tuned: passes in the data are far shorter.",
        ],
        "reproduce": f".venv/Scripts/python.exe evaluate.py close-rules "
                     f"{run_dir.relative_to(dataset.HERE).as_posix()} --k {k} --n {n}",
    }
    return runs.save_json(run_dir / "val_close_rules.json", out)


def evaluate_run(run_dir: Path, k: int = 2, n: int = 3) -> Path:
    run_dir = Path(run_dir)
    guard_single_evaluation(run_dir)
    sel_path = run_dir / "selection_fp32.json"
    if not sel_path.exists():
        raise RuntimeError(f"run `evaluate.py rescore-val {run_dir}` first (float32 threshold)")
    selection = json.loads(sel_path.read_text(encoding="utf-8"))
    rec, net, device, sha = _load_selected(run_dir)
    cache, scores, labels = _score("test", net, device, rec["training"]["batch_size"])
    train.save_scores_csv(run_dir / "test_scores.csv", cache, scores, labels)  # written first: marks "evaluated"

    threshold = selection["threshold"]
    m_thr = train.window_metrics(scores, labels, threshold)
    m_half = train.window_metrics(scores, labels, 0.5)
    breakdown.run(run_dir, "test", threshold=threshold)

    table = _scores_with_manifest(run_dir / "test_scores.csv", "test")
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
        "scoring": "float32 (train.predict)",
        "previous_test_evaluations": previous_test_evaluations(run_dir),
        "checkpoint": rec["selection"]["checkpoint"], "checkpoint_sha256": sha,
        "threshold": threshold, "threshold_from": "selection_fp32.json (validation, float32)",
        "distinct_scores": int(len(np.unique(scores))),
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
        "reproduce": f".venv/Scripts/python.exe evaluate.py test {run_dir.relative_to(dataset.HERE).as_posix()} --k {k} --n {n}",
    }
    return runs.save_json(run_dir / "test_evaluation.json", out)


def main() -> int:
    ap = argparse.ArgumentParser(description="Float32 validation threshold, then the one-time test evaluation")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("rescore-val")
    r.add_argument("run_dir")
    t = sub.add_parser("test")
    t.add_argument("run_dir")
    t.add_argument("--k", type=int, default=2)
    t.add_argument("--n", type=int, default=3)
    ru = sub.add_parser("rules", help="compare k-of-n alert rules on validation")
    ru.add_argument("run_dir")
    cr = sub.add_parser("close-rules", help="compare event close rules (t_off, m) on validation")
    cr.add_argument("run_dir")
    cr.add_argument("--k", type=int, default=4)
    cr.add_argument("--n", type=int, default=5)
    ct = sub.add_parser("craft-test", help="the one-time test evaluation of a stage 2 two-output run")
    ct.add_argument("run_dir", help="stage 1 run")
    ct.add_argument("stage2_run")
    ec = sub.add_parser("event-classes", help="stage 2 classification per vessel pass on validation")
    ec.add_argument("run_dir", help="stage 1 run")
    ec.add_argument("stage2_run")
    args = ap.parse_args()
    run_dir = Path(args.run_dir).resolve()
    if args.cmd == "rescore-val":
        print(rescore_validation(run_dir))
    elif args.cmd == "rules":
        print(compare_rules_on_validation(run_dir))
    elif args.cmd == "craft-test":
        print(evaluate_craft_test(run_dir, Path(args.stage2_run).resolve()))
    elif args.cmd == "event-classes":
        print(event_classification_on_validation(run_dir, Path(args.stage2_run).resolve()))
    elif args.cmd == "close-rules":
        print(compare_close_rules_on_validation(run_dir, args.k, args.n))
    else:
        print(evaluate_run(run_dir, args.k, args.n))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
