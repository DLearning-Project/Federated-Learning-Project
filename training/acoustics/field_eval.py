"""Stage 1 (a kraken_package/stage1-v* package) on the labelled Saguaro Lake run, 2026-11-22 (AS-1 audio).

  .venv/Scripts/python.exe field_eval.py                    # stage1-v1.1.0 -> results/field/lake11-22/stage1_eval.json
  .venv/Scripts/python.exe field_eval.py --version 1.2.0    # -> stage1_eval_v1.2.0.json, stage1_windows_v1.2.0.csv

Headline (pass_metrics.py): per-pass recall (SRD 4.1.2 counted per boat pass), false events per hour of
quiet, and alert delay from the pass's first visible sound. Per-window numbers are kept as diagnostics.
An open-rule table (k of n at the package threshold) shows how the alert delay trades against false events.

Steps:
1. join the Pi's 1-minute FLAC chunks (checked contiguous by sample index) into one 48 kHz file,
   data/field/lake11-22/joined_48k.flac (audio stays out of git);
2. run the package's own infer.py on it, exactly as a node would offline (resample whole recording,
   3 s windows from the first sample, threshold, 4-of-5 open rule, close rule);
3. join its windows to results/field/lake11-22/windows.csv (same 3 s grid from the same first sample)
   and score only the vessel / no_vessel windows (uncertain and excluded are left out).

Reports per window (recall on vessel windows, overall and by the nearest logged distance; false-positive
rate on no_vessel windows; balanced accuracy; ROC-AUC), per event (share of time inside events; events
that start inside quiet stretches) and per reviewed vessel stretch (detected or not, delay from the
stretch's start). The threshold table at other thresholds is a diagnostic on this one recording: choosing
a new threshold from it would tune on the test data, so any change needs other recordings to confirm.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

import field_labels as fl
import pass_metrics as pm

HERE = Path(__file__).resolve().parent
JOINED = HERE / "data" / "field" / "lake11-22" / "joined_48k.flac"
DIAG_THRESHOLDS = (0.5, 0.7, 0.8, 0.9, 0.9387, 0.97, 0.99)
OPEN_RULES = ((4, 5), (3, 4), (2, 3), (2, 2), (1, 1))


def paths(version: str) -> dict:
    suffix = "" if version == "1.1.0" else f"_v{version}"  # 1.1.0 keeps its original file names
    return {"package": HERE / "kraken_package" / f"stage1-v{version}",
            "json": fl.LAKE / f"stage1_eval{suffix}.json", "windows": fl.LAKE / f"stage1_windows{suffix}.csv",
            "scores": HERE / "data" / "field" / "lake11-22" / f"stage1_scores{suffix}.csv"}


def _infer(package: Path):
    spec = importlib.util.spec_from_file_location("kraken_infer_s1", package / "infer.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def join_chunks(chunks: list[dict], out: Path) -> None:
    import soundfile as sf
    if out.exists() and sf.info(str(out)).frames == sum(c["frames"] for c in chunks):
        return
    with sf.SoundFile(str(out), "w", samplerate=fl.SR, channels=1, subtype="PCM_16", format="FLAC") as dst:
        for c in chunks:
            x, sr = sf.read(str(fl.AUDIO / c["file"]), dtype="int16", always_2d=True)
            if sr != fl.SR or x.shape[1] != 1:
                raise ValueError(f"{c['file']}: {sr} Hz, {x.shape[1]} channels")
            dst.write(x)


def roc_auc(pos: np.ndarray, neg: np.ndarray) -> float | None:
    if not len(pos) or not len(neg):
        return None
    allv = np.concatenate([pos, neg])
    order = allv.argsort(kind="mergesort")
    ranks = np.empty(len(allv))
    sorted_v = allv[order]
    i = 0
    while i < len(allv):  # average ranks for ties
        j = i
        while j + 1 < len(allv) and sorted_v[j + 1] == sorted_v[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def rates(scores: np.ndarray, labels: np.ndarray, thr: float) -> dict:
    v, q = scores[labels == "vessel"], scores[labels == "no_vessel"]
    tpr = float((v >= thr).mean()) if len(v) else None
    fpr = float((q >= thr).mean()) if len(q) else None
    return {"threshold": thr, "recall": tpr, "false_positive_rate": fpr,
            "balanced_accuracy": (tpr + 1 - fpr) / 2 if tpr is not None and fpr is not None else None}


def level_baseline(lab: np.ndarray) -> dict:
    """Diagnostic: ROC-AUC of plain window level (dBFS, 200 Hz-6 kHz band) for vessel vs no_vessel. The
    detector normalizes every window to -25 dBFS, so it cannot use level; this shows how much level alone
    separates the labels on this recording."""
    import soundfile as sf
    from scipy.signal import butter, sosfilt
    x, sr = sf.read(str(JOINED), dtype="float32")
    x = sosfilt(butter(4, [200, 6000], btype="band", fs=sr, output="sos"), x)
    step = int(fl.WINDOW_S * sr)
    n = len(lab)
    db = 10 * np.log10(np.mean(x[:n * step].reshape(n, step) ** 2, axis=1) + 1e-20)
    v, q = db[lab == "vessel"], db[lab == "no_vessel"]
    return {"band_hz": [200, 6000], "roc_auc": roc_auc(v, q),
            "median_dbfs": {"vessel": float(np.median(v)), "no_vessel": float(np.median(q))},
            "note": "same recording, no threshold chosen; context only"}


def main() -> int:
    import runs
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="1.1.0", help="stage 1 package version in kraken_package/")
    args = ap.parse_args()
    P = paths(args.version)
    PACKAGE, SCORES, OUT_JSON, OUT_WINDOWS = P["package"], P["scores"], P["json"], P["windows"]
    code_git = runs.envinfo.git_info(HERE)
    chunks = fl.chunk_index(fl.AUDIO)
    join_chunks(chunks, JOINED)
    start_utc = chunks[0]["start"].isoformat().replace("+00:00", "Z")
    infer = _infer(PACKAGE)
    summary = infer.run(PACKAGE, JOINED, SCORES, start_utc=start_utc)
    contract = infer.json.loads((PACKAGE / "contract.json").read_text(encoding="utf-8"))
    threshold = contract["decision"]["threshold"]
    rule, ev_rule = contract["alert_rule"], contract["event"]

    scored = list(csv.DictReader(SCORES.open(encoding="utf-8")))
    labelled = list(csv.DictReader((fl.LAKE / "windows.csv").open(encoding="utf-8")))
    if len(scored) != len(labelled):
        raise ValueError(f"{len(scored)} scored windows, {len(labelled)} labelled")
    rows = []
    for s, w in zip(scored, labelled):
        if s["start_utc"] != w["start_utc"]:
            raise ValueError(f"window grids differ: {s['start_utc']} vs {w['start_utc']}")
        rows.append({"start_utc": w["start_utc"], "start_local": w["start_local"], "label": w["label"],
                     "closest_distance": w["closest_distance"], "closest_m": w["closest_m"],
                     "score": s["score"], "above": s["above"], "alert": s["alert"], "event": s["event"]})
    with OUT_WINDOWS.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    lab = np.array([r["label"] for r in rows])
    sc = np.array([float(r["score"]) for r in rows])
    ev = np.array([int(r["event"]) for r in rows])
    dist = np.array([r["closest_distance"] for r in rows])
    vessel, quiet = lab == "vessel", lab == "no_vessel"

    per_window = rates(sc, lab, threshold)
    per_window["roc_auc"] = roc_auc(sc[vessel], sc[quiet])
    per_window["windows"] = {"vessel": int(vessel.sum()), "no_vessel": int(quiet.sum())}
    by_distance = {}
    for d, name in (("N", "near <100 m"), ("M", "medium 100-500 m"), ("F", "far >500 m"), ("", "no logged vessel")):
        m = vessel & (dist == d)
        by_distance[name] = {"windows": int(m.sum()),
                             "recall": float((sc[m] >= threshold).mean()) if m.any() else None,
                             "share_in_event": float((ev[m] > 0).mean()) if m.any() else None,
                             "median_score": float(np.median(sc[m])) if m.any() else None}

    in_event = {"vessel_windows_in_event": float((ev[vessel] > 0).mean()),
                "no_vessel_windows_in_event": float((ev[quiet] > 0).mean()),
                "excluded_windows_in_event": float((ev[lab == "excluded"] > 0).mean())}
    events = []
    for e in np.unique(ev[ev > 0]):
        idx = np.flatnonzero(ev == e)
        labs = lab[idx]
        events.append({"event": int(e), "start_local": rows[idx[0]]["start_local"],
                       "end_local": (datetime.strptime(rows[idx[-1]]["start_local"], "%H:%M:%S")
                                     + timedelta(seconds=fl.WINDOW_S)).strftime("%H:%M:%S"),
                       "windows": int(len(idx)), "opening_window_label": str(labs[0]),
                       "labels": {k: int((labs == k).sum()) for k in ("vessel", "no_vessel", "uncertain", "excluded")
                                  if (labs == k).any()}})
    false_events = [e for e in events if e["opening_window_label"] == "no_vessel"]

    # per boat pass (reviewed vessel stretches): the headline
    t_rows = [datetime.fromisoformat(r["start_utc"].replace("Z", "+00:00")) for r in rows]
    passes = pm.pass_windows(fl.load_segments(fl.LAKE / "segments.csv"), t_rows)
    per_pass = pm.evaluate(ev, lab, passes, t_rows)

    def events_at(thr: float, k: int, n: int) -> np.ndarray:
        return infer.track_events(sc, thr, k, n, thr if ev_rule["t_off"] == ev_rule["t_on"] else ev_rule["t_off"],
                                  ev_rule["m"], ev_rule["max_windows"])

    open_rules = []
    for k, n in OPEN_RULES:
        m = pm.evaluate(events_at(threshold, k, n), lab, passes, t_rows)
        open_rules.append({"k": k, "n": n, "earliest_alert_s": k * fl.WINDOW_S,
                           **{x: m[x] for x in ("per_pass_recall", "detected", "passes", "detected_already_open",
                                                "alert_delay_s", "false_events", "false_events_per_hour", "events")}})
    thr_table = []
    for t in DIAG_THRESHOLDS:
        m = pm.evaluate(events_at(t, rule["k"], rule["n"]), lab, passes, t_rows)
        thr_table.append({**rates(sc, lab, t), **{x: m[x] for x in ("per_pass_recall", "alert_delay_s",
                                                                    "false_events", "false_events_per_hour", "events")}})

    record = {
        "made_at": runs.now_iso(), "code_git": code_git, "purpose": __doc__.splitlines()[0],
        "package": {"stage1": PACKAGE.name, "threshold": threshold, "highpass": contract["input"].get("highpass"),
                    "alert_rule": f"{rule['k']} of {rule['n']}", "close_rule": f"m={ev_rule['m']} below t_off"},
        "recording": {"run": fl.AUDIO.parent.name, "first_sample_utc": start_utc, "seconds": summary["seconds"],
                      "windows": summary["windows"], "windows_above": summary["windows_above"], "events": summary["events"]},
        "labels": "results/field/lake11-22/windows.csv (from segments.csv; see field_labels.py)",
        "per_pass": per_pass,
        "per_window": per_window, "recall_by_closest_logged_distance": by_distance, "time_in_event": in_event,
        "events": {"count": len(events), "opened_in_no_vessel": len(false_events), "list": events},
        "open_rule_diagnostic": {"note": "same recording, package threshold; earliest_alert_s = k windows of sound "
                                         "before the node can open an event", "table": open_rules},
        "threshold_diagnostic": {"note": "same recording; not a basis for a new threshold on its own",
                                 "table": thr_table},
        "score_quantiles": {k: {q: float(np.quantile(sc[m], q / 100)) for q in (10, 25, 50, 75, 90)}
                            for k, m in (("vessel", vessel), ("no_vessel", quiet))},
        "level_baseline": level_baseline(lab),
        "reproduce": ".venv/Scripts/python.exe field_labels.py && .venv/Scripts/python.exe field_eval.py",
    }
    print(runs.save_json(OUT_JSON, record))
    print(f"{PACKAGE.name}  threshold {threshold:.4f}  rule {rule['k']} of {rule['n']}")
    print("  per pass: " + pm.line(per_pass))
    for p in per_pass["list"]:
        print(f"    {p['start_local']}-{p['end_local']} {p['windows']:4d} w  detected {p['detected']!s:5s} "
              f"{p['how'] or '':12s} delay {p['alert_delay_s']}")
    print(f"  per window: recall {per_window['recall']:.3f}  false positives {per_window['false_positive_rate']:.3f}  "
          f"ROC-AUC {per_window['roc_auc']:.3f}")
    print("  open rules at this threshold:")
    for r in open_rules:
        d = r["alert_delay_s"]
        print(f"    {r['k']} of {r['n']}: passes {r['detected']}/{r['passes']} (already open {r['detected_already_open']})  "
              f"delay median {d['median'] if d else '-'} max {d['max'] if d else '-'} s  false events {r['false_events']} "
              f"({r['false_events_per_hour']}/h)  events {r['events']}")
    print("  thresholds (4 of 5):")
    for r in thr_table:
        d = r["alert_delay_s"]
        print(f"    {r['threshold']:.4f}: passes {r['per_pass_recall']:.2f}  delay median {d['median'] if d else '-'} s  "
              f"false events {r['false_events']} ({r['false_events_per_hour']}/h)  window recall {r['recall']:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
