"""Stage 1 (kraken_package/stage1-v1.1.0) on the labelled Saguaro Lake run, 2026-11-22: first measurement on AS-1 audio.

  .venv/Scripts/python.exe field_eval.py   # -> results/field/lake11-22/stage1_eval.json, stage1_windows.csv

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

import csv
import importlib.util
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

import field_labels as fl

HERE = Path(__file__).resolve().parent
PACKAGE = HERE / "kraken_package" / "stage1-v1.1.0"
JOINED = HERE / "data" / "field" / "lake11-22" / "joined_48k.flac"
OUT_JSON = fl.LAKE / "stage1_eval.json"
OUT_WINDOWS = fl.LAKE / "stage1_windows.csv"
SCORES = HERE / "data" / "field" / "lake11-22" / "stage1_scores.csv"
DIAG_THRESHOLDS = (0.5, 0.7, 0.8, 0.9, 0.9387, 0.97, 0.99)


def _infer():
    spec = importlib.util.spec_from_file_location("kraken_infer_s1", PACKAGE / "infer.py")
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
    code_git = runs.envinfo.git_info(HERE)
    chunks = fl.chunk_index(fl.AUDIO)
    join_chunks(chunks, JOINED)
    start_utc = chunks[0]["start"].isoformat().replace("+00:00", "Z")
    infer = _infer()
    summary = infer.run(PACKAGE, JOINED, SCORES, start_utc=start_utc)
    threshold = infer.json.loads((PACKAGE / "contract.json").read_text(encoding="utf-8"))["decision"]["threshold"]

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

    # reviewed vessel stretches: detected if an event covers any of its scored windows
    segments = fl.load_segments(fl.LAKE / "segments.csv")
    stretches = []
    t_rows = [datetime.fromisoformat(r["start_utc"].replace("Z", "+00:00")) for r in rows]
    for s in segments:
        if s["label"] != "vessel":
            continue
        idx = [i for i, t in enumerate(t_rows) if s["start"] <= t and t + timedelta(seconds=fl.WINDOW_S) <= s["end"]]
        hit = [i for i in idx if ev[i] > 0]
        stretches.append({"start_local": s["start"].strftime("%H:%M:%S"), "end_local": s["end"].strftime("%H:%M:%S"),
                          "basis": s["basis"], "windows": len(idx), "detected": bool(hit),
                          "share_in_event": len(hit) / len(idx) if idx else None,
                          "first_event_window_after_s": (t_rows[hit[0]] - s["start"]).total_seconds() if hit else None})

    record = {
        "made_at": runs.now_iso(), "code_git": code_git, "purpose": __doc__.splitlines()[0],
        "package": {"stage1": "stage1-v1.1.0", "threshold": threshold, "alert_rule": "4 of 5", "close_rule": "m=4 below t_off"},
        "recording": {"run": fl.AUDIO.parent.name, "first_sample_utc": start_utc, "seconds": summary["seconds"],
                      "windows": summary["windows"], "windows_above": summary["windows_above"], "events": summary["events"]},
        "labels": "results/field/lake11-22/windows.csv (from segments.csv; see field_labels.py)",
        "per_window": per_window, "recall_by_closest_logged_distance": by_distance, "time_in_event": in_event,
        "per_vessel_stretch": {"detected": sum(s["detected"] for s in stretches), "stretches": len(stretches),
                               "list": stretches},
        "events": {"count": len(events), "opened_in_no_vessel": len(false_events), "list": events},
        "threshold_diagnostic": {"note": "same recording; not a basis for a new threshold on its own",
                                 "table": [rates(sc, lab, t) for t in DIAG_THRESHOLDS]},
        "score_quantiles": {k: {q: float(np.quantile(sc[m], q / 100)) for q in (10, 25, 50, 75, 90)}
                            for k, m in (("vessel", vessel), ("no_vessel", quiet))},
        "level_baseline": level_baseline(lab),
        "reproduce": ".venv/Scripts/python.exe field_labels.py && .venv/Scripts/python.exe field_eval.py",
    }
    print(runs.save_json(OUT_JSON, record))
    show = {k: record[k] for k in ("recording", "per_window", "recall_by_closest_logged_distance", "time_in_event")}
    show["stretches_detected"] = f"{record['per_vessel_stretch']['detected']}/{len(stretches)}"
    show["events"] = {"count": len(events), "opened_in_no_vessel": len(false_events)}
    print(infer.json.dumps(show, indent=1))
    for s in stretches:
        print(f"  {s['start_local']}-{s['end_local']} {s['windows']:4d} w  in event {s['share_in_event'] or 0:5.0%}  "
              f"first after {s['first_event_window_after_s']}  {s['basis'][:50]}")
    for e in events:
        print(f"  event {e['event']:3d} {e['start_local']}-{e['end_local']} {e['windows']:4d} w  open on {e['opening_window_label']:9s} {e['labels']}")
    for r in record["threshold_diagnostic"]["table"]:
        print(f"  thr {r['threshold']:.4f}  recall {r['recall']:.3f}  FPR {r['false_positive_rate']:.3f}  BA {r['balanced_accuracy']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
