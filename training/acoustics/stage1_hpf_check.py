"""Stage 1 with and without a 20 Hz high-pass in front of the model.

lowfreq_check.py found that AS-1 recordings put ~95% of each window's power below 20 Hz, which the
model's RMS scaling counts but its 50 Hz+ front end never sees, so the in-band level reaches the model
~13 dB lower than in training. This scores the packaged stage 1 (v1.1.0, unchanged weights, threshold
and event rule) on the same audio with and without a high-pass:

  A. QiandaoEar22 validation (labelled, 2,139 windows): does the filter hurt on training-like data?
  B. Lake Balaton, AS-1 (one description per file, no pass times): windows above, events per file.
  C. Our lake 2026-11-22 (joined official run), scored against the reviewed labels in
     results/field/lake11-22/windows.csv (field_labels.py; vessel / no_vessel windows only): recall,
     false alarm rate and ROC-AUC, recall by logged distance, and a fair threshold test: the threshold
     that catches 70% of vessel windows is picked on one part of the run (before or after the handling
     break) and measured on the other.

Filter: 4th-order Butterworth high-pass, 20 Hz, causal (scipy sosfilt), run over the whole recording at
its own rate before resampling, as a node would run it on the stream. QiandaoEar22 validation is cached
as separate 3 s clips at 32 kHz, so there it runs per clip from a steady-state start.

  .venv/Scripts/python.exe stage1_hpf_check.py     # -> results/stage1_hpf_check.json
"""
from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
STAGE1 = HERE / "kraken_package" / "stage1-v1.1.0"
CACHE = HERE / "data" / "cache"
BALATON = HERE / "data" / "balaton"
LAKE = HERE / "data" / "field" / "lake11-22"
OUT = HERE / "results" / "stage1_hpf_check.json"
LABELS_CSV = HERE / "results" / "field" / "lake11-22" / "windows.csv"
CUTOFF_HZ, ORDER = 20.0, 4
BREAK_S = 1224.0  # handling break (hydrophone out 23:18-23:32 UTC): splits the run into two parts


def _infer():
    spec = importlib.util.spec_from_file_location("kraken_infer_s1", STAGE1 / "infer.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


INFER = _infer()
CONTRACT, SESSION = INFER.load(STAGE1)
RATE = CONTRACT["input"]["model_sample_rate"]
SIZE, HOP = CONTRACT["input"]["window_samples"], CONTRACT["input"]["hop_samples"]
EV = CONTRACT["event"]
T_ON = EV["t_on"]


def highpass(x: np.ndarray, sr: int, steady_start: bool = False) -> np.ndarray:
    from scipy import signal
    sos = signal.butter(ORDER, CUTOFF_HZ, btype="highpass", fs=sr, output="sos")
    zi = signal.sosfilt_zi(sos) * x[0] if steady_start else np.zeros((sos.shape[0], 2))
    y = np.empty(len(x), np.float32)
    block = 1 << 22  # filter in blocks, carrying the state: same output, flat memory on long files
    for i in range(0, len(x), block):
        y[i:i + block], zi = signal.sosfilt(sos, x[i:i + block], zi=zi)
    return y


def stream_scores(x: np.ndarray, sr: int) -> np.ndarray:
    wins = INFER.windows(INFER.to_model_rate(x, sr, RATE), SIZE, HOP)
    return INFER.score(SESSION, CONTRACT, np.ascontiguousarray(wins, np.float32))


def events(scores: np.ndarray) -> np.ndarray:
    return INFER.track_events(scores, EV["t_on"], CONTRACT["alert_rule"]["k"], CONTRACT["alert_rule"]["n"],
                              EV["t_off"], EV["m"], EV["max_windows"])


def summary(scores: np.ndarray) -> dict:
    ev = events(scores)
    return {"windows": int(len(scores)), "median_score": round(float(np.median(scores)), 4),
            "windows_above": int((scores >= T_ON).sum()), "share_above": round(float((scores >= T_ON).mean()), 4),
            "events": int(ev.max()), "share_in_event": round(float((ev > 0).mean()), 4)}


def part_a() -> dict:
    from sklearn.metrics import roc_auc_score
    waves = np.load(CACHE / "val_825fc972b6ec_waves.npy", mmap_mode="r")
    y = np.load(CACHE / "val_825fc972b6ec_labels.npy").astype(int)
    out = {}
    for name, fn in (("none", lambda w: w), ("hp20", lambda w: highpass(w, RATE, steady_start=True))):
        x = np.stack([fn(np.asarray(w, np.float32)) for w in waves]).astype(np.float32)
        s = INFER.score(SESSION, CONTRACT, x)
        pred = s >= T_ON
        rec_v, rec_n = float(pred[y == 1].mean()), float((~pred[y == 0]).mean())
        out[name] = {"roc_auc": round(float(roc_auc_score(y, s)), 4), "vessel_recall": round(rec_v, 4),
                     "no_vessel_recall": round(rec_n, 4), "balanced_accuracy": round((rec_v + rec_n) / 2, 4)}
        print(f"A  QiandaoEar22 val  {name:5s} {out[name]}", flush=True)
    return {"windows": int(len(y)), "vessel": int(y.sum()), **out}


def part_b() -> list[dict]:
    meta = {r["File_name"]: r["Description"] for r in
            csv.DictReader(open(BALATON / "metadata.csv", encoding="utf-8-sig"), delimiter=";")}
    rows = []
    for wav in sorted(BALATON.glob("*.wav")):
        if wav.name == "00010.wav":  # calibration tone
            continue
        x, sr = INFER.read_channel(wav, 0)
        base, hp = stream_scores(x, sr), stream_scores(highpass(x, sr), sr)
        row = {"file": wav.name, "description": meta.get(wav.name, ""), "none": summary(base), "hp20": summary(hp)}
        rows.append(row)
        print(f"B  {wav.name} {row['description'][:40]:40s} above {row['none']['share_above']:.2f} -> "
              f"{row['hp20']['share_above']:.2f}   events {row['none']['events']} -> {row['hp20']['events']}", flush=True)
    return rows


def part_c() -> dict:
    x, sr = INFER.read_channel(LAKE / "joined_48k.flac", 0)
    base, hp = stream_scores(x, sr), stream_scores(highpass(x, sr), sr)
    # baseline must reproduce the scores already made from this file with the same package
    saved = np.array([float(r["score"]) for r in csv.DictReader(open(LAKE / "stage1_scores.csv"))])
    repro = float(np.max(np.abs(saved - base))) if len(saved) == len(base) else None
    from sklearn.metrics import roc_auc_score
    start_s = np.arange(len(base)) * HOP / RATE
    labels = list(csv.DictReader(open(LABELS_CSV)))
    if len(labels) != len(base):
        raise ValueError(f"{LABELS_CSV}: {len(labels)} windows, scores have {len(base)}")
    lab = np.array([r["label"] for r in labels])
    dist = np.array([r["closest_distance"] for r in labels])
    v, q = lab == "vessel", lab == "no_vessel"
    part = np.where(start_s < BREAK_S, "before", "after")
    out = {"baseline_reproduces_saved_max_abs_diff": repro, "labels": str(LABELS_CSV.relative_to(HERE)),
           "windows": {k: int((lab == k).sum()) for k in ("vessel", "no_vessel", "uncertain", "excluded")},
           "parts": {p: {"vessel": int((v & (part == p)).sum()), "no_vessel": int((q & (part == p)).sum())}
                     for p in ("before", "after")}}
    for name, s in (("none", base), ("hp20", hp)):
        rec, fpr = float((s[v] >= T_ON).mean()), float((s[q] >= T_ON).mean())
        res = {"events_whole_run": int(events(s).max()), "recall": round(rec, 4), "false_alarm_rate": round(fpr, 4),
               "balanced_accuracy": round((rec + 1 - fpr) / 2, 4),
               "roc_auc": round(float(roc_auc_score(v[v | q].astype(int), s[v | q])), 4),
               "recall_by_distance": {d: {"windows": int((v & (dist == d)).sum()),
                                          "recall": round(float((s[v & (dist == d)] >= T_ON).mean()), 4)}
                                      for d in ("N", "M", "F") if (v & (dist == d)).any()}}
        # fair threshold test: pick on one part, measure on the other
        res["threshold_70pct_recall"] = {}
        for pick, test in (("before", "after"), ("after", "before")):
            t = float(np.quantile(s[v & (part == pick)], 0.30))
            vt, qt = v & (part == test), q & (part == test)
            res["threshold_70pct_recall"][f"picked_{pick}_tested_{test}"] = {
                "threshold": round(t, 4), "recall": round(float((s[vt] >= t).mean()), 4),
                "false_alarm_rate": round(float((s[qt] >= t).mean()), 4)}
        out[name] = res
        print(f"C  lake 11-22 {name:5s} {res}", flush=True)
    np.savetxt(HERE / "data" / "field" / "lake11-22" / "stage1_scores_hp20.csv",
               np.column_stack([start_s, base, hp]), delimiter=",", header="start_s,score_none,score_hp20",
               comments="", fmt="%.3f,%.6f,%.6f")
    return out


def main() -> int:
    rec = {"purpose": __doc__.splitlines()[0], "package": "stage1-v1.1.0",
           "filter": f"Butterworth order {ORDER} high-pass {CUTOFF_HZ} Hz, causal sosfilt, before resampling",
           "threshold": T_ON, "A_qiandaoear22_val": part_a(), "B_balaton": part_b(), "C_lake_11_22": part_c(),
           "reproduce": ".venv/Scripts/python.exe stage1_hpf_check.py"}
    OUT.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    print(f"-> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
