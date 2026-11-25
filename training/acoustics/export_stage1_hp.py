"""Build kraken_package/stage1-v1.2.0 from stage1-v1.1.0: same network, a 20 Hz high-pass in front, lake threshold.

Why (TRAINING.md, 2026-11-24): AS-1 audio puts ~95% of its power below 20 Hz, which the network's RMS
scaling counts but its 50 Hz+ front end never sees (lowfreq_check.py); a 20 Hz high-pass lifted lake
ROC-AUC from 0.59 to 0.81 and left QiandaoEar22 validation unchanged (stage1_hpf_check.py). Fine-tuning
on the lake windows did not help (stage1_lake_adapt.py), so the weights stay as in 1.1.0.

  contract input.highpass   Butterworth order 4, 20 Hz, causal, at the recording rate, before resampling
  threshold (t_on = t_off)  0.85, by the per-pass rule with margin (decided with the project owner
                            2026-11-25): stage 1 is judged per boat pass; every reviewed pass of the lake
                            run 2026-11-22 must be caught with the threshold at least 0.05 below the
                            weakest pass's highest catching threshold ("all_passes_up_to", 0.902 on that
                            run), so a somewhat quieter boat is still caught. 0.90 (no margin) and 0.829
                            (70% of windows, the per-window rule) were built first and deleted
                            unreleased. Picked on the only lake recording, so not tested yet: the next
                            lake session tests it.

infer.py also carries the stage 2 recent-window answer (mean of an event's last 5 windows, --recent).

detector.onnx, detector_state_dict.pt and the golden files are copied unchanged (same SHA-256 as 1.1.0;
the ONNX metadata still says 1.1.0). infer.py is the current one from this folder. Checks: the package's
infer.run on the lake recording reproduces stage1_hpf_check's high-passed scores, and the golden output
still matches.

  .venv/Scripts/python.exe export_stage1_hp.py     # -> kraken_package/stage1-v1.2.0/, results/kraken_release/
"""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import shutil
import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np

import field_labels as fl
import pass_metrics as pm

HERE = Path(__file__).resolve().parent
SRC = HERE / "kraken_package" / "stage1-v1.1.0"
VERSION = "1.2.0"
DST = HERE / "kraken_package" / f"stage1-v{VERSION}"
LAKE = HERE / "data" / "field" / "lake11-22"
LABELS = HERE / "results" / "field" / "lake11-22" / "windows.csv"
RECORD = HERE / "results" / "kraken_release" / f"stage1-v{VERSION}.json"
HIGHPASS = {"type": "butterworth", "order": 4, "cutoff_hz": 20.0, "causal": True,
            "where": "on the recording at its own rate (48 kHz), before resampling",
            "streaming": "scipy.signal.sosfilt with the filter state carried from block to block (infer.highpass)",
            "response": "-3 dB at 20 Hz, -24 dB at 10 Hz, -48 dB at 5 Hz, ~0 dB from 50 Hz up"}
THRESHOLD = 0.85
MARGIN = 0.05
THRESHOLD_RULE = ("per-pass rule with margin: every reviewed boat pass of the lake run 2026-11-22 (AS-1, "
                  "high-passed, 4-of-5 open rule) caught, threshold at least 0.05 below the highest one that "
                  "still catches every pass")
COPY = ["detector.onnx", "detector_state_dict.pt", "golden_input.npy", "golden_output.npy"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_infer(path: Path):
    spec = importlib.util.spec_from_file_location(f"infer_{path.parent.name.replace('.', '_')}", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main() -> int:
    if DST.exists():
        raise FileExistsError(f"{DST} exists; packages are never overwritten")
    # threshold from the lake: high-passed scores of the packaged network (stage1_hpf_check.py output)
    scores = np.loadtxt(LAKE / "stage1_scores_hp20.csv", delimiter=",", skiprows=1)
    lab = np.array([r["label"] for r in csv.DictReader(open(LABELS, encoding="utf-8"))])
    if len(lab) != len(scores):
        raise ValueError("labels and scores differ in length")
    s = scores[:, 2]
    v, q = lab == "vessel", lab == "no_vessel"
    thr = THRESHOLD
    inf0 = load_infer(HERE / "infer.py")
    c0 = json.loads((SRC / "contract.json").read_text(encoding="utf-8"))
    rule, ev0 = c0["alert_rule"], c0["event"]
    t_rows = [datetime.fromisoformat(r["start_utc"].replace("Z", "+00:00"))
              for r in csv.DictReader(open(LABELS, encoding="utf-8"))]
    passes = pm.pass_windows(fl.load_segments(fl.LAKE / "segments.csv"), t_rows)

    def per_pass(t: float) -> dict:
        return pm.evaluate(inf0.track_events(s, t, rule["k"], rule["n"], t, ev0["m"], ev0["max_windows"]),
                           lab, passes, t_rows)

    grid = np.round(np.arange(0.80, 0.999, 0.001), 3)
    all_up_to = max(float(t) for t in grid if per_pass(float(t))["detected"] == len(passes))
    if thr > all_up_to - MARGIN + 1e-9 or per_pass(thr)["detected"] != len(passes):
        raise ValueError(f"{thr} breaks the rule: every pass is caught only up to {all_up_to}, margin {MARGIN}")
    at_thr = per_pass(thr)

    contract = json.loads((SRC / "contract.json").read_text(encoding="utf-8"))
    contract["version"] = VERSION
    contract["input"]["highpass"] = HIGHPASS
    contract["input"]["dependencies"] = "numpy, soundfile, soxr, onnxruntime, scipy (high-pass)"
    contract["decision"] = {
        "threshold": thr, "threshold_logit": float(np.log(thr / (1 - thr))),
        "rule": "above = probability >= threshold",
        "threshold_from": (THRESHOLD_RULE + f" (every pass caught up to {all_up_to:.3f}); "
                           "results/field/lake11-22/segments.csv. Not yet tested on audio it was not picked on."),
        "previous": {"version": "1.1.0", "threshold": contract["decision"]["threshold"],
                     "threshold_from": contract["decision"]["threshold_from"]},
    }
    contract["event"]["t_on"] = contract["event"]["t_off"] = thr
    contract["model"]["note"] = "detector.onnx unchanged from 1.1.0 (same SHA-256; its metadata says 1.1.0)"
    contract["stage2_answer"] = ("with --stage2, infer.py answers small / large craft from the mean of the event's "
                                 "last 5 windows (15 s), updated every window; the event says yes for an output "
                                 "if the answer was yes at any window (--recent 0: whole-event mean, as before)")
    contract["limitations"] = [
        "Network trained on QiandaoEar22 (DigitalHyd SR-1 hydrophone, Qiandao Lake), unchanged from 1.1.0.",
        "Threshold picked on one lake recording (Saguaro Lake 2026-11-22, AS-1); a second session is needed to "
        f"show it holds. On that run: {at_thr['detected']}/{at_thr['passes']} passes, {at_thr['false_events']} "
        f"event(s) opened in {at_thr['quiet_hours'] * 60:.1f} min of quiet (too little quiet to pin down a "
        "false-event rate).",
        "Alert timing: the 4-of-5 open rule needs at least 12 s of vessel sound before an event can open.",
        "The high-pass must run on the stream before resampling, as specified; without it AS-1 audio scores far lower.",
        "A tail shorter than one window at the end of a recording is not scored.",
    ]
    contract["evidence"] = {**contract["evidence"],
                            "lowfreq_check": "results/lowfreq_check.json",
                            "highpass_check": "results/stage1_hpf_check.json",
                            "lake_adaptation": "results/stage1_lake_adapt.json",
                            "lake_labels": "results/field/lake11-22/windows.csv"}

    DST.mkdir(parents=True)
    for name in COPY:
        shutil.copy2(SRC / name, DST / name)
    shutil.copy2(HERE / "infer.py", DST / "infer.py")
    (DST / "contract.json").write_text(json.dumps(contract, indent=2), encoding="utf-8")
    files = sorted(p.name for p in DST.iterdir() if p.is_file() and p.name != "SHA256SUMS")
    (DST / "SHA256SUMS").write_text("".join(f"{sha256_file(DST / n)}  {n}\n" for n in files), encoding="utf-8")

    # checks
    inf = load_infer(DST / "infer.py")
    c, session = inf.load(DST)
    gold = inf.score(session, c, np.load(DST / "golden_input.npy").astype(np.float32))
    gold_diff = float(np.max(np.abs(gold - np.load(DST / "golden_output.npy"))))
    with tempfile.TemporaryDirectory() as tmp:
        summary = inf.run(DST, LAKE / "joined_48k.flac", Path(tmp) / "s.csv")
        got = np.array([float(r["score"]) for r in csv.DictReader(open(Path(tmp) / "s.csv"))])
    lake_diff = float(np.max(np.abs(got - s)))
    if gold_diff > c["golden"]["tolerance"] or lake_diff > 1e-4:
        raise RuntimeError(f"check failed: golden {gold_diff}, lake {lake_diff}")
    record = {"package": str(DST.relative_to(HERE)), "version": VERSION, "from": "stage1-v1.1.0",
              "threshold": thr, "threshold_rule": THRESHOLD_RULE, "all_passes_up_to": all_up_to,
              "highpass": HIGHPASS,
              "on_the_lake_run_it_was_picked_on": {
                  "per_pass": {k: v_ for k, v_ in at_thr.items() if k != "list"},
                  "per_window": {"recall": float((s[v] >= thr).mean()),
                                 "false_positive_rate": float((s[q] >= thr).mean())},
                  "events": summary["events"]},
              "checks": {"golden_max_abs_diff": gold_diff, "lake_scores_vs_stage1_hpf_check_max_abs_diff": lake_diff},
              "sha256": {n: sha256_file(DST / n) for n in files},
              "reproduce": ".venv/Scripts/python.exe export_stage1_hp.py"}
    RECORD.parent.mkdir(parents=True, exist_ok=True)
    RECORD.write_text(json.dumps(record, indent=1), encoding="utf-8")
    print(json.dumps({k: record[k] for k in ("threshold", "all_passes_up_to", "on_the_lake_run_it_was_picked_on",
                                             "checks")}, indent=1))
    print(f"-> {DST}\n-> {RECORD}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
