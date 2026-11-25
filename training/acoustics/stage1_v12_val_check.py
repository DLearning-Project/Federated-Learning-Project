"""Release check for stage1-v1.2.0 on QiandaoEar22 validation: does the high-pass + 0.85 break training-like audio?

v1.2.0's threshold (0.85) was picked on the lake; QiandaoEar22 cannot say whether it suits the lake (none
of the AS-1 problems are in it), only whether the package now misbehaves on clean audio, e.g. many more
false events. Validation, not test: the test split was used for v1.1.0's evaluation. Same pass and
background grouping and event rule as v1.1.0's close-rule record (evaluate.close_rule_metrics).

  .venv/Scripts/python.exe stage1_v12_val_check.py   # -> results/kraken_release/stage1-v1.2.0_val_check.json
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np

import evaluate

HERE = Path(__file__).resolve().parent
RUN = HERE / "results" / "runs" / "20261113-005739_lr3e-5_ls0.1"
CACHE = HERE / "data" / "cache"
OUT = HERE / "results" / "kraken_release" / "stage1-v1.2.0_val_check.json"


def _infer(pkg: Path):
    spec = importlib.util.spec_from_file_location("inf_" + pkg.name.replace(".", "_"), pkg / "infer.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main() -> int:
    pkg = HERE / "kraken_package" / "stage1-v1.2.0"
    inf = _infer(pkg)
    c, sess = inf.load(pkg)
    rate = c["input"]["model_sample_rate"]
    table = evaluate._scores_with_manifest(RUN / "val_scores_fp32.csv", "val")
    waves = np.load(CACHE / "val_825fc972b6ec_waves.npy", mmap_mode="r")
    labels = np.load(CACHE / "val_825fc972b6ec_labels.npy")
    if len(waves) != len(table) or not (labels == table["label"].to_numpy()).all():
        raise ValueError("cache and score table are not in the same order")
    raw = np.ascontiguousarray(waves, np.float32)
    plain = inf.score(sess, c, raw)
    order_diff = float(np.max(np.abs(plain - table["score"].to_numpy())))
    if order_diff > 2e-3:
        raise ValueError(f"package scores differ from the run's validation scores by {order_diff}")
    # each validation clip is a separate 3 s window at 32 kHz: filter per clip from a steady start
    from scipy import signal
    sos = signal.butter(c["input"]["highpass"]["order"], c["input"]["highpass"]["cutoff_hz"], btype="highpass",
                        fs=rate, output="sos")
    hp = np.stack([signal.sosfilt(sos, w, zi=signal.sosfilt_zi(sos) * w[0])[0] for w in raw]).astype(np.float32)
    filtered = inf.score(sess, c, hp)
    ev = c["event"]
    out = {"purpose": __doc__.splitlines()[0], "split": "QiandaoEar22 validation", "windows": int(len(table)),
           "package_vs_run_scores_max_abs_diff": order_diff, "configs": {}}
    for name, scores, thr in (("v1.1.0: no filter, 0.9387", plain, 0.938748836517334),
                              ("high-pass, 0.9387", filtered, 0.938748836517334),
                              ("v1.2.0: high-pass, 0.85", filtered, c["decision"]["threshold"])):
        t = table.assign(score=scores)
        m = evaluate.close_rule_metrics(t, thr, 4, 5, thr, ev["m"], ev["max_windows"])
        vp = evaluate.vessel_passes(t, thr, 4, 5)
        v, q = t["label"] == 1, t["label"] == 0
        out["configs"][name] = {
            "passes_detected": f"{m['passes_detected']}/{m['passes']}", "passes_split": m["passes_split"],
            "false_events_per_hour": round(m["background"]["false_events_per_hour"], 2),
            "background_events": m["background"]["events"], "background_hours": round(m["background"]["hours"], 3),
            "minutes_open_per_hour_of_background": round(m["background"]["minutes_open_per_hour"], 2),
            "seconds_to_alert": vp["seconds_to_alert"],
            "window_recall": round(float((t.loc[v, "score"] >= thr).mean()), 4),
            "window_false_positive_rate": round(float((t.loc[q, "score"] >= thr).mean()), 4)}
        r = out["configs"][name]
        print(f"{name:28s} passes {r['passes_detected']}  false events {r['background_events']} "
              f"({r['false_events_per_hour']}/h)  open {r['minutes_open_per_hour_of_background']} min/h  "
              f"alert median {vp['seconds_to_alert']['median']} s  window recall {r['window_recall']} FP {r['window_false_positive_rate']}")
    out["reproduce"] = ".venv/Scripts/python.exe stage1_v12_val_check.py"
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"-> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
