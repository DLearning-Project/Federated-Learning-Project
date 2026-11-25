"""Run the packaged KRAKEN stages on Lake Balaton recordings (Aquarian AS-1, 192 kHz): a first look on
the KRAKEN hydrophone type.

  .venv/Scripts/python.exe balaton_check.py                    # stage1-v1.1.0 -> results/balaton_stage_check.json
  .venv/Scripts/python.exe balaton_check.py --stage1 1.2.0     # -> results/balaton_stage_check_v1.2.0.json

From stage1-v1.2.0 on (its infer.py has the 20 Hz high-pass and the recent-window stage 2 answer), each
event also gets stage 2's answer both ways: whole-event mean and mean of the last 5 windows (any yes).

Balaton has no pass timestamps, only a description per file (data/balaton/metadata.csv), so this is
a rough per-file check, not a measured accuracy: how much of each file stage 1 holds an event open, and
what stage 2 answers for the events. Uses the stage 2 package's infer.py (it runs both stages).
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "balaton"
STAGE2 = HERE / "kraken_package" / "stage2-v1.1.0"
SKIP = {"00010.wav"}  # calibration tone


def _infer(folder: Path):
    spec = importlib.util.spec_from_file_location(f"kraken_infer_{folder.name.replace('.', '_')}", folder / "infer.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main() -> int:
    import numpy as np

    import runs
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage1", default="1.1.0", help="stage 1 package version")
    args = ap.parse_args()
    STAGE1 = HERE / "kraken_package" / f"stage1-v{args.stage1}"
    new = args.stage1 != "1.1.0"
    code_git = runs.envinfo.git_info(HERE)
    infer = _infer(STAGE1 if new else STAGE2)
    meta = {r["File_name"]: r for r in csv.DictReader(open(DATA / "metadata.csv", encoding="utf-8-sig"), delimiter=";")}
    out_dir = HERE / "data" / ("balaton_scores" if not new else f"balaton_scores_v{args.stage1}")
    out_dir.mkdir(exist_ok=True)
    files = []
    for wav in sorted(DATA.glob("*.wav")):
        if wav.name in SKIP:
            continue
        csv_path = out_dir / (wav.stem + ".csv")
        s = infer.run(STAGE1, wav, csv_path, stage2=STAGE2)
        in_event = sum(e["windows"] for e in s["event_list"])
        if new:  # the same events answered by the whole-event mean, for comparison
            rows = list(csv.DictReader(open(csv_path, encoding="utf-8")))
            ev = np.array([int(r["event"]) for r in rows])
            pr = np.array([[float(r[f"score_{n}"]) if r[f"score_{n}"] else np.nan for n in ("small_craft", "large_craft")]
                           for r in rows])
            _, yes0 = infer.classify_events(ev, pr, np.array([0.5, 0.5]), recent=0)
            for e in s["event_list"]:
                last = np.flatnonzero(ev == e["event"])[-1]
                e["whole_event_mean_answer"] = {"small_craft": int(yes0[last, 0]), "large_craft": int(yes0[last, 1])}
        files.append({"file": wav.name, "description": meta[wav.name]["Description"],
                      "minutes": s["seconds"] / 60, "windows": s["windows"], "windows_above": s["windows_above"],
                      "events": s["events"], "share_of_windows_in_event": in_event / s["windows"] if s["windows"] else None,
                      "event_list": s["event_list"]})
        print(f"{wav.name} {meta[wav.name]['Description'][:45]:45s} {s['seconds'] / 60:5.1f} min  "
              f"above {s['windows_above']}/{s['windows']}  events {s['events']}  in event {in_event}", flush=True)
        if new:
            for e in s["event_list"]:
                w0 = e["whole_event_mean_answer"]
                print(f"    event {e['event']:3d} {e['start_s'] / 60:6.1f} min {e['windows']:4d} w  whole-event "
                      f"S{w0['small_craft']} L{w0['large_craft']}  recent-5 S{e['small_craft']} L{e['large_craft']} "
                      f"(share yes S {e['share_yes_small_craft']:.2f} L {e['share_yes_large_craft']:.2f}, "
                      f"{len(e['answer_changes'])} answer(s))", flush=True)
    rec = {"made_at": runs.now_iso(), "code_git": code_git, "purpose": __doc__.splitlines()[0],
           "packages": {"stage1": STAGE1.name, "stage2": "stage2-v1.1.0"},
           "stage2_answer": s.get("stage2_answer") if files else None,
           "note": "no pass timestamps: descriptions only; 'soundscape' files may contain distant traffic",
           "files": files,
           "reproduce": ".venv/Scripts/python.exe balaton_check.py" + (f" --stage1 {args.stage1}" if new else "")}
    name = "balaton_stage_check.json" if not new else f"balaton_stage_check_v{args.stage1}.json"
    print(runs.save_json(HERE / "results" / name, rec))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
