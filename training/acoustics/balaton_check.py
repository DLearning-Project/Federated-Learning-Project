"""Run the packaged KRAKEN stages on Lake Balaton recordings (Aquarian AS-1, 192 kHz): a first look on
the KRAKEN hydrophone type.

  .venv/Scripts/python.exe balaton_check.py   # -> results/balaton_stage_check.json

Balaton has no pass timestamps, only a description per file (data/balaton/metadata.csv), so this is
a rough per-file check, not a measured accuracy: how much of each file stage 1 holds an event open, and
what stage 2 answers for the events. Uses the stage 2 package's infer.py (it runs both stages).
"""
from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "balaton"
STAGE1 = HERE / "kraken_package" / "stage1-v1.1.0"
STAGE2 = HERE / "kraken_package" / "stage2-v1.1.0"
SKIP = {"00010.wav"}  # calibration tone


def _infer():
    spec = importlib.util.spec_from_file_location("kraken_infer_v11", STAGE2 / "infer.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main() -> int:
    import runs
    code_git = runs.envinfo.git_info(HERE)
    infer = _infer()
    meta = {r["File_name"]: r for r in csv.DictReader(open(DATA / "metadata.csv", encoding="utf-8-sig"), delimiter=";")}
    out_dir = HERE / "data" / "balaton_scores"
    out_dir.mkdir(exist_ok=True)
    files = []
    for wav in sorted(DATA.glob("*.wav")):
        if wav.name in SKIP:
            continue
        s = infer.run(STAGE1, wav, out_dir / (wav.stem + ".csv"), stage2=STAGE2)
        in_event = sum(e["windows"] for e in s["event_list"])
        files.append({"file": wav.name, "description": meta[wav.name]["Description"],
                      "minutes": s["seconds"] / 60, "windows": s["windows"], "windows_above": s["windows_above"],
                      "events": s["events"], "share_of_windows_in_event": in_event / s["windows"] if s["windows"] else None,
                      "event_list": s["event_list"]})
        print(f"{wav.name} {meta[wav.name]['Description'][:45]:45s} {s['seconds'] / 60:5.1f} min  "
              f"above {s['windows_above']}/{s['windows']}  events {s['events']}  in event {in_event}", flush=True)
    rec = {"made_at": runs.now_iso(), "code_git": code_git, "purpose": __doc__.splitlines()[0],
           "packages": {"stage1": "stage1-v1.1.0", "stage2": "stage2-v1.1.0"},
           "note": "no pass timestamps: descriptions only; 'soundscape' files may contain distant traffic",
           "files": files, "reproduce": ".venv/Scripts/python.exe balaton_check.py"}
    print(runs.save_json(HERE / "results" / "balaton_stage_check.json", rec))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
