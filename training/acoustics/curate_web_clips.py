"""Pick a curated set of TEST-split windows for the web app's spectrogram cards.

Every window comes from the test split, so none was used for training or model
selection. Each carries the score every exported model gave it in its one-time
test evaluation (test_scores.csv), so the page can show what the models said.

  .venv/Scripts/python.exe curate_web_clips.py      # writes backend/app/data/acoustics_clips.json

Groups (deterministic: seeded, one window per recording where possible):
  single vessels by type and distance, large vessels heard with others,
  far-and-weak only, crowded scenes, background noise, and the windows the
  centralized model got wrong (missed vessels, false alarms).
Run bundle_web_clips.py afterwards: it copies each window's exact 3 s of audio into
backend/app/data/acoustics_clips/ (committed), which the backend prefers over the
full dataset folder (training/acoustics/data/qiandaoear22_full).
"""
from __future__ import annotations

import json
import random
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

import export_web

HERE = Path(__file__).resolve().parent
OUT = HERE.parent.parent / "backend" / "app" / "data" / "acoustics_clips.json"
SEED = 20261205
DIST = {"N": "near", "M": "medium", "F": "far"}
AUD = {"S": "strong", "M": "middle", "W": "weak"}


def parse_sources(text: str) -> list[dict]:
    out = []
    for part in (text or "").split("&"):
        bits = part.split(":")
        if not bits or not bits[0]:
            continue
        out.append({"name": bits[0], "distance": DIST.get(bits[1] if len(bits) > 1 else "", ""),
                    "audibility": AUD.get(bits[2] if len(bits) > 2 else "", "")})
    return out


def describe(sources: list[dict]) -> str:
    parts = []
    for s in sources:
        extra = ", ".join(x for x in (s["distance"], s["audibility"]) if x)
        parts.append(f"{s['name']} ({extra})" if extra else s["name"])
    return " + ".join(parts)


def load_scores(root: Path) -> tuple[list[dict], pd.DataFrame]:
    """Test scores of every exported run, one column per run, keyed by (clip_id, offset_s)."""
    runs, table = [], None
    for spec in export_web.EXPERIMENTS:
        run_dir = export_web._find_run(root / "results" / "runs", spec)
        if run_dir is None or not (run_dir / "test_scores.csv").exists():
            continue
        ev = json.loads((run_dir / "test_evaluation.json").read_text(encoding="utf-8"))
        s = pd.read_csv(run_dir / "test_scores.csv", dtype={"offset_s": str})[["clip_id", "offset_s", "score"]]
        s = s.rename(columns={"score": spec["id"]})
        table = s if table is None else table.merge(s, on=["clip_id", "offset_s"], validate="one_to_one")
        runs.append({"id": spec["id"], "label": spec["label"], "threshold": float(ev["threshold"])})
    return runs, table


def curate(root: Path) -> dict:
    rng = random.Random(SEED)
    man = pd.read_csv(root / "splits" / "split_manifest.csv", dtype={"recording": str, "offset_s": str})
    test = man[man["split"] == "test"].copy()
    runs, scores = load_scores(root)
    test = test.merge(scores, on=["clip_id", "offset_s"], how="left", validate="one_to_one")
    test["src"] = test["sources"].fillna("").map(parse_sources)
    test["names"] = test["src"].map(lambda s: sorted({x["name"] for x in s}))
    central = next(r for r in runs if r["id"] == "centralized")
    test["central_vessel"] = test["centralized"] >= central["threshold"]
    used: set[tuple[str, str]] = set()

    def pick(df: pd.DataFrame, n: int, group: str, note: str) -> list[dict]:
        df = df[[(c, o) not in used for c, o in zip(df["clip_id"], df["offset_s"])]]
        rows, seen_rec = [], set()
        order = list(df.index)
        rng.shuffle(order)
        for i in order:  # one window per recording first
            r = df.loc[i]
            if r["recording"] in seen_rec:
                continue
            rows.append(r)
            seen_rec.add(r["recording"])
            if len(rows) == n:
                break
        for i in order:  # then fill from other windows when recordings run out
            if len(rows) >= n:
                break
            r = df.loc[i]
            if not any(r["clip_id"] == q["clip_id"] and r["offset_s"] == q["offset_s"] for q in rows):
                rows.append(r)
        out = []
        for r in rows:
            used.add((r["clip_id"], r["offset_s"]))
            out.append((group, note, r))
        return out

    ves = test[test["label"] == 1]
    single = ves[(ves["multi"] == "S") & (ves["src"].map(len) == 1)]

    def single_of(name, dist):
        return single[single["src"].map(lambda s: s[0]["name"] == name and s[0]["distance"] == dist)]

    picks = []
    picks += pick(single_of("SpeedBoat", "near"), 3, "One vessel: speedboat", "a single speedboat, close and loud")
    picks += pick(single_of("SpeedBoat", "medium"), 2, "One vessel: speedboat", "a single speedboat at medium range")
    picks += pick(single_of("FishBoat", "medium"), 3, "One vessel: fishing boat", "a single fishing boat")
    for dist in ("near", "medium", "far"):
        picks += pick(single_of("No7", dist), 1, "One vessel: boat 'No7'", f"the boat labeled No7, {dist}")
    # Named vessels in the test split (cargo ships and others appear only in training days).
    for name, label, n in (("QianDao", "QianDao ferry", 3), ("KaiYuan", "KaiYuan", 3), ("MotorBoat", "motorboat", 2),
                           ("PoliceBoat", "police boat", 2)):
        has = ves[ves["names"].map(lambda ns: name in ns)]
        if len(has):
            picks += pick(has, n, "Named vessels, heard with others", f"includes the {label}")
    for name, label in (("UUV", "an underwater vehicle"), ("ArtificialSignals", "artificial signals"), ("Helicopter", "a helicopter")):
        has = ves[ves["names"].map(lambda ns: name in ns)]
        if len(has):
            picks += pick(has, 1, "Vessels with other sounds mixed in", f"a vessel plus {label}")
    picks += pick(ves[ves["all_far_weak"].astype(str) == "True"], 4, "Far and weak only", "every vessel in it is far away and weak")
    picks += pick(ves[ves["src"].map(len) >= 4], 3, "Crowded: four or more sources", "four or more sound sources at once")
    noise = test[test["label"] == 0]
    for rec in sorted(noise["recording"].unique()):  # one window per background file, from its middle
        w = noise[noise["recording"] == rec]
        mid = w.iloc[len(w) // 2: len(w) // 2 + 1]
        picks += pick(mid, 1, "Background noise, no vessel", "a 3 s window of a background file")
    picks += pick(ves[~ves["central_vessel"]], 4, "Hard cases: the centralized model got these wrong",
                  "a vessel window the centralized model missed")
    picks += pick(noise[noise["central_vessel"]], 3, "Hard cases: the centralized model got these wrong",
                  "a background window the centralized model flagged as a vessel")

    clips = []
    for k, (group, note, r) in enumerate(picks, start=1):
        vessel = int(r["label"]) == 1
        clips.append({
            "id": f"test-{k:02d}",
            "file": r["clip_id"],
            "offset_s": float(r["offset_s"]),
            "group": group,
            "label": describe(r["src"]) if vessel else f"Background {r['recording'].split('/')[-1]}, {float(r['offset_s']):.0f}–{float(r['offset_s']) + 3:.0f} s",
            "note": note,
            "is_vessel": vessel,
            "recording_id": r["recording"],
            "closest_distance": DIST.get(r["closest_distance"], None) if vessel else None,
            "scores": [{"run": run["id"], "score": float(r[run["id"]])} for run in runs],
        })
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": "training/acoustics/curate_web_clips.py",
        "split": "test",
        "description": "Windows from the test split only: none was used for training or for choosing a model.",
        "data_dir_hint": "training/acoustics/data/qiandaoear22_full",
        "runs": runs,
        "clips": clips,
    }


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default=str(HERE))
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    data = curate(Path(a.root))
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, indent=1, ensure_ascii=False)
        f.write("\n")
    groups = pd.Series([c["group"] for c in data["clips"]]).value_counts(sort=False)
    print(f"{len(data['clips'])} clips -> {a.out}")
    print(groups.to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
