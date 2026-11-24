"""Labelled 3-second windows for the KRAKEN lake test (Saguaro Lake, 2026-11-22).

  .venv/Scripts/python.exe field_labels.py   # -> results/field/lake11-22/windows.csv, labels_summary.json

Inputs:
- results/field/lake11-22/segments.csv: vessel / no_vessel / uncertain / excluded stretches, reviewed by
  eye on spectrograms against the field log (the audio decides presence; see the rules in its header).
- results/field/lake11-22/fieldlog.json: snapshot of the Hydrophone Field Log (types, distance tracks).
- data/field/lake11-22/sessions/20261122T225734Z_nessie/audio: the Pi's 1-minute FLAC chunks, named
  <first sample index>_<UTC start>.flac, 48 kHz. The Pi clock was chrony-synced (offset under 12 ms), so
  log times (phone, network time) map to the audio directly.

Windows are 3 s, back to back from the run's first sample. A window takes its segment's label only when it
lies inside the segment and at least EDGE_S from a vessel / no_vessel segment's ends; otherwise it is
"uncertain". Only vessel and no_vessel windows are scored.

Distance: for each logged vessel the most recent distance entry at the window's centre; a typed exact
distance overrides the Near/Medium/Far button (near < 100 m, medium 100-500 m, far > 500 m; feet converted).
The window reports the nearest of the logged vessels active then.
"""
from __future__ import annotations

import csv
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import soundfile as sf

HERE = Path(__file__).resolve().parent
LAKE = HERE / "results" / "field" / "lake11-22"
AUDIO = HERE / "data" / "field" / "lake11-22" / "sessions" / "20261122T225734Z_nessie" / "audio"
LOCAL = timezone(timedelta(hours=-7))
DAY = "2026-11-22"
SR = 48000
WINDOW_S = 3.0
EDGE_S = 1.5
SCORED = ("vessel", "no_vessel")
NEAR_M, FAR_M = 100.0, 500.0
RANK = {"N": 0, "M": 1, "F": 2}


def parse_utc(iso: str | None) -> datetime | None:
    return datetime.fromisoformat(iso.replace("Z", "+00:00")) if iso else None


def load_segments(path: Path) -> list[dict]:
    lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln and not ln.startswith("#")]
    out = []
    for row in csv.DictReader(lines):
        start = datetime.fromisoformat(f"{DAY}T{row['start_local']}").replace(tzinfo=LOCAL)
        end = datetime.fromisoformat(f"{DAY}T{row['end_local']}").replace(tzinfo=LOCAL)
        if end <= start:
            raise ValueError(f"segment ends before it starts: {row}")
        out.append({"start": start, "end": end, "label": row["label"], "basis": row["basis"]})
    out.sort(key=lambda s: s["start"])
    for a, b in zip(out, out[1:]):
        if b["start"] < a["end"]:
            raise ValueError(f"segments overlap: {a['start']:%H:%M:%S} and {b['start']:%H:%M:%S}")
    return out


def distance_category(point: dict) -> tuple[str, float | None]:
    """(N|M|F, metres or None) for one distance entry; a typed value overrides the button."""
    value = str(point.get("value") or "").strip()
    if value:
        try:
            metres = float(value) * (0.3048 if point.get("unit") == "ft" else 1.0)
        except ValueError:
            metres = None
        if metres is not None:
            cat = "N" if metres < NEAR_M else "M" if metres <= FAR_M else "F"
            return cat, metres
    return point.get("d") or "", None


def vessel_spans(events: list[dict]) -> list[dict]:
    """Logged vessels with an active span: start to Gone, or to the last distance entry when Gone is missing."""
    spans = []
    for e in events:
        if e.get("kind") != "vessel":
            continue
        start = parse_utc(e["start"])
        track = sorted(e.get("track") or [], key=lambda p: p["t"])
        end = parse_utc(e.get("end")) or (parse_utc(track[-1]["t"]) if track else start)
        spans.append({"label": e.get("label") or "Unknown", "start": start, "end": max(end, start),
                      "track": [(parse_utc(p["t"]), *distance_category(p)) for p in track]})
    return spans


def chunk_index(audio_dir: Path) -> list[dict]:
    chunks = []
    for f in sorted(audio_dir.glob("*.flac")):
        first, stamp = f.stem.split("_", 1)
        chunks.append({"file": f.name, "first": int(first), "frames": sf.info(str(f)).frames,
                       "start": datetime.strptime(stamp, "%Y%m%dT%H%M%S.%fZ").replace(tzinfo=timezone.utc)})
    for a, b in zip(chunks, chunks[1:]):
        if a["first"] + a["frames"] != b["first"]:
            raise ValueError(f"gap or overlap between {a['file']} and {b['file']}")
    return chunks


def label_window(t0: datetime, t1: datetime, segments: list[dict]) -> tuple[str, str]:
    for s in segments:
        if s["start"] <= t0 and t1 <= s["end"]:
            edge = timedelta(seconds=EDGE_S) if s["label"] in SCORED else timedelta(0)
            if t0 - s["start"] >= edge and s["end"] - t1 >= edge:
                return s["label"], s["basis"]
            return "uncertain", "within 1.5 s of a segment edge"
        if s["label"] == "excluded" and s["start"] < t1 and t0 < s["end"]:
            return "excluded", s["basis"]
    return "uncertain", "crosses a segment boundary or outside the reviewed range"


def window_attributes(t: datetime, spans: list[dict], other: list[dict]) -> dict:
    active = [s for s in spans if s["start"] <= t <= s["end"]]
    best = None
    for s in active:
        before = [p for p in s["track"] if p[0] <= t] or s["track"][:1]
        if not before or not before[-1][1]:
            continue
        _, cat, metres = before[-1]
        key = (metres if metres is not None else {"N": 50, "M": 300, "F": 1000}[cat], RANK[cat])
        if best is None or key < best[0]:
            best = (key, cat, metres)
    sounds = sorted({o.get("label") or "Other" for o in other if parse_utc(o["start"]) <= t <= parse_utc(o.get("end") or o["start"])})
    return {
        "logged_vessels": "; ".join(sorted(s["label"] for s in active)),
        "closest_distance": best[1] if best else "",
        "closest_m": f"{best[2]:.0f}" if best and best[2] is not None else "",
        "other_sounds": "; ".join(sounds),
    }


def log_conflicts(segments: list[dict], events: list[dict]) -> list[str]:
    """Fresh vessel log entries (a start or a distance entry) inside stretches labelled no_vessel."""
    marks = []
    for e in events:
        if e.get("kind") != "vessel":
            continue
        marks.append((parse_utc(e["start"]), f"{e.get('label')} logged"))
        marks += [(parse_utc(p["t"]), f"{e.get('label')} distance entry") for p in e.get("track") or []]
    out = []
    for s in segments:
        if s["label"] != "no_vessel":
            continue
        for t, what in marks:
            if s["start"] <= t <= s["end"]:
                out.append(f"{t.astimezone(LOCAL):%H:%M:%S} {what} inside no_vessel {s['start']:%H:%M:%S}-{s['end']:%H:%M:%S}")
    return out


def main() -> int:
    import runs
    segments = load_segments(LAKE / "segments.csv")
    log = json.loads((LAKE / "fieldlog.json").read_text(encoding="utf-8"))
    events = log["events"]
    spans = vessel_spans(events)
    other = [e for e in events if e.get("kind") == "noise"]
    chunks = chunk_index(AUDIO)
    run_start = chunks[0]["start"]
    total = sum(c["frames"] for c in chunks)
    step = int(WINDOW_S * SR)

    rows = []
    for first in range(0, total - step + 1, step):
        t0 = run_start + timedelta(seconds=first / SR)
        t1 = t0 + timedelta(seconds=WINDOW_S)
        chunk = next(c for c in chunks if c["first"] <= first < c["first"] + c["frames"])
        label, basis = label_window(t0, t1, segments)
        attrs = window_attributes(t0 + timedelta(seconds=WINDOW_S / 2), spans, other) if label != "excluded" else {}
        rows.append({
            "start_utc": t0.isoformat(timespec="milliseconds").replace("+00:00", "Z"),
            "start_local": t0.astimezone(LOCAL).strftime("%H:%M:%S"),
            "file": chunk["file"], "offset_s": f"{(first - chunk['first']) / SR:.3f}",
            "spans_two_files": first + step > chunk["first"] + chunk["frames"],
            "label": label, **{k: attrs.get(k, "") for k in ("logged_vessels", "closest_distance", "closest_m", "other_sounds")},
            "basis": basis,
        })

    out = LAKE / "windows.csv"
    with out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    counts = {k: sum(r["label"] == k for r in rows) for k in ("vessel", "no_vessel", "uncertain", "excluded")}
    vessel_rows = [r for r in rows if r["label"] == "vessel"]
    summary = {
        "made_at": runs.now_iso(), "code_git": runs.envinfo.git_info(HERE), "purpose": __doc__.splitlines()[0],
        "audio": {"run": AUDIO.parent.name, "chunks": len(chunks), "seconds": total / SR, "sample_rate_hz": SR},
        "window_s": WINDOW_S, "edge_s": EDGE_S, "windows": counts,
        "minutes": {k: round(v * WINDOW_S / 60, 1) for k, v in counts.items()},
        "vessel_windows_by_closest_distance": {d: sum(r["closest_distance"] == d for r in vessel_rows) for d in ("N", "M", "F", "")},
        "vessel_windows_without_log_coverage": sum(not r["logged_vessels"] for r in vessel_rows),
        "log_conflicts_inside_no_vessel": log_conflicts(segments, events),
        "inputs": {"segments": "results/field/lake11-22/segments.csv", "fieldlog": "results/field/lake11-22/fieldlog.json"},
        "reproduce": ".venv/Scripts/python.exe field_labels.py",
    }
    print(runs.save_json(LAKE / "labels_summary.json", summary))
    print(json.dumps({k: summary[k] for k in ("windows", "minutes", "vessel_windows_by_closest_distance",
                                               "vessel_windows_without_log_coverage", "log_conflicts_inside_no_vessel")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
