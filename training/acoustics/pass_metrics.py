"""Stage 1 judged per boat pass, as the watchstander sees it (SRD 4.1.2 recall counted per pass).

A pass is one reviewed vessel stretch (results/field/lake11-22/segments.csv, label vessel). Its start is
where the boat first shows in the spectrogram: the "first sound" for timing.

  detected         an event covers at least one of the pass's windows
  how              "opened" (the event opened inside the pass) or "already_open" (an event was open when
                   the pass began: the watchstander already had an alert, but it was not caused by this
                   boat, so it says nothing about delay)
  alert_delay_s    for "opened": end of the opening window (when the node can decide) minus the pass
                   start. Add inference time and the HaLow link for the watchstander's delay.

False events: events that open on a no_vessel window, per hour of no_vessel audio. Events opening on
uncertain or excluded (handling) windows are counted separately and not called false.
"""
from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np

WINDOW_S = 3.0


def pass_windows(segments: list[dict], t_rows: list[datetime]) -> list[dict]:
    """Vessel segments with the indices of the windows that lie fully inside them."""
    out = []
    for s in segments:
        if s["label"] != "vessel":
            continue
        idx = [i for i, t in enumerate(t_rows) if s["start"] <= t and t + timedelta(seconds=WINDOW_S) <= s["end"]]
        if idx:
            out.append({"start": s["start"], "end": s["end"], "idx": idx})
    return out


def evaluate(events: np.ndarray, labels: np.ndarray, passes: list[dict], t_rows: list[datetime]) -> dict:
    events = np.asarray(events)
    opened_at = {int(e): int(np.flatnonzero(events == e)[0]) for e in np.unique(events[events > 0])}
    rows = []
    for p in passes:
        hit = [i for i in p["idx"] if events[i] > 0]
        row = {"start_local": p["start"].strftime("%H:%M:%S"), "end_local": p["end"].strftime("%H:%M:%S"),
               "windows": len(p["idx"]), "detected": bool(hit), "how": None, "alert_delay_s": None}
        if hit:
            first = opened_at[int(events[hit[0]])]
            if t_rows[first] + timedelta(seconds=WINDOW_S) > p["start"]:  # opening window reaches into the pass
                row["how"] = "opened"
                row["alert_delay_s"] = round((t_rows[first] + timedelta(seconds=WINDOW_S) - p["start"]).total_seconds(), 1)
            else:
                row["how"] = "already_open"
        rows.append(row)
    opening = [labels[i] for i in opened_at.values()]
    quiet_h = float((labels == "no_vessel").sum()) * WINDOW_S / 3600
    delays = [r["alert_delay_s"] for r in rows if r["how"] == "opened"]
    false = sum(1 for lab in opening if lab == "no_vessel")
    return {
        "passes": len(rows), "detected": sum(r["detected"] for r in rows),
        "per_pass_recall": round(sum(r["detected"] for r in rows) / len(rows), 4) if rows else None,
        "detected_by_opening": sum(r["how"] == "opened" for r in rows),
        "detected_already_open": sum(r["how"] == "already_open" for r in rows),
        "alert_delay_s": {"median": float(np.median(delays)), "max": float(np.max(delays)),
                          "min": float(np.min(delays))} if delays else None,
        "events": len(opening),
        "events_opened_on": {k: sum(1 for lab in opening if lab == k) for k in ("vessel", "no_vessel", "uncertain", "excluded")},
        "false_events": false, "quiet_hours": round(quiet_h, 3),
        "false_events_per_hour": round(false / quiet_h, 2) if quiet_h else None,
        "list": rows,
    }


def line(m: dict) -> str:
    d = m["alert_delay_s"]
    return (f"passes {m['detected']}/{m['passes']} (opened {m['detected_by_opening']}, already open "
            f"{m['detected_already_open']})  delay median {d['median'] if d else '-'} s max {d['max'] if d else '-'} s  "
            f"false events {m['false_events']} ({m['false_events_per_hour']}/h of {m['quiet_hours'] * 60:.1f} quiet min)  "
            f"events {m['events']}")
