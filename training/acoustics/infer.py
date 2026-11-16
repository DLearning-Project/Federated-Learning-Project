"""Score a recording offline with a KRAKEN model package (stage 1: vessel present?).

  python infer.py <recording.wav|.flac> [--package DIR] [--out scores.csv] [--start-utc 2026-11-22T17:00:00Z]

Standalone: needs only numpy, soundfile, soxr and onnxruntime, and the package
folder (detector.onnx + contract.json + SHA256SUMS). It is copied into every
package, so the package runs on its own (laptop or Raspberry Pi).

Steps, all set by contract.json:
  1. read one channel of the recording (any sample rate; KRAKEN records 48 kHz);
  2. resample the whole recording to the model rate (32 kHz) with soxr HQ,
     as in training;
  3. cut full windows (3 s, hop 3 s; a shorter tail is dropped);
  4. score each window (probability a vessel is present);
  5. above = score >= threshold; alert = at least k of the last n windows
     above; each run of alert windows is one event.

Writes one CSV row per window: window, start_s, end_s, [start_utc], score,
above, alert, event (0 = no event, else the event number).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load(package: Path):
    """contract and an ONNX Runtime session, after checking the model's SHA-256."""
    import onnxruntime as ort
    package = Path(package)
    contract = json.loads((package / "contract.json").read_text(encoding="utf-8"))
    model = package / contract["model"]["file"]
    got = sha256_file(model)
    if got != contract["model"]["sha256"]:
        raise ValueError(f"{model.name} has SHA-256 {got}, contract.json says {contract['model']['sha256']}")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = contract.get("runtime", {}).get("threads", 0)
    return contract, ort.InferenceSession(str(model), opts, providers=["CPUExecutionProvider"])


def read_channel(path: Path, channel: int) -> tuple[np.ndarray, int]:
    import soundfile as sf
    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    if channel >= x.shape[1]:
        raise ValueError(f"{path} has {x.shape[1]} channel(s); channel {channel} requested")
    return np.ascontiguousarray(x[:, channel]), sr


def to_model_rate(x: np.ndarray, sr: int, rate: int) -> np.ndarray:
    if sr == rate:
        return x
    import soxr
    return soxr.resample(x, sr, rate, quality="HQ").astype(np.float32)


def windows(x: np.ndarray, size: int, hop: int) -> np.ndarray:
    """Full windows only, (count, size); a tail shorter than one window is dropped."""
    if len(x) < size:
        return np.zeros((0, size), np.float32)
    count = (len(x) - size) // hop + 1
    idx = np.arange(size)[None, :] + hop * np.arange(count)[:, None]
    return x[idx]


def alerts_k_of_n(above: np.ndarray, k: int, n: int) -> np.ndarray:
    """alert[i] = at least k of windows i-n+1 .. i are above the threshold."""
    above = np.asarray(above, bool).astype(int)
    csum = np.concatenate([[0], np.cumsum(above)])
    i = np.arange(len(above))
    return (csum[i + 1] - csum[np.maximum(0, i - n + 1)]) >= k


def event_ids(alerts: np.ndarray) -> np.ndarray:
    a = np.asarray(alerts, bool)
    starts = a & ~np.concatenate([[False], a[:-1]])
    return np.where(a, np.cumsum(starts), 0)


def track_events(scores: np.ndarray, t_on: float, k: int, n: int, t_off: float, m: int,
                 max_windows: int) -> np.ndarray:
    """Event number per window (0 = no event), SDD Table 2.5.

    Listening: an event opens at the window where at least k of the last n windows (counted since
    the previous close) score >= t_on. Tracking: the event closes at the window that makes m
    windows in a row score < t_off, or at its max_windows-th window; the closing window belongs
    to the event. After a close the window history starts again, so old windows cannot reopen it."""
    scores = np.asarray(scores, float)
    out = np.zeros(len(scores), np.int64)
    history: list[bool] = []
    event, open_len, below = 0, 0, 0
    for i, p in enumerate(scores):
        if open_len == 0:
            history.append(bool(p >= t_on))
            if sum(history[-n:]) >= k:
                event += 1
                open_len, below = 1, 0
                out[i] = event
                if open_len >= max_windows:
                    open_len, history = 0, []
            continue
        out[i] = event
        open_len += 1
        below = below + 1 if p < t_off else 0
        if below >= m or open_len >= max_windows:
            open_len, below, history = 0, 0, []
    return out


def score(session, contract: dict, wins: np.ndarray, batch: int = 32) -> np.ndarray:
    name = contract["model"]["input_name"]
    out = [session.run(None, {name: wins[i:i + batch]})[0] for i in range(0, len(wins), batch)]
    return np.concatenate(out).astype(np.float32) if out else np.zeros(0, np.float32)


def _utc(start: datetime, seconds: float) -> str:
    t = start + timedelta(seconds=seconds)
    return t.strftime("%Y-%m-%dT%H:%M:%S.") + f"{t.microsecond // 1000:03d}Z"


def run(package: Path, recording: Path, out_csv: Path, start_utc: str | None = None,
        channel: int | None = None) -> dict:
    contract, session = load(package)
    inp = contract["input"]
    x, sr = read_channel(recording, inp["channel"] if channel is None else channel)
    x = to_model_rate(x, sr, inp["model_sample_rate"])
    wins = windows(x, inp["window_samples"], inp["hop_samples"])
    s = score(session, contract, wins)
    above = s >= contract["decision"]["threshold"]
    rule = contract["alert_rule"]
    alerts = alerts_k_of_n(above, rule["k"], rule["n"])
    events = event_ids(alerts)
    start = datetime.fromisoformat(start_utc.replace("Z", "+00:00")).astimezone(timezone.utc) if start_utc else None
    rate, hop, size = inp["model_sample_rate"], inp["hop_samples"], inp["window_samples"]
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["window", "start_s", "end_s"] + (["start_utc"] if start else []) +
                   ["score", "above", "alert", "event"])
        for i in range(len(s)):
            t0, t1 = i * hop / rate, (i * hop + size) / rate
            w.writerow([i, f"{t0:.3f}", f"{t1:.3f}"] + ([_utc(start, t0)] if start else []) +
                       [f"{float(s[i]):.9g}", int(above[i]), int(alerts[i]), int(events[i])])
    return {"recording": str(recording), "input_sample_rate": sr, "seconds": len(x) / rate,
            "windows": int(len(s)), "windows_above": int(above.sum()), "events": int(events.max(initial=0)),
            "package_version": contract["version"], "csv": str(out_csv)}


def main() -> int:
    ap = argparse.ArgumentParser(description="Score a recording with a KRAKEN stage 1 package")
    ap.add_argument("recording")
    ap.add_argument("--package", default=str(HERE), help="package folder (default: this file's folder)")
    ap.add_argument("--out", default=None, help="CSV path (default: <recording>.scores.csv)")
    ap.add_argument("--start-utc", default=None, help="UTC time of the first sample, e.g. 2026-11-22T17:00:00Z")
    ap.add_argument("--channel", type=int, default=None, help="override the contract's channel")
    args = ap.parse_args()
    rec = Path(args.recording)
    out = Path(args.out) if args.out else rec.with_suffix(rec.suffix + ".scores.csv")
    print(json.dumps(run(Path(args.package), rec, out, args.start_utc, args.channel), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
