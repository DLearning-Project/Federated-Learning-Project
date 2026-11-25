"""Score a recording offline with KRAKEN model packages (stage 1, optionally stage 2).

  python infer.py <recording.wav|.flac> [--package DIR] [--stage2 DIR] [--out scores.csv]
                  [--start-utc 2026-11-22T17:00:00Z]

Standalone: needs only numpy, soundfile, soxr and onnxruntime (and scipy for a
package with a high-pass, 1.2.0 on), and the package folder (detector.onnx +
contract.json + SHA256SUMS). It is copied into every package, so the package
runs on its own (laptop or Raspberry Pi).

Steps, all set by contract.json:
  1. read one channel of the recording (any sample rate; KRAKEN records 48 kHz);
     if the contract has input.highpass (1.2.0 on), filter it at the recording
     rate first: Butterworth high-pass, causal, state carried through the
     stream (highpass(); a node runs the same filter block by block);
  2. resample the whole recording to the model rate (32 kHz) with soxr HQ,
     as in training;
  3. cut full windows (3 s, hop 3 s; a shorter tail is dropped);
  4. score each window (probability a vessel is present);
  5. above = score >= threshold; alert = at least k of the last n windows
     above. Events: if the contract has a close rule (t_off, m, max_event_s;
     package 1.1.0 on), track_events (SDD Table 2.5); otherwise each run of
     alert windows is one event (package 1.0.0).
  6. with --stage2 (a stage 2 package): score each window inside an event for
     small craft and large craft present. Per output, the mean over the
     event's most recent windows (--recent, default 5 = 15 s) against that
     output's threshold is the current answer, so it follows what is in the
     water now: a large ship joining a long small-craft event shows up. The
     event's summary says yes for an output if the answer was yes at any
     window of the event. --recent 0 gives the earlier rule (running mean
     over the whole event; the last window gives the event's answer).

Writes one CSV row per window: window, start_s, end_s, [start_utc], score,
above, alert, event (0 = no event, else the event number), and with --stage2:
score_<output>, mean_<output> (the mean the answer uses), <output> (blank
outside events). The printed summary lists every event (start, end, windows,
classification, and with --recent the times the answer changed).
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


def highpass(x: np.ndarray, sr: int, spec: dict, zi: np.ndarray | None = None,
             return_state: bool = False):
    """Causal Butterworth high-pass from the contract's input.highpass ({"order", "cutoff_hz"}).

    Streaming: pass the returned state as zi with the next block (zi=None = start from rest, as at
    the start of a recording). Filtering block by block with the carried state gives the same
    output as filtering the whole recording at once."""
    from scipy import signal
    sos = signal.butter(int(spec["order"]), float(spec["cutoff_hz"]), btype="highpass", fs=sr, output="sos")
    state = np.zeros((sos.shape[0], 2)) if zi is None else zi
    y = np.empty(len(x), np.float32)
    block = 1 << 22  # flat memory on long recordings
    for i in range(0, len(x), block):
        y[i:i + block], state = signal.sosfilt(sos, x[i:i + block], zi=state)
    return (y, state) if return_state else y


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


_SAME_INPUT = ("model_sample_rate", "window_samples", "hop_samples")
LINEAR_KIND = "embedding+physics+linear"


def linear_probability(params: dict, X: np.ndarray) -> np.ndarray:
    """Standardize with the training mean and scale, then a logistic regression: P(yes)."""
    z = (np.asarray(X, np.float64) - np.asarray(params["mean"])) / np.asarray(params["scale"])
    return 1.0 / (1.0 + np.exp(-(z @ np.asarray(params["coef"]) + params["intercept"])))


def _checked(package: Path, entry: dict) -> Path:
    path = Path(package) / entry["file"]
    got = sha256_file(path)
    if got != entry["sha256"]:
        raise ValueError(f"{path.name} has SHA-256 {got}, contract.json says {entry['sha256']}")
    return path


def stage2_probabilities(contract: dict, session, package: Path, wins: np.ndarray) -> dict:
    """{weight set: probabilities (windows, outputs)}. An ONNX classifier (v1.0.0) gives one set, "main".
    The linear kind (v1.1.0 on): ONNX embedding + craft_features.physics_features, then every weight set
    in classifier.json; "main" is the answer, the others are logged for comparison."""
    if contract.get("kind") != LINEAR_KIND:
        return {"main": score(session, contract, wins)}
    import importlib.util
    feat_path = _checked(package, contract["features"])
    clf = json.loads(_checked(package, contract["classifier"]).read_text(encoding="utf-8"))
    spec = importlib.util.spec_from_file_location("kraken_craft_features", feat_path)
    cf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cf)
    X = np.concatenate([score(session, contract, wins), cf.physics_features(wins)], axis=1)
    names = [o["name"] for o in contract["outputs"]]
    order = [clf["main"]] + [k for k in clf["weight_sets"] if k != clf["main"]]
    return {k: np.stack([linear_probability(clf["weight_sets"][k][n], X) for n in names], axis=1) for k in order}


RECENT_WINDOWS = 5  # stage 2 answer = mean of the event's last 5 windows (15 s)


def classify_events(events: np.ndarray, probs: np.ndarray, thresholds: np.ndarray,
                    recent: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Per window inside an event, the mean of each output's probabilities and yes/no (mean >= threshold).

    recent = 0: over all of the event's windows so far. recent = r > 0: over the event's last r windows
    (fewer at the event's start); windows of an earlier event never count. probs: (windows, outputs),
    used only where events > 0."""
    means = np.full(probs.shape, np.nan)
    for e in np.unique(events[events > 0]):
        idx = np.flatnonzero(events == e)
        c = np.concatenate([np.zeros((1, probs.shape[1])), np.cumsum(probs[idx], axis=0)])
        i = np.arange(1, len(idx) + 1)
        lo = np.zeros_like(i) if recent <= 0 else np.maximum(0, i - recent)
        means[idx] = (c[i] - c[lo]) / (i - lo)[:, None]
    return means, means >= thresholds[None, :]


def run(package: Path, recording: Path, out_csv: Path, start_utc: str | None = None,
        channel: int | None = None, stage2: Path | None = None, recent: int = RECENT_WINDOWS) -> dict:
    contract, session = load(package)
    inp = contract["input"]
    c2 = sess2 = None
    if stage2 is not None:
        c2, sess2 = load(stage2)
        if any(c2["input"][key] != inp[key] for key in _SAME_INPUT):
            raise ValueError(f"the stage 2 package uses other windows or rate than stage 1 ({_SAME_INPUT})")
    x, sr = read_channel(recording, inp["channel"] if channel is None else channel)
    if inp.get("highpass"):
        x = highpass(x, sr, inp["highpass"])
    x = to_model_rate(x, sr, inp["model_sample_rate"])
    wins = windows(x, inp["window_samples"], inp["hop_samples"])
    s = score(session, contract, wins)
    threshold = contract["decision"]["threshold"]
    above = s >= threshold
    rule = contract["alert_rule"]
    alerts = alerts_k_of_n(above, rule["k"], rule["n"])
    ev = contract.get("event", {})
    if "t_off" in ev:
        events = track_events(s, threshold, rule["k"], rule["n"], ev["t_off"], ev["m"], ev["max_windows"])
    else:
        events = event_ids(alerts)
    names: list[str] = []
    sets: dict = {}  # weight set -> (column suffix, probs, means, yes); "main" first, suffix ""
    if c2 is not None:
        names = [o["name"] for o in c2["outputs"]]
        thr2 = np.array([o["threshold"] for o in c2["outputs"]], float)
        inside = np.flatnonzero(events > 0)
        found = stage2_probabilities(c2, sess2, stage2, np.ascontiguousarray(wins[inside])) if len(inside) else \
            {"main": np.zeros((0, len(names)))}
        for k, p in found.items():
            probs = np.full((len(s), len(names)), np.nan)
            probs[inside] = p
            means, yes = classify_events(events, probs, thr2, recent)
            sets[k] = ("" if k == "main" else f"_{k}", probs, means, yes)
    start = datetime.fromisoformat(start_utc.replace("Z", "+00:00")).astimezone(timezone.utc) if start_utc else None
    rate, hop, size = inp["model_sample_rate"], inp["hop_samples"], inp["window_samples"]
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["window", "start_s", "end_s"] + (["start_utc"] if start else []) +
                   ["score", "above", "alert", "event"] +
                   [c for suf, *_ in sets.values() for c in
                    [f"score_{n}{suf}" for n in names] + [f"mean_{n}{suf}" for n in names] +
                    [f"{n}{suf}" for n in names]])
        for i in range(len(s)):
            t0, t1 = i * hop / rate, (i * hop + size) / rate
            row = [i, f"{t0:.3f}", f"{t1:.3f}"] + ([_utc(start, t0)] if start else []) + \
                  [f"{float(s[i]):.9g}", int(above[i]), int(alerts[i]), int(events[i])]
            for _, probs, means, yes in sets.values():
                if events[i] > 0:
                    row += [f"{float(v):.9g}" for v in probs[i]] + [f"{float(v):.9g}" for v in means[i]] + \
                           [int(v) for v in yes[i]]
                else:
                    row += [""] * (3 * len(names))
            w.writerow(row)
    event_list = []
    for e in np.unique(events[events > 0]):
        idx = np.flatnonzero(events == e)
        item = {"event": int(e), "start_s": float(idx[0] * hop / rate),
                "end_s": float((idx[-1] * hop + size) / rate), "windows": int(len(idx))}
        if start:
            item["start_utc"] = _utc(start, item["start_s"])
        for suf, _, means, yes in sets.values():
            for j, n in enumerate(names):
                item[f"mean_{n}{suf}"] = float(means[idx[-1], j])
                # recent: yes if the answer was yes at any window; whole-event mean: the last window
                item[f"{n}{suf}"] = int(yes[idx, j].any()) if recent > 0 else int(yes[idx[-1], j])
                if recent > 0:
                    item[f"share_yes_{n}{suf}"] = round(float(yes[idx, j].mean()), 4)
            if recent > 0 and suf == "":
                changes, last = [], None
                for i in idx:
                    now = tuple(int(v) for v in yes[i])
                    if now != last:
                        changes.append({"start_s": float(i * hop / rate),
                                        **{n: now[j] for j, n in enumerate(names)}})
                        last = now
                item["answer_changes"] = changes
        event_list.append(item)
    out = {"recording": str(recording), "input_sample_rate": sr, "seconds": len(x) / rate,
           "windows": int(len(s)), "windows_above": int(above.sum()), "events": int(len(event_list)),
           "package_version": contract["version"], "csv": str(out_csv), "event_list": event_list}
    if c2 is not None:
        out["stage2_package_version"] = c2["version"]
        out["stage2_answer"] = (f"mean of the event's last {recent} windows" if recent > 0
                                else "running mean over the whole event")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Score a recording with KRAKEN packages (stage 1, optional stage 2)")
    ap.add_argument("recording")
    ap.add_argument("--package", default=str(HERE), help="stage 1 package folder (default: this file's folder)")
    ap.add_argument("--stage2", default=None, help="stage 2 package folder: classify each event")
    ap.add_argument("--out", default=None, help="CSV path (default: <recording>.scores.csv)")
    ap.add_argument("--start-utc", default=None, help="UTC time of the first sample, e.g. 2026-11-22T17:00:00Z")
    ap.add_argument("--channel", type=int, default=None, help="override the contract's channel")
    ap.add_argument("--recent", type=int, default=RECENT_WINDOWS,
                    help=f"stage 2 answer from the event's last N windows (default {RECENT_WINDOWS}); 0 = whole event")
    args = ap.parse_args()
    rec = Path(args.recording)
    out = Path(args.out) if args.out else rec.with_suffix(rec.suffix + ".scores.csv")
    print(json.dumps(run(Path(args.package), rec, out, args.start_utc, args.channel,
                         Path(args.stage2) if args.stage2 else None, args.recent), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
