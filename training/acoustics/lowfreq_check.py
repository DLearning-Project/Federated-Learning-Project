"""Does low-frequency energy push the model's input level down?

The model scales each 3 s window to RMS -25 dBFS over ALL frequencies (model.normalize_rms), then
its log-Mel front end keeps only 50 Hz to 14 kHz. Energy below 50 Hz (waves, flow, strum, DC offset)
therefore counts toward the scaling but is never seen, and it makes the 50 Hz+ band the model does see
quieter. This compares how much of each window's power sits below 50 Hz in the training data
(QiandaoEar22, HearMyShip) and in AS-1 recordings (Lake Balaton, our lake test 2026-11-22).

  .venv/Scripts/python.exe lowfreq_check.py     # -> results/lowfreq_check.json

Per window, after channel 0 and resampling to 32 kHz with soxr HQ (as the model input):
  below50_pct   share of power below 50 Hz, DC included
  penalty_db    how much quieter the >= 50 Hz band reaches the model than if < 50 Hz were removed
                = -10 log10(1 - below50 share)
  below20_pct / 20to50_pct   the same share split at 20 Hz (where a gentle cut would act)
  dc_pct        share of power that is DC offset (mean squared / mean square)
  hum60_db      60 Hz peak over the median of 55-65 Hz (mains hum; ~0 = none)
  rms_dbfs      window level before scaling; clip_pct = samples at or above 0.999 full scale
No labels are used: this is about the recording chain, not about vessels.
"""
from __future__ import annotations

import json
import random
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
OUT = HERE / "results" / "lowfreq_check.json"
RATE, WIN = 32000, 96000
SEED = 20261124
LAKE = DATA / "field" / "lake11-22"
LAKE_SESSION = LAKE / "sessions" / "20261122T225734Z_nessie" / "audio"
LAKE_HANDLING = range(21, 34)  # chunks 21-33: handling noise (lake README)
FREQS = np.fft.rfftfreq(WIN, 1 / RATE)
HANN = np.hanning(WIN).astype(np.float64)
HANN_POWER = float(np.mean(HANN ** 2))


def measure(x: np.ndarray) -> dict:
    x = x.astype(np.float64)
    ms = float(np.mean(x ** 2))
    if ms <= 0:
        return {}
    # Hann-windowed power spectrum, scaled so it sums (over one-sided bins) to the mean square
    spec = np.abs(np.fft.rfft(x * HANN)) ** 2
    spec[1:-1] *= 2
    spec /= WIN ** 2 * HANN_POWER
    total = float(spec.sum())
    b50 = float(spec[FREQS < 50].sum()) / total
    b20 = float(spec[FREQS < 20].sum()) / total
    band = spec[(FREQS >= 55) & (FREQS <= 65)]
    hum = float(spec[np.abs(FREQS - 60) <= 0.5].max() / np.median(band))
    return {"below50_pct": 100 * b50, "penalty_db": -10 * np.log10(max(1 - b50, 1e-12)),
            "below20_pct": 100 * b20, "20to50_pct": 100 * (b50 - b20),
            "dc_pct": 100 * float(np.mean(x)) ** 2 / ms, "hum60_db": 10 * np.log10(hum),
            "rms_dbfs": 10 * np.log10(ms), "clip_pct": 100 * float(np.mean(np.abs(x) >= 0.999))}


def windows(path: str, starts_s: list[float] | None) -> list[dict]:
    """Measure 3 s windows of one file: at the given start times, or every window if None."""
    import soundfile as sf
    import soxr
    info = sf.info(path)
    sr = info.samplerate
    n = int(round(3.0 * sr))
    if starts_s is None:
        starts_s = [i * 3.0 for i in range(int(info.frames // n))]
    out = []
    for s in starts_s:
        start = int(round(s * sr))
        if start + n > info.frames:
            continue
        x, _ = sf.read(path, start=start, frames=n, dtype="float32", always_2d=True)
        x = x[:, 0]
        if sr != RATE:
            x = soxr.resample(x, sr, RATE, quality="HQ")
        x = np.pad(x, (0, max(0, WIN - len(x))))[:WIN]
        m = measure(x)
        if m:
            m["start_s"] = s
            out.append(m)
    return out


def middle(path: Path) -> list[float]:
    import soundfile as sf
    d = sf.info(str(path)).duration
    return [max(0.0, d / 2 - 1.5)]


def every(path: Path, step: float) -> list[float]:
    import soundfile as sf
    d = sf.info(str(path)).duration
    return [float(s) for s in np.arange(0, d - 3.0 + 1e-9, step)]


def plan() -> list[tuple[str, str, list[float] | None]]:
    rnd = random.Random(SEED)
    jobs: list[tuple[str, str, list[float] | None]] = []
    q = DATA / "qiandaoear22_full"
    clips = sorted(p for p in q.rglob("*.wav") if "UUV" not in p.parts)
    jobs += [("QiandaoEar22 clips (stage 1 training data)", str(p), None) for p in rnd.sample(clips, 1500)]
    for p in sorted(q.rglob("*.WAV")):
        jobs.append(("QiandaoEar22 background files", str(p), every(p, 15.0)))
    hms = sorted((DATA / "hearmyship" / "audio").glob("*.wav"))
    jobs += [("HearMyShip (stage 2 main training data)", str(p), middle(p)) for p in rnd.sample(hms, 400)]
    for p in sorted((DATA / "balaton").glob("*.wav")):
        if p.name != "00010.wav":
            jobs.append(("Lake Balaton, AS-1", str(p), every(p, 30.0)))
    for p in sorted(LAKE_SESSION.glob("*.flac")):
        chunk = int(re.match(r"(\d+)_", p.name).group(1)) // (48000 * 60)  # name starts with the sample offset
        group = "Our lake 11-22, handling chunks 21-33" if chunk in LAKE_HANDLING else "Our lake 11-22, AS-1"
        jobs.append((group, str(p), None))
    for p in sorted((LAKE / "dock").glob("*.wav")):
        jobs.append((f"Our lake 11-22, dock take {p.stem}", str(p), None))
    return jobs


def _run(job):
    group, path, starts = job
    return group, path, windows(path, starts)


def summarize(rows: list[dict]) -> dict:
    keys = ["below50_pct", "penalty_db", "below20_pct", "20to50_pct", "dc_pct", "hum60_db", "rms_dbfs", "clip_pct"]
    out = {"windows": len(rows)}
    for k in keys:
        v = np.array([r[k] for r in rows])
        out[k] = {"p10": round(float(np.percentile(v, 10)), 3), "median": round(float(np.median(v)), 3),
                  "p90": round(float(np.percentile(v, 90)), 3)}
    pen = np.array([r["penalty_db"] for r in rows])
    out["share_penalty_over_3db_pct"] = round(100 * float(np.mean(pen > 3)), 1)
    out["share_penalty_over_10db_pct"] = round(100 * float(np.mean(pen > 10)), 1)
    return out


def main() -> int:
    jobs = plan()
    groups: dict[str, list[dict]] = {}
    files: dict[str, int] = {}
    with ProcessPoolExecutor(16) as pool:
        for group, path, rows in pool.map(_run, jobs, chunksize=8):
            groups.setdefault(group, []).extend(rows)
            files[group] = files.get(group, 0) + 1
    result = {"what": __doc__.split("\n\n")[0], "seed": SEED, "rate": RATE, "window_samples": WIN,
              "groups": {g: {"files": files[g], **summarize(r)} for g, r in groups.items()}}
    OUT.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"{'group':48s} {'win':>5s} | below50% p10/med/p90 | penalty dB med/p90 | <20% med | 20-50% med | DC% med | hum60 dB med/p90 | RMS dBFS med | clip% p90")
    for g, s in result["groups"].items():
        print(f"{g:48s} {s['windows']:5d} | {s['below50_pct']['p10']:6.1f} {s['below50_pct']['median']:6.1f} {s['below50_pct']['p90']:6.1f} "
              f"| {s['penalty_db']['median']:6.2f} {s['penalty_db']['p90']:6.2f} | {s['below20_pct']['median']:6.1f} "
              f"| {s['20to50_pct']['median']:6.1f} | {s['dc_pct']['median']:6.2f} | {s['hum60_db']['median']:5.1f} {s['hum60_db']['p90']:5.1f} "
              f"| {s['rms_dbfs']['median']:6.1f} | {s['clip_pct']['p90']:.3f}")
    print(f"-> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
