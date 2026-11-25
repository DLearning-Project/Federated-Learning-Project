"""Draft vessel labels for the Lake Balaton recordings from plain signal features, to check by ear in Audacity.

  .venv/Scripts/python.exe draft_labels.py              # every Balaton .wav -> data/balaton/drafts/
  .venv/Scripts/python.exe draft_labels.py 00014.wav    # one file
  .venv/Scripts/python.exe draft_labels.py --check      # score drafts against by-ear rows in labels.csv

Per file this writes <file>_draft.txt (Audacity label format: start, end, text; import it with
File > Import > Labels and fix the edges and names) and data/balaton_spectrograms/drafts/<file>_draft.png
(spectrogram with the drafted spans shaded and the two traces below).

No model scores are used, so labels made from these drafts stay independent of the models they will score.
Each 1 s of audio (resampled to 32 kHz, 20 Hz high-pass, like the models) gets two numbers:
  loudness  100-2000 Hz level minus the file's 20th percentile (its quiet background), dB, 3 s median
  tones     steady spectral lines 70-1000 Hz (engine harmonics) standing 8 dB over their neighbours in a
            5 s average; lines present in more than 80% of the file are taken as site hum and ignored
A second is drafted as vessel when loudness >= 6 dB or tones >= 3; gaps up to 3 s are bridged and spans
under 3 s dropped. Limits: both tests are relative to the same file, so a vessel audible for the whole
file (no quiet background) can be missed, and loud non-vessel noise (wind, rain, handling) can be drafted.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "balaton"
OUT = DATA / "drafts"
PNG = HERE / "data" / "balaton_spectrograms" / "drafts"
RATE, NFFT = 32000, 8192
SKIP = {"00010.wav"}  # calibration tone
LOUD_DB, TONE_DB, MIN_TONES, HUM_OCCUPANCY = 6.0, 8.0, 3, 0.8
GAP_S, MIN_S = 3, 3
NO_VESSEL, NOT_SCORED = {"none"}, {"unsure"}


def freqs() -> np.ndarray:
    return np.fft.rfftfreq(NFFT, 1 / RATE)


def second_spectra(path: Path) -> np.ndarray:
    """Power spectrum of each whole second, shape (seconds, NFFT//2+1). Streams the file, so a
    46-minute 192 kHz recording does not have to fit in memory. The median over the ~6 FFT frames
    in a second keeps single clicks from lifting the level."""
    import soundfile as sf
    import soxr
    from scipy import signal
    sr = sf.info(str(path)).samplerate
    rs = soxr.ResampleStream(sr, RATE, 1, dtype="float32", quality="HQ")
    sos = signal.butter(4, 20, "hp", fs=RATE, output="sos")
    zi = np.zeros((sos.shape[0], 2))
    buf, rows = np.zeros(0, np.float32), []

    def take(y: np.ndarray, buf: np.ndarray) -> np.ndarray:
        nonlocal zi
        y, zi = signal.sosfilt(sos, y, zi=zi)
        buf = np.concatenate([buf, y.astype(np.float32)])
        n = len(buf) // RATE
        for i in range(n):
            _, _, s = signal.spectrogram(buf[i * RATE:(i + 1) * RATE], fs=RATE, nperseg=NFFT, noverlap=NFFT // 2)
            rows.append(np.median(s, axis=1))
        return buf[n * RATE:]

    for block in sf.blocks(str(path), blocksize=sr * 30, dtype="float32", always_2d=True):
        buf = take(rs.resample_chunk(np.ascontiguousarray(block[:, 0])), buf)
    take(rs.resample_chunk(np.zeros(0, np.float32), last=True), buf)
    return np.asarray(rows, dtype=np.float32)


def features(P: np.ndarray, f: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Loudness over the file's background (dB) and number of steady tones, per second."""
    from scipy.ndimage import binary_dilation, median_filter, uniform_filter1d
    band = (f >= 100) & (f <= 2000)
    level = median_filter(10 * np.log10(P[:, band].mean(axis=1) + 1e-20), size=3, mode="nearest")
    loud = level - np.percentile(level, 20)
    lo = (f >= 70) & (f <= 1000)
    d = 10 * np.log10(uniform_filter1d(P[:, lo], size=5, axis=0, mode="nearest") + 1e-20)
    prom = d - median_filter(d, size=(1, 31), mode="nearest")
    peak = (prom > TONE_DB) & (prom >= np.roll(prom, 1, axis=1)) & (prom >= np.roll(prom, -1, axis=1))
    hum = binary_dilation(peak, structure=np.ones((1, 3), bool)).mean(axis=0) > HUM_OCCUPANCY
    peak[:, binary_dilation(hum, structure=np.ones(3, bool))] = False
    return loud, peak.sum(axis=1)


def segments(flags: np.ndarray, gap: int = GAP_S, min_len: int = MIN_S) -> list[tuple[int, int]]:
    """Runs of True seconds as (start, end) with end exclusive; gaps of up to `gap` False seconds
    between runs are bridged, then runs shorter than `min_len` seconds are dropped."""
    runs, start = [], None
    for i, v in enumerate(list(flags) + [False]):
        if v and start is None:
            start = i
        elif not v and start is not None:
            runs.append([start, i])
            start = None
    merged: list[list[int]] = []
    for a, b in runs:
        if merged and a - merged[-1][1] <= gap:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    return [(a, b) for a, b in merged if b - a >= min_len]


def draft(loud: np.ndarray, tones: np.ndarray) -> list[tuple[int, int, str]]:
    out = []
    for a, b in segments((loud >= LOUD_DB) | (tones >= MIN_TONES)):
        why = [w for w, hit in (("loud", (loud[a:b] >= LOUD_DB).any()), ("tonal", (tones[a:b] >= MIN_TONES).any())) if hit]
        out.append((a, b, f"draft {'+'.join(why)}: peak +{loud[a:b].max():.0f} dB, up to {tones[a:b].max()} tones"))
    return out


def plot(P: np.ndarray, f: np.ndarray, loud: np.ndarray, tones: np.ndarray, spans, title: str, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    keep = f >= 20
    db = 10 * np.log10(P[:, keep].T + 1e-20)
    t = np.arange(P.shape[0]) + 0.5
    width = min(40, max(16, P.shape[0] / 40))
    fig, ax = plt.subplots(3, 1, figsize=(width, 10), sharex=True, gridspec_kw=dict(height_ratios=[4, 1, 1]))
    lo, hi = np.percentile(db, [5, 99.5])
    ax[0].pcolormesh(t, f[keep], db, shading="auto", cmap="magma", vmin=lo, vmax=hi)
    ax[0].set_yscale("log")
    ax[0].set_ylim(20, RATE / 2)
    ax[0].set_yticks([100, 1000, 10000], ["100 Hz", "1 kHz", "10 kHz"])
    ax[1].plot(t, loud)
    ax[1].axhline(LOUD_DB, color="r", ls="--")
    ax[1].set_ylabel("loudness dB")
    ax[2].plot(t, tones)
    ax[2].axhline(MIN_TONES, color="r", ls="--")
    ax[2].set_ylabel("tones")
    for a, b, _ in spans:
        for x in ax:
            x.axvspan(a, b, color="cyan", alpha=0.18)
    step = 30 if P.shape[0] <= 1200 else 60
    ax[2].set_xticks(np.arange(0, P.shape[0] + 1, step))
    ax[2].set_xlabel("seconds from file start (same as Audacity timeline); cyan = drafted vessel")
    for x in ax[1:]:
        x.grid(alpha=0.3)
    fig.suptitle(title)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=60)
    plt.close(fig)


def run_file(path: Path, meta: dict[str, str]) -> list[tuple[int, int, str]]:
    OUT.mkdir(parents=True, exist_ok=True)
    cache = OUT / f"{path.stem}_spectra.npy"
    if cache.exists() and cache.stat().st_mtime > path.stat().st_mtime:
        P = np.load(cache)
    else:
        P = second_spectra(path)
        np.save(cache, P)
    f = freqs()
    loud, tones = features(P, f)
    spans = draft(loud, tones)
    with open(OUT / f"{path.stem}_draft.txt", "w", encoding="utf-8", newline="\n") as fh:
        for a, b, text in spans:
            fh.write(f"{a:.1f}\t{b:.1f}\t{text}\n")
    np.save(OUT / f"{path.stem}_features.npy", np.c_[loud, tones])
    total = sum(b - a for a, b, _ in spans)
    plot(P, f, loud, tones, spans, f"{path.name}  {meta.get(path.name, '')}  ({len(spans)} spans, {total} s of {P.shape[0]} s)",
         PNG / f"{path.stem}_draft.png")
    print(f"{path.name}: {len(spans)} spans, {total} s drafted of {P.shape[0]} s  ({meta.get(path.name, '')})")
    return spans


def check() -> int:
    """Per second, how the drafts compare with the by-ear rows in labels.csv."""
    rows = list(csv.DictReader(open(DATA / "labels.csv", encoding="utf-8")))
    for name in sorted({r["file"] for r in rows}):
        txt = OUT / f"{Path(name).stem}_draft.txt"
        if not txt.exists():
            print(f"{name}: no draft yet")
            continue
        drafted = set()
        for line in open(txt, encoding="utf-8"):
            a, b, _ = line.split("\t", 2)
            drafted.update(range(int(float(a)), int(float(b))))
        counts: dict[str, list[int]] = {}
        for r in rows:
            if r["file"] != name or r["what"] in NOT_SCORED:
                continue
            secs = range(int(np.ceil(float(r["start_s"]))), int(float(r["end_s"])))
            c = counts.setdefault(r["what"], [0, 0])
            c[0] += sum(s in drafted for s in secs)
            c[1] += len(secs)
        print(name)
        for what, (hit, n) in sorted(counts.items()):
            kind = "false alarm" if what in NO_VESSEL else ("drafted (engine off)" if what == "engine_off" else "found")
            print(f"  {what:12s} {hit:5d}/{n:<5d} s drafted as vessel  ({100 * hit / max(n, 1):.0f}% {kind})")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*", help="file names in data/balaton (default: all .wav)")
    ap.add_argument("--check", action="store_true", help="compare drafts with by-ear rows in labels.csv")
    args = ap.parse_args()
    if args.check:
        return check()
    meta = {r["File_name"]: r["Description"] for r in
            csv.DictReader(open(DATA / "metadata.csv", encoding="utf-8-sig"), delimiter=";")}
    names = args.files or sorted(p.name for p in DATA.glob("*.wav") if p.name not in SKIP)
    for name in names:
        run_file(DATA / name, meta)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
