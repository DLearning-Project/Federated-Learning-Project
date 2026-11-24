"""Spectrogram pages of the Lake Balaton recordings, for labelling vessel passes by eye.

  .venv/Scripts/python.exe balaton_spectrograms.py   # -> data/balaton_spectrograms/<file>_p<N>.png

Each page covers 10 minutes as ten 60 s rows (time in mm:ss from the file start), 20 Hz to 16 kHz on a
log axis, after resampling to 32 kHz as the models do. No model scores are drawn, so labels made from
these pages stay independent of the models. Fill data/balaton/labels.csv (file, start_s, end_s, what, vessels, notes).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "balaton"
OUT = HERE / "data" / "balaton_spectrograms"
RATE, ROW_S, ROWS = 32000, 60, 10
SKIP = {"00010.wav"}


def load(path: Path) -> np.ndarray:
    import soundfile as sf
    import soxr
    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return soxr.resample(x[:, 0], sr, RATE, quality="HQ").astype(np.float32)


def page(x: np.ndarray, first_row: int, title: str, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy import signal
    total_rows = int(np.ceil(len(x) / RATE / ROW_S))
    rows = max(1, min(ROWS, total_rows - first_row))
    fig, axes = plt.subplots(rows, 1, figsize=(16, 2.2 * rows + 0.8), squeeze=False)
    for r, ax in enumerate(axes[:, 0]):
        start = (first_row + r) * ROW_S
        seg = x[start * RATE:(start + ROW_S) * RATE]
        f, t, s = signal.spectrogram(seg, fs=RATE, nperseg=4096, noverlap=3072)
        keep = f >= 20
        ax.pcolormesh(t, f[keep], 10 * np.log10(s[keep] + 1e-20), shading="auto", cmap="magma")
        ax.set_yscale("log")
        ax.set_ylim(20, RATE / 2)
        ax.set_xlim(0, ROW_S)
        ax.set_xticks(range(0, ROW_S + 1, 5))
        ax.set_ylabel(f"{start // 60:02d}:00", rotation=0, labelpad=28)
        ax.set_yticks([100, 1000, 10000], ["100 Hz", "1 kHz", "10 kHz"])
    axes[-1, 0].set_xlabel("seconds into the row (row label = minutes from file start)")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)


def main() -> int:
    import csv
    OUT.mkdir(parents=True, exist_ok=True)
    meta = {r["File_name"]: r["Description"] for r in
            csv.DictReader(open(DATA / "metadata.csv", encoding="utf-8-sig"), delimiter=";")}
    for wav in sorted(DATA.glob("*.wav")):
        if wav.name in SKIP:
            continue
        x = load(wav)
        minutes = int(np.ceil(len(x) / RATE / ROW_S))
        for p, first in enumerate(range(0, minutes, ROWS), start=1):
            path = OUT / f"{wav.stem}_p{p}.png"
            page(x, first, f"{wav.name}  {meta.get(wav.name, '')}  (minutes {first} to {min(first + ROWS, minutes)})", path)
            print(path.name, flush=True)
    labels = DATA / "labels.csv"
    if not labels.exists():
        labels.write_text("file,start_s,end_s,what,vessels,notes\n", encoding="utf-8")
    print(f"label sheet: {labels}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
