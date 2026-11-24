"""Spectrogram contact sheets of every non-Balaton recording, for looking at the data by eye.

  .venv/Scripts/python.exe all_spectrograms.py              # all datasets
  .venv/Scripts/python.exe all_spectrograms.py portia       # one dataset (hearmyship, portia, qiandaoear22, qiandaoear22_full)
  .venv/Scripts/python.exe all_spectrograms.py --jobs 8

-> data/spectrograms/<dataset>/<group>_p<N>.png and data/spectrograms/<dataset>/index.csv (page, tile, file).

Same view as balaton_spectrograms.py: first channel, resampled to 32 kHz as the models do, 20 Hz to 16 kHz
on a log axis, no model scores. Clips up to 60 s go on grid pages (each tile is one clip, titled with its
file name, time axis in seconds); longer files get Balaton-style pages of 60 s rows. Each tile has its own
colour scale (5th to 99.5th percentile of its dB values), so quiet clips stay visible but tile brightness
is not comparable between tiles. Groups: HearMyShip by vessel category (vessels.json), PORTIA by primary
vessel class (selected_wavs) or vessel/background (detection_wavs), QiandaoEar22 by folder. Pages that
already exist are skipped, so an interrupted run resumes.
"""
from __future__ import annotations

import argparse
import csv
import re
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
OUT = DATA / "spectrograms"
RATE, LONG_S = 32000, 60.0
FMIN, FMAX, NBINS = 20.0, RATE / 2, 160
DATASETS = ("hearmyship", "portia", "qiandaoear22", "qiandaoear22_full")


def grid_for(seconds: float) -> tuple[int, int]:
    """(columns, rows) per page: more, smaller tiles for short clips."""
    return (8, 6) if seconds <= 5 else (4, 6)


def safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", name).strip("-") or "unnamed"


# --- what to draw: dataset -> {group: [wav paths]} ----------------------------------------------------

def wavs(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() == ".wav")


def groups_hearmyship() -> dict[str, list[Path]]:
    import hearmyship
    category = {hearmyship.file_name(v["sound"]): v["category"] for v in hearmyship.load_all_vessels()}
    out: dict[str, list[Path]] = {}
    for p in wavs(DATA / "hearmyship" / "audio"):
        out.setdefault(category.get(p.name, "unmatched"), []).append(p)
    return out


def groups_portia() -> dict[str, list[Path]]:
    root, res = DATA / "portia", HERE / "results"
    out: dict[str, list[Path]] = {}
    sel = {r["window_id"]: r["primary_class"] for r in csv.DictReader(open(res / "portia_selection.csv"))}
    for p in wavs(root / "selected_wavs"):
        out.setdefault(f"selected_{sel.get(p.name, 'unlisted')}", []).append(p)
    det = {r["window_id"]: ("vessel" if r["label_vessel"] == "1" else "background")
           for r in csv.DictReader(open(res / "portia_detection_selection.csv"))}
    for p in wavs(root / "detection_wavs"):
        out.setdefault(f"detection_{det.get(p.name, 'unlisted')}", []).append(p)
    return out


def groups_by_folder(name: str) -> dict[str, list[Path]]:
    root = DATA / name
    out: dict[str, list[Path]] = {}
    for p in wavs(root):
        out.setdefault("_".join(p.parent.relative_to(root).parts) or "root", []).append(p)
    return out


def collect(name: str) -> dict[str, list[Path]]:
    if name == "hearmyship":
        return groups_hearmyship()
    if name == "portia":
        return groups_portia()
    return groups_by_folder(name)


# --- drawing --------------------------------------------------------------------------------------------

def load(path: Path) -> np.ndarray:
    import soundfile as sf
    import soxr
    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    x = x[:, 0]
    return x if sr == RATE else soxr.resample(x, sr, RATE, quality="HQ").astype(np.float32)


_LOG_F = np.geomspace(FMIN, FMAX, NBINS)


def log_spec(x: np.ndarray, nperseg: int) -> tuple[np.ndarray, float]:
    """dB spectrogram on a log-spaced frequency grid; returns (NBINS x frames, seconds)."""
    from scipy import signal
    nperseg = min(nperseg, max(256, len(x)))
    f, _, s = signal.spectrogram(x, fs=RATE, nperseg=nperseg, noverlap=nperseg * 3 // 4)
    db = 10 * np.log10(s + 1e-20)
    out = np.empty((NBINS, db.shape[1]), np.float32)
    for j in range(db.shape[1]):
        out[:, j] = np.interp(_LOG_F, f, db[:, j])
    return out, len(x) / RATE


def draw(ax, img: np.ndarray, seconds: float, x0: float = 0.0) -> None:
    lo, hi = np.percentile(img, [5, 99.5])
    ax.imshow(img, origin="lower", aspect="auto", cmap="magma", vmin=lo, vmax=hi, interpolation="nearest",
              extent=(x0, x0 + seconds, 0, NBINS))
    ticks = [np.searchsorted(_LOG_F, f) for f in (100, 1000, 10000)]
    ax.set_yticks(ticks, ["100", "1k", "10k"])


def grid_page(job: dict) -> list[dict]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    files, cols, rows = job["files"], job["cols"], job["rows"]
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.6, rows * 1.9 + 0.6), squeeze=False)
    index = []
    for k, ax in enumerate(axes.flat):
        if k >= len(files):
            ax.axis("off")
            continue
        p = Path(files[k])
        try:
            img, sec = log_spec(load(p), 1024 if job["seconds"] <= 5 else 2048)
            draw(ax, img, sec)
        except Exception as e:  # unreadable file: say so on the tile, keep the page
            ax.text(0.5, 0.5, f"unreadable\n{type(e).__name__}", ha="center", va="center", transform=ax.transAxes)
            sec = float("nan")
        ax.set_title(f"{k + 1}. {p.stem[:34]}", fontsize=6.5)
        ax.tick_params(labelsize=6)
        index.append({"page": job["png"].name, "tile": k + 1, "file": str(p.relative_to(DATA)), "seconds": round(sec, 2)})
    fig.suptitle(job["title"] + "   (Hz, log; seconds; colour scale per tile)", fontsize=10)
    fig.tight_layout()
    fig.savefig(job["png"], dpi=80)
    plt.close(fig)
    return index


def long_page(job: dict) -> list[dict]:
    """Balaton layout: one file, 60 s rows, up to ten rows per page."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    p = Path(job["files"][0])
    x = load(p)
    first, total = job["first_row"], int(np.ceil(len(x) / RATE / LONG_S))
    rows = max(1, min(10, total - first))
    fig, axes = plt.subplots(rows, 1, figsize=(16, 2.2 * rows + 0.8), squeeze=False)
    for r, ax in enumerate(axes[:, 0]):
        start = int((first + r) * LONG_S)
        img, sec = log_spec(x[start * RATE:(start + int(LONG_S)) * RATE], 4096)
        draw(ax, img, sec)
        ax.set_xlim(0, LONG_S)
        ax.set_xticks(range(0, int(LONG_S) + 1, 5))
        ax.set_ylabel(f"{start // 60:02d}:00", rotation=0, labelpad=28)
    axes[-1, 0].set_xlabel("seconds into the row (row label = minutes from file start)")
    fig.suptitle(job["title"])
    fig.tight_layout()
    fig.savefig(job["png"], dpi=80)
    plt.close(fig)
    return [{"page": job["png"].name, "tile": 0, "file": str(p.relative_to(DATA)), "seconds": round(len(x) / RATE, 2)}]


def run(job: dict) -> list[dict]:
    return long_page(job) if job["kind"] == "long" else grid_page(job)


# --- planning ------------------------------------------------------------------------------------------

def plan(name: str) -> list[dict]:
    import soundfile as sf
    out_dir = OUT / name
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    for group, files in sorted(collect(name).items()):
        dur = {p: sf.info(str(p)).duration for p in files}
        long = [p for p in files if dur[p] > LONG_S]
        short = [p for p in files if dur[p] <= LONG_S]
        if short:
            typical = float(np.median([dur[p] for p in short]))
            cols, rows = grid_for(typical)
            per = cols * rows
            pages = int(np.ceil(len(short) / per))
            for i in range(pages):
                chunk = short[i * per:(i + 1) * per]
                jobs.append({"kind": "grid", "cols": cols, "rows": min(rows, -(-len(chunk) // cols)), "seconds": typical,
                             "files": [str(p) for p in chunk], "png": out_dir / f"{safe(group)}_p{i + 1}.png",
                             "title": f"{name} / {group}  page {i + 1} of {pages}  ({len(short)} clips)"})
        for p in long:
            minutes = int(np.ceil(dur[p] / LONG_S))
            for i, first in enumerate(range(0, minutes, 10), start=1):
                jobs.append({"kind": "long", "first_row": first, "files": [str(p)],
                             "png": out_dir / f"{safe(group)}_{safe(p.stem)}_p{i}.png",
                             "title": f"{name} / {group} / {p.name}  (minutes {first} to {min(first + 10, minutes)})"})
    return jobs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets", nargs="*", choices=DATASETS, help="default: all")
    ap.add_argument("--jobs", type=int, default=12)
    args = ap.parse_args()
    for name in args.datasets or DATASETS:
        jobs = plan(name)
        todo = [j for j in jobs if not j["png"].exists()]
        print(f"{name}: {len(jobs)} pages, {len(todo)} to draw", flush=True)
        index_path = OUT / name / "index.csv"
        rows = []
        with ProcessPoolExecutor(args.jobs) as pool:
            futures = {pool.submit(run, j): j for j in todo}
            for n, fut in enumerate(as_completed(futures), start=1):
                try:
                    fut.result()
                except Exception as e:
                    print(f"  FAILED {futures[fut]['png'].name}: {e}", flush=True)
                if n % 25 == 0 or n == len(todo):
                    print(f"  {name}: {n}/{len(todo)}", flush=True)
        # the index lists every planned tile, drawn now or earlier
        for j in jobs:
            if j["kind"] == "long":
                rows.append({"page": j["png"].name, "tile": 0, "file": str(Path(j["files"][0]).relative_to(DATA))})
            else:
                rows += [{"page": j["png"].name, "tile": k + 1, "file": str(Path(f).relative_to(DATA))}
                         for k, f in enumerate(j["files"])]
        with open(index_path, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=["page", "tile", "file"])
            w.writeheader()
            w.writerows(rows)
        print(f"{name}: index -> {index_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
