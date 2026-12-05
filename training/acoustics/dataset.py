"""Phase 3 data loading: split manifest -> 32 kHz, 3 s waveforms -> cache -> torch Dataset.

Each file is read with soundfile, one channel is kept, and the whole file is
resampled once with soxr (HQ) to 32 kHz before the manifest's 3 s windows are
cut from it. Resampling the whole 5-minute background file, rather than each
window, avoids filter edge effects at every window boundary.

The resampled windows of one split are stored as a float32 .npy array (memory
mapped when read) under data/cache/, named by a key built from the manifest's
SHA-256, the split and every preprocessing setting. Changing any of them gives
a new cache file; an existing cache with the same key is reused.

Build all caches:  .venv/Scripts/python.exe dataset.py
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
import torch
from torch.utils.data import Dataset, get_worker_info

HERE = Path(__file__).resolve().parent
SPLITS_DIR = HERE / "splits"
MANIFEST = SPLITS_DIR / "split_manifest.csv"
MANIFEST_SHA256 = "b6a43609dd8b17aaa1f3860bb9e7e472d3fa439eade9758a2ae2a8ca21cd5c47"
DATA_ROOT = HERE / "data" / "qiandaoear22_full"
CACHE_DIR = HERE / "data" / "cache"

SAMPLE_RATE = 32_000
CLIP_SECONDS = 3.0
CLIP_SAMPLES = int(SAMPLE_RATE * CLIP_SECONDS)

# Everything that changes the cached waveforms. Goes into the cache key and run records.
PREPROCESS = {
    "decoder": f"soundfile {sf.__version__}, dtype float32 (full scale = 1.0)",
    "channel": 0,
    "target_sample_rate": SAMPLE_RATE,
    "clip_seconds": CLIP_SECONDS,
    "resampler": f"soxr {soxr.__version__}",
    "resampler_quality": "HQ",
    "resample_scope": "whole file, then cut windows at manifest offsets",
    "length_fix": "zero-pad or trim to exactly 96000 samples",
    "normalization": "none",
    "storage_dtype": "float32",
}

AUGMENT = {
    "circular_shift": "uniform over the whole 3 s window",
    "gain": "none: the model normalizes every window to a fixed RMS level (model.normalize_rms)",
    "applies_to": "training split only",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_manifest(path: Path = MANIFEST, expected_sha256: str = MANIFEST_SHA256) -> list[dict]:
    """Rows of the split manifest; refuses a file whose SHA-256 is not the expected one."""
    actual = sha256_file(Path(path))
    if actual != expected_sha256:
        raise ValueError(f"SHA-256 of {path} is {actual}, expected {expected_sha256}")
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_mono(path: Path, channel: int = 0) -> tuple[np.ndarray, int]:
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    return np.ascontiguousarray(x[:, channel]), sr


def resample(x: np.ndarray, sr_in: int, sr_out: int = SAMPLE_RATE) -> np.ndarray:
    if sr_in == sr_out:
        return x.astype(np.float32, copy=False)
    return soxr.resample(x, sr_in, sr_out, quality=PREPROCESS["resampler_quality"]).astype(np.float32, copy=False)


def fit_length(x: np.ndarray, n: int = CLIP_SAMPLES) -> np.ndarray:
    if len(x) >= n:
        return x[:n]
    return np.pad(x, (0, n - len(x)))


def iter_examples(root: Path, rows: list[dict], channel: int = PREPROCESS["channel"]):
    """Yield (row index, 3 s waveform at 32 kHz), reading and resampling each file once."""
    by_file: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        by_file[r["clip_id"]].append(i)
    for clip_id, idxs in by_file.items():
        x, sr = read_mono(Path(root) / clip_id, channel)
        y = resample(x, sr)
        for i in idxs:
            start = int(round(float(rows[i]["offset_s"]) * SAMPLE_RATE))
            yield i, fit_length(y[start:start + CLIP_SAMPLES])


def load_examples(root: Path, rows: list[dict]) -> np.ndarray:
    out = np.zeros((len(rows), CLIP_SAMPLES), np.float32)
    for i, w in iter_examples(root, rows):
        out[i] = w
    return out


def cache_key(manifest_sha256: str, split: str, preprocess: dict) -> str:
    blob = json.dumps({"manifest": manifest_sha256, "split": split, "preprocess": preprocess}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()


def build_cache(manifest: Path, root: Path, cache_dir: Path, split: str,
                expected_sha256: str = MANIFEST_SHA256, progress: bool = False) -> dict:
    """Write (or reuse) the cached waveforms and labels of one split. Returns their paths."""
    rows = [r for r in load_manifest(manifest, expected_sha256) if r["split"] == split]
    if not rows:
        raise ValueError(f"split {split!r} has no rows in {manifest}")
    key = cache_key(expected_sha256, split, PREPROCESS)
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{split}_{key[:12]}"
    paths = {
        "waves": cache_dir / f"{stem}_waves.npy",
        "labels": cache_dir / f"{stem}_labels.npy",
        "meta": cache_dir / f"{stem}_meta.json",
    }
    if all(p.exists() for p in paths.values()):
        meta = json.loads(paths["meta"].read_text(encoding="utf-8"))
        if meta.get("key") == key and meta.get("complete"):
            return {**paths, "key": key, "reused": True}

    tmp = paths["waves"].with_suffix(".tmp.npy")
    waves = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float32, shape=(len(rows), CLIP_SAMPLES))
    it = iter_examples(root, rows)
    if progress:
        from tqdm import tqdm
        it = tqdm(it, total=len(rows), desc=f"cache {split}")
    for i, w in it:
        waves[i] = w
    waves.flush()
    del waves
    os.replace(tmp, paths["waves"])
    np.save(paths["labels"], np.array([int(r["label"]) for r in rows], np.int64))
    meta = {
        "key": key,
        "complete": True,
        "split": split,
        "manifest_sha256": expected_sha256,
        "preprocess": PREPROCESS,
        "examples": len(rows),
        "rows": [{"clip_id": r["clip_id"], "offset_s": r["offset_s"]} for r in rows],
    }
    paths["meta"].write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return {**paths, "key": key, "reused": False}


class WaveformDataset(Dataset):
    """(waveform float32 (96000,), label float32: a scalar, or one value per output) from a cache.

    augment=True applies a random circular time shift (training only). Each
    DataLoader worker gets its own seeded generator.
    """

    def __init__(self, cache: dict, augment: bool = False, seed: int = 0):
        self.waves_path = Path(cache["waves"])
        self.labels = np.load(cache["labels"])
        # Optional: example i reads cached row index[i] (a relabeled subset, e.g. stage2.py).
        self.index = np.load(cache["index"]) if cache.get("index") is not None else None
        self.augment = augment
        self.seed = seed
        self._waves = None
        self._rng = None

    def __getstate__(self):
        # Pickled for DataLoader workers: send the path, not the memory-mapped audio.
        return {**self.__dict__, "_waves": None, "_rng": None}

    @property
    def waves(self) -> np.ndarray:
        if self._waves is None:
            self._waves = np.load(self.waves_path, mmap_mode="r")
        return self._waves

    def __len__(self) -> int:
        return len(self.labels)

    def _generator(self) -> np.random.Generator:
        if self._rng is None:
            info = get_worker_info()
            self._rng = np.random.default_rng([self.seed, info.id if info else 0])
        return self._rng

    def __getitem__(self, i: int):
        x = np.array(self.waves[i if self.index is None else self.index[i]], dtype=np.float32)
        if self.augment:
            x = np.roll(x, int(self._generator().integers(0, len(x))))
        return torch.from_numpy(x), torch.as_tensor(self.labels[i], dtype=torch.float32)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    args = ap.parse_args()
    for split in args.splits:
        out = build_cache(MANIFEST, DATA_ROOT, CACHE_DIR, split, progress=True)
        n = len(np.load(out["labels"]))
        print(f"{split}: {n} examples, {'reused' if out['reused'] else 'built'} {out['waves'].name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
