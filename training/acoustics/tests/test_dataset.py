"""Tests for dataset.py: manifest check, resampling, window cutting, cache, Dataset.

All audio here is synthetic and written to a temporary folder.
"""
import csv
import hashlib

import numpy as np
import pytest
import soundfile as sf
import torch

import dataset

SR_IN = 52_734
SR = 32_000
N = 96_000  # 3 s at 32 kHz

FIELDS = ["clip_id", "sha256", "offset_s", "duration_s", "label", "label_name", "group",
          "recording", "split", "closest_distance", "all_far_weak", "multi", "sources"]


def tone(freq: float, seconds: float, sr: int, amp: float = 0.1) -> np.ndarray:
    t = np.arange(int(round(seconds * sr))) / sr
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def peak_hz(x: np.ndarray, sr: int) -> float:
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    return np.argmax(spec) * sr / len(x)


def write_manifest(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in FIELDS})
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def tiny_data(tmp_path):
    """Two 3 s ship clips (1 kHz, 2 kHz) and one 9 s background file whose
    three 3 s windows hold 500 Hz, 3 kHz and 6 kHz tones."""
    root = tmp_path / "audio"
    (root / "ship").mkdir(parents=True)
    (root / "noise").mkdir()
    sf.write(root / "ship/a.wav", tone(1000, 3.0, SR_IN), SR_IN, subtype="FLOAT")
    sf.write(root / "ship/b.wav", tone(2000, 3.0, SR_IN), SR_IN, subtype="FLOAT")
    bg = np.concatenate([tone(f, 3.0, SR_IN, 0.05) for f in (500, 3000, 6000)])
    sf.write(root / "noise/DATA0001.WAV", bg, SR_IN, subtype="PCM_24")
    rows = [
        {"clip_id": "ship/a.wav", "offset_s": "0.0", "duration_s": "3.0", "label": "1", "split": "train"},
        {"clip_id": "noise/DATA0001.WAV", "offset_s": "0.0", "duration_s": "3.0", "label": "0", "split": "train"},
        {"clip_id": "noise/DATA0001.WAV", "offset_s": "3.0", "duration_s": "3.0", "label": "0", "split": "train"},
        {"clip_id": "noise/DATA0001.WAV", "offset_s": "6.0", "duration_s": "3.0", "label": "0", "split": "val"},
        {"clip_id": "ship/b.wav", "offset_s": "0.0", "duration_s": "3.0", "label": "1", "split": "val"},
    ]
    manifest = tmp_path / "manifest.csv"
    sha = write_manifest(manifest, rows)
    return {"root": root, "manifest": manifest, "sha": sha, "cache": tmp_path / "cache"}


# --- manifest -----------------------------------------------------------------

def test_load_manifest_rejects_wrong_hash(tiny_data):
    with pytest.raises(ValueError, match="SHA-256"):
        dataset.load_manifest(tiny_data["manifest"], expected_sha256="0" * 64)


def test_load_manifest_returns_rows_for_matching_hash(tiny_data):
    rows = dataset.load_manifest(tiny_data["manifest"], expected_sha256=tiny_data["sha"])
    assert [r["split"] for r in rows] == ["train", "train", "train", "val", "val"]


def test_default_manifest_hash_is_the_recorded_one():
    recorded = (dataset.SPLITS_DIR / "split_manifest.csv.sha256").read_text().split()[0]
    assert dataset.MANIFEST_SHA256 == recorded


# --- audio ----------------------------------------------------------------------

def test_resample_keeps_length_and_frequency():
    y = dataset.resample(tone(1000, 3.0, SR_IN), SR_IN, SR)
    assert y.dtype == np.float32
    assert abs(len(y) - N) <= 1
    assert abs(peak_hz(y, SR) - 1000) < 5


def test_fit_length_pads_and_trims():
    assert len(dataset.fit_length(np.ones(N - 3, np.float32), N)) == N
    assert len(dataset.fit_length(np.ones(N + 3, np.float32), N)) == N
    padded = dataset.fit_length(np.ones(N - 3, np.float32), N)
    assert padded[-1] == 0.0


def test_read_mono_picks_channel(tmp_path):
    stereo = np.stack([tone(1000, 1.0, SR_IN), tone(4000, 1.0, SR_IN)], axis=1)
    sf.write(tmp_path / "s.wav", stereo, SR_IN, subtype="FLOAT")
    x0, sr = dataset.read_mono(tmp_path / "s.wav", channel=0)
    x1, _ = dataset.read_mono(tmp_path / "s.wav", channel=1)
    assert sr == SR_IN and x0.ndim == 1
    assert abs(peak_hz(x0, sr) - 1000) < 5
    assert abs(peak_hz(x1, sr) - 4000) < 5


def test_windows_cut_after_resampling_whole_file(tiny_data):
    rows = dataset.load_manifest(tiny_data["manifest"], expected_sha256=tiny_data["sha"])
    noise_rows = [r for r in rows if r["clip_id"].startswith("noise")]
    waves = dataset.load_examples(tiny_data["root"], noise_rows)
    assert waves.shape == (3, N)
    for w, f in zip(waves, (500, 3000, 6000)):
        assert abs(peak_hz(w, SR) - f) < 5


# --- cache ----------------------------------------------------------------------

def test_build_cache_writes_split_arrays(tiny_data):
    out = dataset.build_cache(tiny_data["manifest"], tiny_data["root"], tiny_data["cache"],
                              split="val", expected_sha256=tiny_data["sha"])
    waves = np.load(out["waves"], mmap_mode="r")
    labels = np.load(out["labels"])
    assert waves.shape == (2, N) and waves.dtype == np.float32
    assert labels.tolist() == [0, 1]
    assert abs(peak_hz(np.asarray(waves[1]), SR) - 2000) < 5


def test_build_cache_reuses_matching_cache(tiny_data):
    args = (tiny_data["manifest"], tiny_data["root"], tiny_data["cache"])
    first = dataset.build_cache(*args, split="val", expected_sha256=tiny_data["sha"])
    mtime = first["waves"].stat().st_mtime_ns
    second = dataset.build_cache(*args, split="val", expected_sha256=tiny_data["sha"])
    assert second["waves"] == first["waves"]
    assert second["waves"].stat().st_mtime_ns == mtime
    assert second["reused"] is True


def test_cache_key_changes_with_settings():
    a = dataset.cache_key("abc", "train", dataset.PREPROCESS)
    b = dataset.cache_key("abc", "train", {**dataset.PREPROCESS, "resampler_quality": "VHQ"})
    c = dataset.cache_key("abd", "train", dataset.PREPROCESS)
    assert len({a, b, c}) == 3


# --- torch Dataset --------------------------------------------------------------

def test_dataset_returns_float32_waveform_and_label(tiny_data):
    out = dataset.build_cache(tiny_data["manifest"], tiny_data["root"], tiny_data["cache"],
                              split="train", expected_sha256=tiny_data["sha"])
    ds = dataset.WaveformDataset(out)
    assert len(ds) == 3
    x, y = ds[0]
    assert x.dtype == torch.float32 and x.shape == (N,)
    assert y.dtype == torch.float32 and y.item() == 1.0
    np.testing.assert_array_equal(x.numpy(), np.load(out["waves"])[0])


def test_dataset_pickles_without_copying_the_audio(tiny_data):
    """DataLoader workers on Windows receive the dataset by pickling it."""
    import pickle
    out = dataset.build_cache(tiny_data["manifest"], tiny_data["root"], tiny_data["cache"],
                              split="train", expected_sha256=tiny_data["sha"])
    ds = dataset.WaveformDataset(out)
    ds[0]  # opens the memmap in this process
    blob = pickle.dumps(ds)
    assert len(blob) < 3 * N  # far smaller than the 3 x 96000 float32 waveforms
    torch.testing.assert_close(pickle.loads(blob)[1][0], ds[1][0])


def test_augment_changes_waveform_only_when_enabled(tiny_data):
    out = dataset.build_cache(tiny_data["manifest"], tiny_data["root"], tiny_data["cache"],
                              split="train", expected_sha256=tiny_data["sha"])
    plain = dataset.WaveformDataset(out)[0][0]
    aug = dataset.WaveformDataset(out, augment=True, seed=1)[0][0]
    aug_again = dataset.WaveformDataset(out, augment=True, seed=1)[0][0]
    assert not torch.equal(plain, aug)
    torch.testing.assert_close(aug, aug_again)
    # gain is bounded by +-6 dB, so the RMS ratio stays within 2x
    ratio = aug.pow(2).mean().sqrt() / plain.pow(2).mean().sqrt()
    assert 0.5 - 1e-3 <= ratio.item() <= 2.0 + 1e-3
