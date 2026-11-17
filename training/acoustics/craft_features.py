"""Stage 2 physics features shared by training (stage2_cv.py) and the KRAKEN stage 2 package.

DEMON: band-pass, Hilbert envelope, spectrum of the envelope (propeller and shaft rates).
LOFAR: low-frequency spectrum shape and tonality. Both work on 3 s windows at 32 kHz, are
level-independent, and need only numpy and scipy (copied into the package unchanged).
"""
from __future__ import annotations

import numpy as np


RATE = 32000
DEMON_BANDS = ((1000, 3000), (3000, 7000), (7000, 15000))
DEMON_ENV_RATE = 1000           # envelope sampled at 1 kHz: modulation rates up to 500 Hz
DEMON_EDGES = np.geomspace(0.5, 400, 33)   # 32 log-spaced bins from 0.5 to 400 Hz


def demon_spectrum(x: np.ndarray, band: tuple, rate: int = RATE) -> tuple[np.ndarray, np.ndarray]:
    """DEMON: band-pass, Hilbert envelope, decimate to 1 kHz, power spectrum of the envelope.
    Returns (power (b, f), freqs (f,)); 3 s gives 0.33 Hz resolution."""
    from scipy import signal
    sos = signal.butter(4, band, btype="bandpass", fs=rate, output="sos")
    env = np.abs(signal.hilbert(signal.sosfiltfilt(sos, x, axis=1), axis=1))
    env = signal.resample_poly(env, 1, rate // DEMON_ENV_RATE, axis=1)
    env = env - env.mean(axis=1, keepdims=True)
    win = np.hanning(env.shape[1])
    power = np.abs(np.fft.rfft(env * win, axis=1)) ** 2
    return power, np.fft.rfftfreq(env.shape[1], 1 / DEMON_ENV_RATE)


def _rms_normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, np.float64)
    return x / (np.sqrt((x ** 2).mean(axis=1, keepdims=True)) + 1e-12)


def demon_features(x: np.ndarray) -> np.ndarray:
    """Per band: envelope power in 32 log bins (0.5-400 Hz) as log shares of the total, and the
    modulation depth (envelope std / mean). Level-independent."""
    from scipy import signal
    x = _rms_normalize(x)
    feats = []
    for band in DEMON_BANDS:
        power, freqs = demon_spectrum(x, band)
        idx = np.digitize(freqs, DEMON_EDGES) - 1
        binned = np.stack([power[:, idx == i].mean(axis=1) if (idx == i).any() else np.zeros(len(x))
                           for i in range(len(DEMON_EDGES) - 1)], axis=1)
        share = binned / (binned.sum(axis=1, keepdims=True) + 1e-20)
        sos = signal.butter(4, band, btype="bandpass", fs=RATE, output="sos")
        env = np.abs(signal.hilbert(signal.sosfiltfilt(sos, x, axis=1), axis=1))
        depth = env.std(axis=1) / (env.mean(axis=1) + 1e-12)
        feats += [np.log10(share + 1e-12), depth[:, None]]
    return np.concatenate(feats, axis=1)


LOFAR_EDGES = np.geomspace(20, 1000, 25)    # 24 log bins
LOFAR_TONAL_BANDS = ((20, 100), (100, 300), (300, 1000))


def lofar_features(x: np.ndarray) -> np.ndarray:
    """Low-frequency spectrum (Welch, 3.9 Hz bins): log power in 24 log bins (20 Hz-1 kHz) relative
    to their mean, and tonality (peak / median, dB) in 3 bands. Level-independent. Below 1 kHz the
    hydrophone response is uncalibrated, so these are shapes, not levels."""
    from scipy import signal
    x = _rms_normalize(x)
    freqs, psd = signal.welch(x, fs=RATE, nperseg=8192, axis=1)
    idx = np.digitize(freqs, LOFAR_EDGES) - 1
    binned = np.stack([psd[:, idx == i].mean(axis=1) for i in range(len(LOFAR_EDGES) - 1)], axis=1)
    logb = np.log10(binned + 1e-20)
    logb -= logb.mean(axis=1, keepdims=True)
    tonal = [10 * np.log10(psd[:, (freqs >= a) & (freqs < b)].max(axis=1) /
                           (np.median(psd[:, (freqs >= a) & (freqs < b)], axis=1) + 1e-20) + 1e-20)
             for a, b in LOFAR_TONAL_BANDS]
    return np.concatenate([logb, np.stack(tonal, axis=1)], axis=1)


def physics_features(x: np.ndarray) -> np.ndarray:
    """DEMON then LOFAR features, side by side (the order training uses)."""
    return np.concatenate([demon_features(x), lofar_features(x)], axis=1)
