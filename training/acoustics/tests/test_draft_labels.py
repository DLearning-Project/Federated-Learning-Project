"""Tests for draft_labels.py: span merging and the two per-second features (no audio files)."""
import numpy as np

import draft_labels as dl


def test_segments_bridges_short_gaps_and_drops_short_runs():
    flags = np.array([0, 1, 1, 1, 1, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0], bool)
    # 1-5 and 7-9 merge across a 2 s gap; 13-15 is only 2 s long and is dropped
    assert dl.segments(flags, gap=3, min_len=3) == [(1, 9)]


def test_segments_keeps_a_run_at_the_end_of_the_file():
    assert dl.segments(np.array([0, 0, 0, 0, 1, 1, 1], bool), gap=1, min_len=3) == [(4, 7)]


def _spectra(seconds, tone_hz=(), tone_secs=(), hum_hz=(), loud_secs=()):
    f = dl.freqs()
    rng = np.random.default_rng(0)
    P = rng.exponential(1.0, (seconds, len(f))).astype(np.float32) * 1e-6
    for hz in hum_hz:
        P[:, np.argmin(abs(f - hz))] *= 1000
    for s in tone_secs:
        for hz in tone_hz:
            P[s, np.argmin(abs(f - hz))] *= 1000
    for s in loud_secs:
        P[s] *= 100
    return P, f


def test_tones_counts_engine_lines_but_not_constant_hum():
    P, f = _spectra(100, tone_hz=(120, 240, 360, 480), tone_secs=range(40, 60), hum_hz=(150, 250))
    _, tones = dl.features(P, f)
    assert tones[45:55].min() >= 4      # the four engine lines
    assert tones[:30].max() == 0        # hum alone does not count


def test_loudness_is_relative_to_the_quiet_background():
    P, f = _spectra(100, loud_secs=range(50, 70))
    loud, _ = dl.features(P, f)
    assert loud[55:65].min() > 15 and abs(np.median(loud[:40])) < 2
    assert dl.draft(loud, np.zeros(100, int))[0][:2] == (50, 70)
