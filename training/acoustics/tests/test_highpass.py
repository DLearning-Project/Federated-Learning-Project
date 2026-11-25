"""infer.highpass (package 1.2.0 on): streaming gives the same output as one pass, and the response is
the one the contract states (-3 dB at 20 Hz, ~0 dB at 50 Hz, strong cut at 5 Hz)."""
import numpy as np

import infer

SPEC = {"order": 4, "cutoff_hz": 20.0}
SR = 48000


def test_block_by_block_with_carried_state_equals_one_pass():
    x = np.random.default_rng(0).standard_normal(SR * 5).astype(np.float32)
    whole = infer.highpass(x, SR, SPEC)
    out, zi = [], None
    for i in range(0, len(x), 7777):  # odd block size, like a node's audio callback
        y, zi = infer.highpass(x[i:i + 7777], SR, SPEC, zi=zi, return_state=True)
        out.append(y)
    assert np.max(np.abs(np.concatenate(out) - whole)) < 1e-5


def gain_db(f):
    t = np.arange(SR * 20) / SR
    x = np.sin(2 * np.pi * f * t).astype(np.float32)
    y = infer.highpass(x, SR, SPEC)[SR * 10:]  # skip the start-up
    return 20 * np.log10(np.sqrt(np.mean(y ** 2)) / np.sqrt(0.5))


def test_response():
    assert abs(gain_db(20) + 3.0) < 0.3
    assert abs(gain_db(50)) < 0.2
    assert gain_db(5) < -40
