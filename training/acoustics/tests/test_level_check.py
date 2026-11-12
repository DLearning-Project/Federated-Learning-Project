"""Tests for level_check.py: RMS level per clip and the level-only classifier."""
import numpy as np
import pytest

import level_check


def test_rms_dbfs_of_a_sine():
    t = np.arange(96_000) / 32_000
    waves = np.stack([0.1 * np.sin(2 * np.pi * 1000 * t), 0.01 * np.sin(2 * np.pi * 1000 * t)]).astype(np.float32)
    db = level_check.rms_dbfs(waves, chunk=1)
    np.testing.assert_allclose(db, [20 * np.log10(0.1 / np.sqrt(2)), 20 * np.log10(0.01 / np.sqrt(2))], atol=1e-3)


def test_rms_dbfs_of_silence_is_finite():
    assert np.isfinite(level_check.rms_dbfs(np.zeros((1, 100), np.float32))).all()


def test_level_classifier_separates_levels_that_differ():
    rng = np.random.default_rng(0)
    train_db = np.concatenate([rng.normal(-60, 2, 200), rng.normal(-40, 2, 200)])
    train_y = np.repeat([0, 1], 200)
    val_db = np.concatenate([rng.normal(-60, 2, 50), rng.normal(-40, 2, 50)])
    val_y = np.repeat([0, 1], 50)
    out = level_check.level_only_classifier(train_db, train_y, val_db, val_y)
    assert out["val"]["roc_auc"] > 0.99
    assert out["val"]["balanced_accuracy"] > 0.95


def test_level_classifier_is_chance_when_levels_match():
    rng = np.random.default_rng(1)
    db = rng.normal(-50, 3, 2000)
    y = rng.integers(0, 2, 2000)
    out = level_check.level_only_classifier(db[:1000], y[:1000], db[1000:], y[1000:])
    assert out["val"]["roc_auc"] == pytest.approx(0.5, abs=0.06)
