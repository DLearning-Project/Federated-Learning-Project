"""Tests for stage2_finetune.py: the early-stopping days come from the training days only."""
import numpy as np
import pandas as pd

import stage2_finetune


def test_inner_split_takes_whole_days_from_the_training_part_only():
    t = pd.DataFrame({"group": [f"d{i // 10}" for i in range(200)], "small": [(i // 10) % 2 for i in range(200)]})
    train_idx = np.arange(0, 160)
    fit_idx, stop_idx = stage2_finetune.inner_split(t, train_idx, share=0.2, seed=0)
    assert set(fit_idx) | set(stop_idx) == set(train_idx) and not set(fit_idx) & set(stop_idx)
    assert not set(t.loc[fit_idx, "group"]) & set(t.loc[stop_idx, "group"])
    assert 0.1 <= len(stop_idx) / len(train_idx) <= 0.35
    assert set(t.loc[stop_idx, "small"]) == {0, 1}


def test_window_dataset_reads_the_given_rows_with_their_labels(tmp_path):
    waves = np.arange(5 * 8, dtype=np.float32).reshape(5, 8)
    np.save(tmp_path / "w.npy", waves)
    ds = stage2_finetune.Windows(tmp_path / "w.npy", np.array([4, 1]), np.array([[1, 0], [0, 1]]))
    x, y = ds[0]
    assert x.tolist() == waves[4].tolist() and y.tolist() == [1.0, 0.0]
    assert len(ds) == 2
