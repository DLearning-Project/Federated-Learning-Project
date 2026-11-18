"""Tests for stage1_cv.py: PORTIA detection windows and the cross-site scoring."""
import numpy as np
import pandas as pd
import soundfile as sf

import stage1_cv


def test_portia_detection_windows_skip_ones_that_are_not_3_s(tmp_path):
    x = np.zeros((96000, 4), np.float32)
    x[:, 0] = 0.1
    sf.write(tmp_path / "a.wav", x, 32000, subtype="FLOAT")
    sf.write(tmp_path / "b.wav", x[:64000], 32000, subtype="FLOAT")
    sel = pd.DataFrame({"window_id": ["a.wav", "b.wav"], "label_vessel": [1, 0], "day": ["d1", "d1"]})
    waves, labels, kept = stage1_cv.portia_windows(sel, tmp_path)
    assert waves.shape == (1, 96000) and labels.tolist() == [1] and kept == ["a.wav"]
    assert np.allclose(waves[0], 0.1)


def test_scores_report_auc_and_balanced_accuracy():
    y = np.array([0, 0, 1, 1])
    m = stage1_cv.scores(y, np.array([0.1, 0.6, 0.7, 0.9]), threshold=0.5)
    assert m["roc_auc"] == 1.0 and m["vessel_recall"] == 1.0 and m["background_recall"] == 0.5
    assert m["balanced_accuracy"] == 0.75
