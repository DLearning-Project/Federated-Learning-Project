"""Tests for breakdown.py: per-file false alarms and per-distance recall from a scores table."""
import pandas as pd
import pytest

import breakdown


@pytest.fixture
def table():
    return pd.DataFrame({
        "clip_id": ["n/DATA1.WAV"] * 4 + ["n/DATA2.WAV"] * 2 + ["s/a.wav", "s/b.wav", "s/c.wav"],
        "label": [0, 0, 0, 0, 0, 0, 1, 1, 1],
        "score": [0.9, 0.1, 0.8, 0.2, 0.1, 0.1, 0.95, 0.4, 0.7],
        "closest_distance": [None] * 6 + ["N", "F", "F"],
        "all_far_weak": [None] * 6 + [False, True, False],
    })


def test_false_alarms_per_background_file(table):
    out = breakdown.false_alarms_by_file(table, threshold=0.5)
    assert out == {"n/DATA1.WAV": {"windows": 4, "false_alarm_share": 0.5},
                   "n/DATA2.WAV": {"windows": 2, "false_alarm_share": 0.0}}


def test_recall_by_distance_and_far_weak(table):
    out = breakdown.vessel_recall(table, threshold=0.5)
    assert out["by_closest_distance"] == {"F": {"clips": 2, "recall": 0.5}, "N": {"clips": 1, "recall": 1.0}}
    assert out["all_far_weak"] == {"clips": 1, "recall": 0.0}


def test_score_quantiles_per_class(table):
    q = breakdown.score_quantiles(table)
    assert set(q) == {"no_vessel", "vessel"}
    assert q["vessel"]["p50"] == pytest.approx(0.7)
