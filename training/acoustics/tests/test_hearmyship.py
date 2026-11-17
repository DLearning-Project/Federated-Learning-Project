"""Tests for hearmyship.py: labels from measured length, windows around the closest approach, table."""
import numpy as np
import pytest
import soundfile as sf

import hearmyship


@pytest.mark.parametrize("category, length, expected", [
    ("Motorboat", 7.0, (1, 0)),
    ("Motorboat", 14.0, (0, 1)),          # a 14 m motorboat is large craft by the 12 m rule
    ("Fishing Vessel", 9.0, (1, 0)),
    ("Tour boat", 11.9, (1, 0)),
    ("Sailboat", 10.0, None),             # sailboats are left out at any length
    ("Sailboat", 13.0, None),
    ("Ferry", 40.0, (0, 1)),
    ("Yacht", 12.0, (0, 1)),              # 12 m exactly is large
])
def test_labels_follow_the_measured_length(category, length, expected):
    assert hearmyship.craft_labels(category, length) == expected


def test_windows_are_centred_on_the_closest_approach():
    rate = 32000
    x = np.arange(20 * rate, dtype=np.float32)
    w = hearmyship.cpa_windows(x, rate)
    assert w.shape == (6, 3 * rate)
    assert w[0, 0] == 1 * rate and w[-1, -1] == 19 * rate - 1     # the middle 18 s


def test_short_recordings_give_the_windows_that_fit():
    rate = 32000
    w = hearmyship.cpa_windows(np.zeros(8 * rate, np.float32), rate)
    assert w.shape == (2, 3 * rate)                                 # 6 s centred on the middle


def test_table_has_one_row_per_vessel_with_day_and_labels(tmp_path):
    vessels = [{"id": 1, "category": "Motorboat", "subcategory": "Motor boat-Outboard engine", "length": 6.5,
                "speed": 5.0, "time": "2023-08-02T08:59:55.000Z",
                "sound": "\\data\\sounds-and-images\\Motor Boats\\M_1\\M_1_20secCPA.wav"},
               {"id": 2, "category": "Ferry", "subcategory": "Ferry", "length": 40.0, "speed": 8.0,
                "time": "2023-08-03T10:00:00.000Z", "sound": "\\data\\sounds-and-images\\Ferry\\F_2\\F_2_20secCPA.wav"}]
    vessels.append({"id": 3, "category": "Sailboat", "subcategory": "Sailboat-Modern Monohull", "length": 9.0,
                    "speed": 4.0, "time": "2023-08-03T11:00:00.000Z",
                    "sound": "\\data\\sounds-and-images\\Sail Boat (with motor)\\S_3\\S_3_20secCPA.wav"})
    t = hearmyship.vessel_table(vessels)
    assert t["file"].tolist() == ["M_1_20secCPA.wav", "F_2_20secCPA.wav"]
    assert t["day"].tolist() == ["2023-08-02", "2023-08-03"]
    assert t[["small", "large"]].values.tolist() == [[1, 0], [0, 1]]


def test_load_resamples_48k_to_32k(tmp_path):
    x = np.random.default_rng(0).standard_normal(20 * 48000).astype(np.float32) * 0.1
    sf.write(tmp_path / "a.wav", x, 48000, subtype="PCM_24")
    y = hearmyship.load_32k(tmp_path / "a.wav")
    assert y.dtype == np.float32 and abs(len(y) - 20 * 32000) <= 1
