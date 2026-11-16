"""Tests for portia.py: selection, split by ship, per-ship cap, craft labels, WAV reading."""
import numpy as np
import pandas as pd
import pytest
import soundfile as sf

import portia


def table(rows):
    """rows: (window_id, minute, class, dist_km, mmsi)."""
    return pd.DataFrame([{"window_id": w, "start_utc": f"2025-05-16 10:{m:02d}:00+00:00", "label_vessel": 1,
                          "n_vessels": 1, "primary_class": c, "primary_dist": d, "primary_mmsi": float(s)}
                         for w, m, c, d, s in rows])


def test_select_keeps_large_classes_within_the_distance():
    t = table([("a.wav", 0, "cargo", 0.5, 1), ("b.wav", 1, "pilot", 0.2, 2), ("c.wav", 2, "tug", 1.2, 3),
               ("d.wav", 3, "tanker", 1.0, 4), ("e.wav", 4, "support", 0.1, 5), ("f.wav", 5, "passenger", 0.9, 6)])
    assert portia.select(t)["window_id"].tolist() == ["a.wav", "d.wav", "f.wav"]


def test_cap_spreads_evenly_over_each_ships_time():
    t = table([(f"w{i:02d}.wav", i, "cargo", 0.5, 1) for i in range(10)] + [("x.wav", 30, "cargo", 0.5, 2)])
    kept = portia.cap_per_ship(t, cap=4)
    assert kept[kept["primary_mmsi"] == 1]["window_id"].tolist() == ["w00.wav", "w03.wav", "w06.wav", "w09.wav"]
    assert (kept["primary_mmsi"] == 2).sum() == 1


def test_split_puts_each_ship_in_one_split_and_balances_each_class():
    rows = []
    for ship in range(10):
        rows += [(f"s{ship}_{i}.wav", i, "cargo", 0.5, ship) for i in range(10)]
    for ship in range(10, 13):
        rows += [(f"s{ship}_{i}.wav", i, "tug", 0.5, ship) for i in range(10)]
    t = table(rows)
    s = portia.split_by_ship(t, shares={"train": 0.7, "val": 0.15, "test": 0.15}, seed=0)
    assert s.groupby("primary_mmsi")["split"].nunique().max() == 1
    cargo = s[s["primary_class"] == "cargo"].drop_duplicates("primary_mmsi")["split"].value_counts().to_dict()
    assert cargo["train"] >= 6 and cargo.get("val", 0) >= 1 and cargo.get("test", 0) >= 1
    tug = s[s["primary_class"] == "tug"].drop_duplicates("primary_mmsi")["split"].value_counts().to_dict()
    assert tug == {"train": 1, "val": 1, "test": 1}  # with 3 ships, one each
    # same inputs, same answer
    pd.testing.assert_frame_equal(s, portia.split_by_ship(t, shares={"train": 0.7, "val": 0.15, "test": 0.15}, seed=0))


def test_a_ship_with_two_classes_fails_loudly():
    t = table([("a.wav", 0, "cargo", 0.5, 1), ("b.wav", 1, "tug", 0.5, 1)])
    with pytest.raises(ValueError, match="more than one class"):
        portia.split_by_ship(t, shares={"train": 0.7, "val": 0.15, "test": 0.15}, seed=0)


def test_craft_labels_are_large_yes_small_masked():
    assert portia.craft_labels(3).tolist() == [[-1, 1]] * 3


def test_read_window_takes_channel_0_and_checks_rate_and_length(tmp_path):
    x = np.random.default_rng(0).standard_normal((96000, 4)).astype(np.float32) * 0.1
    sf.write(tmp_path / "w.wav", x, 32000, subtype="PCM_16")
    got = portia.read_window(tmp_path / "w.wav")
    assert got.dtype == np.float32 and got.shape == (96000,)
    np.testing.assert_allclose(got, x[:, 0], atol=1 / 32768)
    sf.write(tmp_path / "bad.wav", x[:1000], 32000)
    with pytest.raises(ValueError, match="96000"):
        portia.read_window(tmp_path / "bad.wav")
    sf.write(tmp_path / "sr.wav", x, 48000)
    with pytest.raises(ValueError, match="32000"):
        portia.read_window(tmp_path / "sr.wav")
