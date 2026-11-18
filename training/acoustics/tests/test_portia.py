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


def test_breakdown_reports_large_craft_recall_by_class_ship_and_distance(tmp_path, monkeypatch):
    import json
    sel = pd.DataFrame({"window_id": ["a.wav", "b.wav", "c.wav", "d.wav"], "split": "val",
                        "primary_class": ["cargo", "cargo", "tug", "tug"], "primary_dist": [0.2, 0.8, 0.3, 0.9],
                        "primary_mmsi": [1.0, 1.0, 2.0, 2.0], "start_utc": "2025-05-16 10:00:00+00:00"})
    sel.to_csv(tmp_path / "sel.csv", index=False)
    monkeypatch.setattr(portia, "SELECTION_CSV", tmp_path / "sel.csv")
    pd.DataFrame({"clip_id": ["q1.wav", "a.wav", "b.wav", "c.wav", "d.wav"], "offset_s": "0.0",
                  "label_small_craft": [1, -1, -1, -1, -1], "label_large_craft": [0, 1, 1, 1, 1],
                  "score_small_craft": 0.5, "score_large_craft": [0.9, 0.9, 0.1, 0.9, 0.9]}
                 ).to_csv(tmp_path / "val_scores.csv", index=False)
    (tmp_path / "record.json").write_text(json.dumps(
        {"run_id": "r", "selection": {"threshold": {"small_craft": 0.5, "large_craft": 0.5}}}), encoding="utf-8")
    out = json.loads(portia.breakdown(tmp_path, "val").read_text(encoding="utf-8"))
    assert out["windows"] == 4 and out["large_craft_recall"]["accuracy"] == 0.75
    assert out["by_class"]["cargo"]["accuracy"] == 0.5 and out["by_class"]["tug"]["accuracy"] == 1.0
    assert out["by_ship"]["1"]["accuracy"] == 0.5 and out["ships"] == 2
    assert out["by_distance_km"]["0.5-1.0"]["clips"] == 2


# --- fetching single members of the split archive by byte range ---------------------------

def _zip_bytes(members: dict, force_zip64: bool = False) -> bytes:
    import io
    import zipfile
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("audio/", b"")
        for name, data in members.items():
            with z.open(name, "w", force_zip64=force_zip64) as f:
                f.write(data)
    return buf.getvalue()


@pytest.mark.parametrize("force_zip64", [False, True])
def test_central_directory_lists_members_with_offsets_and_crc(force_zip64):
    import zlib
    data = {"audio/a.wav": b"A" * 5000, "audio/b.wav": bytes(range(256)) * 40}
    raw = _zip_bytes(data, force_zip64)
    cd_off, cd_size = portia.find_central_directory(raw[-65536:], len(raw))
    entries = portia.parse_central_directory(raw[cd_off:cd_off + cd_size])
    assert set(entries) == {"a.wav", "b.wav"}  # directories are skipped, keyed by base name
    e = entries["b.wav"]
    assert e["disk"] == 0 and e["crc"] == zlib.crc32(data["audio/b.wav"]) and e["usize"] == 10240


def test_read_range_crosses_part_boundaries():
    blob = bytes(range(256)) * 4
    parts = [blob[:100], blob[100:700], blob[700:]]
    reader = portia.PartReader([len(p) for p in parts], lambda i, a, b: parts[i][a:b + 1])
    assert reader.read(0, 95, 10) == blob[95:105]          # disk 0 offset 95 runs into part 1
    assert reader.read(1, 650, 120) == blob[750:870]       # disk 1 offset 650 runs into part 2
    assert reader.read(2, 0, 5) == blob[700:705]


def test_fetch_member_unpacks_and_checks_crc_across_parts(tmp_path):
    data = {"audio/a.wav": b"A" * 5000, "audio/b.wav": bytes(range(256)) * 40}
    raw = _zip_bytes(data)
    cd_off, cd_size = portia.find_central_directory(raw[-65536:], len(raw))
    entries = portia.parse_central_directory(raw[cd_off:cd_off + cd_size])
    cut = entries["b.wav"]["offset"] + 20          # split inside b.wav's local header
    parts = [raw[:cut], raw[cut:]]
    reader = portia.PartReader([len(p) for p in parts], lambda i, a, b: parts[i][a:b + 1])
    out = portia.fetch_member(reader, entries["b.wav"], tmp_path / "b.wav")
    assert out.read_bytes() == data["audio/b.wav"]
    bad = {**entries["a.wav"], "crc": entries["a.wav"]["crc"] ^ 1}
    with pytest.raises(ValueError, match="CRC"):
        portia.fetch_member(reader, bad, tmp_path / "a.wav")
    assert not (tmp_path / "a.wav").exists()


def test_channel_check_counts_clipped_samples_per_channel(tmp_path):
    x = np.zeros((96000, 4), np.float32)
    x[:960, 0] = 1.0       # 1% clipped on channel 0
    x[:, 2] = 0.1
    sf.write(tmp_path / "w.wav", x, 32000, subtype="FLOAT")
    rows = portia.channel_stats(tmp_path / "w.wav")
    assert rows[0]["clip_share"] == pytest.approx(0.01) and rows[2]["clip_share"] == 0.0
    assert rows[2]["rms_dbfs"] == pytest.approx(-20.0, abs=0.01) and set(rows) == {0, 2, 3}


def test_build_cache_leaves_out_windows_that_are_not_3_s(tmp_path):
    import json
    x = np.zeros((96000, 4), np.float32)
    sf.write(tmp_path / "a.wav", x + 0.1, 32000, subtype="FLOAT")
    sf.write(tmp_path / "short.wav", x[:64000], 32000, subtype="FLOAT")
    sf.write(tmp_path / "b.wav", x + 0.2, 32000, subtype="FLOAT")
    sel = pd.DataFrame({"window_id": ["a.wav", "short.wav", "b.wav"], "split": "val",
                        "primary_class": "cargo", "primary_dist": 0.5, "primary_mmsi": 1.0})
    c = portia.build_cache(sel, "val", wav_dir=tmp_path, cache_dir=tmp_path / "cache")
    waves = np.load(c["waves"])
    assert waves.shape == (2, 96000) and np.allclose(waves[1], 0.2)
    meta = json.loads(c["meta"].read_text(encoding="utf-8"))
    assert [r["clip_id"] for r in meta["rows"]] == ["a.wav", "b.wav"]
    assert meta["left_out"] == [{"window_id": "short.wav", "reason": "64000 samples, expected 96000"}]
    assert np.load(c["labels"]).shape == (2, 2)


def test_detection_selection_is_balanced_spread_over_days_and_keeps_vessels_close():
    rows = []
    for day in range(4):
        for i in range(30):
            rows.append({"window_id": f"bg{day}_{i}.wav", "start_utc": f"2025-05-1{day} 10:{i:02d}:00+00:00",
                         "label_vessel": 0, "primary_dist": None})
            rows.append({"window_id": f"v{day}_{i}.wav", "start_utc": f"2025-05-1{day} 11:{i:02d}:00+00:00",
                         "label_vessel": 1, "primary_dist": 0.5 if i % 2 else 1.5})
    sel = portia.select_detection(pd.DataFrame(rows), n_per_class=20, seed=0)
    assert sel["label_vessel"].value_counts().to_dict() == {0: 20, 1: 20}
    assert (sel.loc[sel["label_vessel"] == 1, "primary_dist"] <= 1.0).all()
    assert sel.groupby("label_vessel")["day"].nunique().min() == 4          # every day represented
    pd.testing.assert_frame_equal(sel, portia.select_detection(pd.DataFrame(rows), n_per_class=20, seed=0))
