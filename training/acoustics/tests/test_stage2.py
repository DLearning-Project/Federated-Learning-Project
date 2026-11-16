"""Tests for stage2.py: motorboat / other labels from QiandaoEar22 source names, and the relabeled view."""
import json

import numpy as np
import pytest

import dataset
import stage2


@pytest.mark.parametrize("sources, expected", [
    ("SpeedBoat:N:S", ("motorboat", "motorboat")),
    ("FishBoat:M:W&MotorBoat:F:W", ("motorboat", "motorboat")),
    ("KaiYuan:M:W&Cargo:F:W", ("other", "other")),
    ("KaiYan:N:S", ("other", "other")),                           # typo of KaiYuan in the dataset
    ("SpeedBoat:N:S&ArtificialSignals", ("motorboat", "motorboat")),  # non-vessel sources are ignored
    ("SpeedBoat:N:S&KaiYuan:F:W", (None, "mixed")),
    ("QianDao:N:S&SpeedBoat:F:W", (None, "unknown_size")),
    ("No7", (None, "unknown_size")),                              # bare name, no distance
    ("SpeedBoat:N:S&UUV:F:W", (None, "uuv")),
    ("Car:F:W", (None, "no_vessel_source")),
])
def test_clip_class_follows_the_12_m_mapping(sources, expected):
    assert stage2.clip_class(sources) == expected


def test_an_unmapped_name_fails_loudly():
    with pytest.raises(KeyError, match="Banana"):
        stage2.clip_class("Banana:N:S")


def test_relabel_keeps_vessel_clips_of_one_class_in_cache_order():
    meta_rows = [{"clip_id": c, "offset_s": "0.0"} for c in ("a", "noise", "b", "c", "d")]
    manifest = [
        {"clip_id": "a", "offset_s": "0.0", "label": "1", "sources": "SpeedBoat:N:S"},
        {"clip_id": "noise", "offset_s": "0.0", "label": "0", "sources": ""},
        {"clip_id": "b", "offset_s": "0.0", "label": "1", "sources": "QianDao:N:S"},
        {"clip_id": "c", "offset_s": "0.0", "label": "1", "sources": "Cargo:M:W"},
        {"clip_id": "d", "offset_s": "0.0", "label": "1", "sources": "SpeedBoat:N:S&Cargo:M:W"},
    ]
    index, labels, counts = stage2.relabel(meta_rows, manifest)
    assert index.tolist() == [0, 3]
    assert labels.tolist() == [1, 0]
    assert counts == {"motorboat": 1, "other": 1, "unknown_size": 1, "mixed": 1, "no_vessel_window": 1}


def test_dataset_with_an_index_reads_the_mapped_rows(tmp_path):
    waves = np.arange(4 * dataset.CLIP_SAMPLES, dtype=np.float32).reshape(4, -1)
    np.save(tmp_path / "w.npy", waves)
    np.save(tmp_path / "l.npy", np.array([1, 0], np.int64))
    np.save(tmp_path / "i.npy", np.array([3, 1], np.int64))
    ds = dataset.WaveformDataset({"waves": tmp_path / "w.npy", "labels": tmp_path / "l.npy",
                                  "index": tmp_path / "i.npy"})
    assert len(ds) == 2
    x, y = ds[0]
    np.testing.assert_array_equal(x.numpy(), waves[3])
    assert float(y) == 1.0
    np.testing.assert_array_equal(ds[1][0].numpy(), waves[1])


def test_build_view_writes_labels_index_and_meta(tmp_path):
    base = {"waves": tmp_path / "train_x_waves.npy", "meta": tmp_path / "train_x_meta.json", "key": "k" * 64}
    rows = [{"clip_id": "a", "offset_s": "0.0"}, {"clip_id": "c", "offset_s": "0.0"}]
    (tmp_path / "train_x_meta.json").write_text(json.dumps({"rows": rows}), encoding="utf-8")
    manifest = [{"clip_id": "a", "offset_s": "0.0", "label": "1", "sources": "Cargo:N:S", "split": "train"},
                {"clip_id": "c", "offset_s": "0.0", "label": "1", "sources": "SpeedBoat:N:S", "split": "train"}]
    view = stage2.build_view(base, manifest, tmp_path)
    assert np.load(view["labels"]).tolist() == [0, 1]
    assert np.load(view["index"]).tolist() == [0, 1]
    assert json.loads(view["meta"].read_text(encoding="utf-8"))["rows"] == rows
    assert view["waves"] == base["waves"] and view["counts"]["motorboat"] == 1
