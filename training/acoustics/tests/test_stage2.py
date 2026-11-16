"""Tests for stage2.py: motorboat / other labels from QiandaoEar22 source names, and the relabeled view."""
import json

import numpy as np
import pytest

import dataset
import stage2


@pytest.mark.parametrize("sources, expected", [
    ("SpeedBoat:N:S", ("motorboat", "motorboat")),
    ("FishBoat:M:W&MotorBoat:F:W", ("motorboat", "motorboat")),
    ("SpeedBoat:N:S&KaiYuan:F:W", ("motorboat", "motorboat_with_large")),  # small craft present -> motorboat
    ("QianDao:N:S&SpeedBoat:F:W", ("motorboat", "motorboat_with_large")),
    ("SpeedBoat:N:S&UUV:F:W", ("motorboat", "motorboat")),
    ("SpeedBoat:N:S&Unknown:F:W", ("motorboat", "motorboat")),
    ("SpeedBoat:N:S&ArtificialSignals", ("motorboat", "motorboat")),     # non-vessel sources are ignored
    ("KaiYuan:M:W&Cargo:F:W", ("other", "other")),
    ("QianDao:N:S", ("other", "other")),                                 # named ships count as large craft
    ("No7", ("other", "other")),                                         # bare name, no distance
    ("KaiYan:N:S", ("other", "other")),                                  # typo of KaiYuan in the dataset
    ("UUV:N:S", (None, "uuv")),
    ("UUV:N:S&QianDao:M:W", (None, "uuv")),
    ("Unknown:N:S&Cargo:F:W", (None, "unknown_source")),                 # might be a small boat
    ("&Cargo:F:W", (None, "unknown_source")),
    ("Car:F:W", (None, "no_vessel_source")),
])
def test_clip_class_small_craft_present_or_large_craft_only(sources, expected):
    assert stage2.clip_class(sources) == expected


@pytest.mark.parametrize("sources, n", [
    ("SpeedBoat:N:S", 1), ("SpeedBoat:N:S&ArtificialSignals", 1), ("QianDao:N:S&SpeedBoat:F:W", 2),
    ("SpeedBoat:N:S&SpeedBoat:F:W", 2),  # two speedboats are two vessels
])
def test_vessel_count_ignores_non_vessel_sources(sources, n):
    assert stage2.vessel_count(sources) == n


def test_an_unmapped_name_fails_loudly():
    with pytest.raises(KeyError, match="Banana"):
        stage2.clip_class("Banana:N:S")


def test_relabel_keeps_vessel_clips_of_one_class_in_cache_order():
    meta_rows = [{"clip_id": c, "offset_s": "0.0"} for c in ("a", "noise", "b", "c", "d")]
    manifest = [
        {"clip_id": "a", "offset_s": "0.0", "label": "1", "sources": "SpeedBoat:N:S"},
        {"clip_id": "noise", "offset_s": "0.0", "label": "0", "sources": ""},
        {"clip_id": "b", "offset_s": "0.0", "label": "1", "sources": "UUV:N:S"},
        {"clip_id": "c", "offset_s": "0.0", "label": "1", "sources": "Cargo:M:W"},
        {"clip_id": "d", "offset_s": "0.0", "label": "1", "sources": "SpeedBoat:N:S&Cargo:M:W"},
    ]
    index, labels, counts = stage2.relabel(meta_rows, manifest)
    assert index.tolist() == [0, 3, 4]
    assert labels.tolist() == [1, 0, 1]
    assert counts == {"motorboat": 1, "other": 1, "uuv": 1, "motorboat_with_large": 1, "no_vessel_window": 1}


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


def test_groups_describe_who_is_closest():
    assert stage2.clip_groups("SpeedBoat:N:S") == {"vessels": "single", "kind": "motorboat_alone",
                                                   "small_craft_distance": "N", "small_craft_closest": True}
    g = stage2.clip_groups("SpeedBoat:F:W&QianDao:N:S")
    assert g["kind"] == "motorboat_with_large" and g["small_craft_distance"] == "F"
    assert g["small_craft_closest"] is False and g["vessels"] == "multiple"
    assert stage2.clip_groups("QianDao:M:S&Cargo:F:W")["kind"] == "other"


# --- two outputs: small craft present? large craft present? (1 yes, 0 no, -1 masked = not known) ---

@pytest.mark.parametrize("sources, expected", [
    ("SpeedBoat:N:S", (1, 0)),
    ("QianDao:N:S", (0, 1)),
    ("SpeedBoat:N:S&KaiYuan:F:W", (1, 1)),          # both present: both yes
    ("SpeedBoat:N:S&ArtificialSignals", (1, 0)),    # non-vessel sources are ignored
    ("SpeedBoat:N:S&Unknown:F:W", (1, -1)),         # the unknown source might be large: large not graded
    ("Unknown:N:S&Cargo:F:W", (-1, 1)),             # ... or small: small not graded
    ("&Cargo:F:W", (-1, 1)),                        # unnamed source
    ("UUV:N:S&QianDao:M:W", (-1, 1)),               # UUV: treated as an unknown source, as in v2
    ("SpeedBoat:N:S&UUV:F:W", (1, -1)),
    ("UUV:N:S", None),                              # nothing known: clip left out
    ("Unknown:N:S", None),
    ("Car:F:W", None),                              # no vessel source
])
def test_craft_labels_mask_what_the_names_cannot_tell(sources, expected):
    assert stage2.craft_labels(sources) == expected


def test_relabel_craft_gives_two_columns_and_skips_unlabelled_clips():
    meta_rows = [{"clip_id": c, "offset_s": "0.0"} for c in ("a", "noise", "b", "c", "d")]
    manifest = [
        {"clip_id": "a", "offset_s": "0.0", "label": "1", "sources": "SpeedBoat:N:S"},
        {"clip_id": "noise", "offset_s": "0.0", "label": "0", "sources": ""},
        {"clip_id": "b", "offset_s": "0.0", "label": "1", "sources": "UUV:N:S"},
        {"clip_id": "c", "offset_s": "0.0", "label": "1", "sources": "Unknown:M:W&Cargo:M:W"},
        {"clip_id": "d", "offset_s": "0.0", "label": "1", "sources": "SpeedBoat:N:S&Cargo:M:W"},
    ]
    index, labels, counts = stage2.relabel(meta_rows, manifest, task="craft")
    assert index.tolist() == [0, 3, 4]
    assert labels.tolist() == [[1, 0], [-1, 1], [1, 1]]
    assert counts == {"small_only": 1, "large_only": 1, "both": 1, "no_known_label": 1, "no_vessel_window": 1}


def test_craft_view_and_dataset_return_two_labels(tmp_path):
    base = {"waves": tmp_path / "train_x_waves.npy", "meta": tmp_path / "train_x_meta.json", "key": "k" * 64}
    np.save(base["waves"], np.zeros((2, dataset.CLIP_SAMPLES), np.float32))
    rows = [{"clip_id": "a", "offset_s": "0.0"}, {"clip_id": "c", "offset_s": "0.0"}]
    (tmp_path / "train_x_meta.json").write_text(json.dumps({"rows": rows}), encoding="utf-8")
    manifest = [{"clip_id": "a", "offset_s": "0.0", "label": "1", "sources": "Cargo:N:S", "split": "train"},
                {"clip_id": "c", "offset_s": "0.0", "label": "1", "sources": "SpeedBoat:N:S&Unknown",
                 "split": "train"}]
    view = stage2.build_view(base, manifest, tmp_path, task="craft")
    assert "_craft_" in view["labels"].name
    assert np.load(view["labels"]).tolist() == [[0, 1], [1, -1]]
    _, y = dataset.WaveformDataset(view)[1]
    assert y.tolist() == [1.0, -1.0]
    # the motorboat view of the same rows keeps its own file
    assert stage2.build_view(base, manifest, tmp_path)["labels"] != view["labels"]
