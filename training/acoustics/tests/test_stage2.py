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


def test_craft_groups_describe_each_class_and_who_is_closest():
    g = stage2.craft_groups("SpeedBoat:F:W&QianDao:N:S")
    assert g == {"vessels": "multiple", "kind": "both",
                 "small_craft_distance": "F", "small_craft_closest": False,
                 "large_craft_distance": "N", "large_craft_closest": True}
    g = stage2.craft_groups("SpeedBoat:N:S")
    assert g["kind"] == "small_only" and g["large_craft_distance"] is None and g["vessels"] == "single"
    assert stage2.craft_groups("Unknown:N:S&Cargo:M:W")["kind"] == "large_only"


def test_wilson_interval():
    lo, hi = stage2.wilson(8, 10)
    assert lo == pytest.approx(0.4902, abs=1e-4) and hi == pytest.approx(0.9433, abs=1e-4)
    assert stage2.wilson(0, 0) == (None, None)


def test_craft_breakdown_reports_each_output_for_all_and_single_vessel_clips(tmp_path, monkeypatch):
    import pandas as pd
    rows = [("a", "SpeedBoat:N:S", 1, 0, 0.9, 0.1), ("b", "QianDao:N:S", 0, 1, 0.2, 0.8),
            ("c", "SpeedBoat:F:W&QianDao:N:S", 1, 1, 0.3, 0.9), ("d", "SpeedBoat:N:S&Unknown:M:W", 1, -1, 0.8, 0.7)]
    pd.DataFrame([{"clip_id": c, "offset_s": "0.0", "label_small_craft": ys, "label_large_craft": yl,
                   "score_small_craft": ss, "score_large_craft": sl} for c, _, ys, yl, ss, sl in rows]
                 ).to_csv(tmp_path / "val_scores.csv", index=False)
    (tmp_path / "record.json").write_text(json.dumps(
        {"run_id": "r", "selection": {"threshold": {"small_craft": 0.5, "large_craft": 0.5}}}), encoding="utf-8")
    monkeypatch.setattr(dataset, "load_manifest", lambda: [
        {"clip_id": c, "offset_s": "0.0", "split": "val", "sources": s} for c, s, *_ in rows])
    out = json.loads(stage2.craft_breakdown(tmp_path, "val").read_text(encoding="utf-8"))
    small, large = out["small_craft"], out["large_craft"]
    assert small["all"]["yes"]["clips"] == 3 and small["all"]["yes"]["accuracy"] == pytest.approx(2 / 3)
    assert small["all"]["no"] == {"clips": 1, "accuracy": 1.0, "ci95": pytest.approx(list(stage2.wilson(1, 1)))}
    assert small["single_vessel"]["yes"]["clips"] == 1 and small["single_vessel"]["balanced_accuracy"] == 1.0
    assert large["all"]["yes"]["clips"] == 2 and large["all"]["no"]["clips"] == 1   # masked clip d not graded
    assert small["yes_by_closest"]["False"]["clips"] == 1 and small["yes_by_closest"]["False"]["accuracy"] == 0.0
    assert out["thresholds"] == {"small_craft": 0.5, "large_craft": 0.5}


def test_craft_breakdown_skips_rows_from_other_datasets(tmp_path, monkeypatch):
    import pandas as pd
    pd.DataFrame([{"clip_id": c, "offset_s": "0.0", "label_small_craft": ys, "label_large_craft": yl,
                   "score_small_craft": 0.9, "score_large_craft": 0.9}
                  for c, ys, yl in (("a", 1, 0), ("portia.wav", -1, 1))]).to_csv(tmp_path / "val_scores.csv", index=False)
    (tmp_path / "record.json").write_text(json.dumps(
        {"run_id": "r", "selection": {"threshold": {"small_craft": 0.5, "large_craft": 0.5}}}), encoding="utf-8")
    monkeypatch.setattr(dataset, "load_manifest", lambda: [
        {"clip_id": "a", "offset_s": "0.0", "split": "val", "sources": "SpeedBoat:N:S"}])
    out = json.loads(stage2.craft_breakdown(tmp_path, "val").read_text(encoding="utf-8"))
    assert out["small_craft"]["all"]["yes"]["clips"] == 1 and out["large_craft"]["all"]["yes"]["clips"] == 0
    assert out["rows_not_in_manifest"] == 1


def test_compare_collects_the_headline_numbers_of_each_run(tmp_path):
    def acc(a, n=10):
        return {"clips": n, "accuracy": a, "ci95": [a - 0.1, a + 0.1]}
    run = tmp_path / "r1"
    run.mkdir()
    both = {"yes": acc(0.8), "no": acc(0.6), "balanced_accuracy": 0.7}
    (run / "record.json").write_text(json.dumps({"run_id": "r1", "training": {"seed": 1},
                                                 "data": {"task": "craft"},
                                                 "selection": {"best_epoch": 3,
                                                               "threshold": {"small_craft": 0.5, "large_craft": 0.6}}}))
    (run / "val_craft_breakdown.json").write_text(json.dumps({
        o: {"all": both, "single_vessel": both, "yes_by_kind": {"both": acc(0.4)}} for o in ("small_craft", "large_craft")}))
    (run / "val_portia_breakdown.json").write_text(json.dumps({"large_craft_recall": acc(0.9), "ships": 15}))
    cell = {"all": {"yes": {"passes": 45, "correct": 30}, "no": {"passes": 9, "correct": 5}}}
    (run / "val_event_classification.json").write_text(json.dumps({"small_craft": cell, "large_craft": cell}))
    out = json.loads(stage2.compare([run], tmp_path / "cmp.json").read_text(encoding="utf-8"))
    r = out["runs"][0]
    assert r["run_id"] == "r1" and r["seed"] == 1 and r["task"] == "craft"
    assert r["small_craft"]["balanced_accuracy_all"] == 0.7 and r["small_craft"]["yes_with_large_ship"] == 0.4
    assert r["portia_large_craft_recall"] == 0.9 and r["passes"]["small_craft"]["yes"] == [30, 45]
