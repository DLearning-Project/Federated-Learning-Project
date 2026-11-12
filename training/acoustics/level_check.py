"""Phase 3 step 4b: can loudness alone tell vessel from no vessel?

Vessel clips and background files were recorded at different times (and the
background was hand-picked), so their overall level may differ. If a
one-number classifier on clip RMS level already scores well on validation,
the CNN could score well by learning "loud recording" instead of "vessel
sound", and its results must be read with that in mind.

Fits a logistic regression on RMS level (dBFS) of the training clips,
picks its threshold on training data, and scores validation. Test is not used.

  .venv/Scripts/python.exe level_check.py
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression

import train


def rms_dbfs(waves: np.ndarray, chunk: int = 512) -> np.ndarray:
    """RMS level of each row in dB relative to full scale (1.0), read in chunks."""
    out = np.empty(len(waves), np.float64)
    for i in range(0, len(waves), chunk):
        block = np.asarray(waves[i:i + chunk], dtype=np.float64)
        out[i:i + chunk] = 10 * np.log10(np.mean(block ** 2, axis=1) + 1e-20)
    return out


def level_only_classifier(train_db, train_y, val_db, val_y) -> dict:
    clf = LogisticRegression(class_weight="balanced")
    clf.fit(np.asarray(train_db)[:, None], train_y)
    s_train = clf.predict_proba(np.asarray(train_db)[:, None])[:, 1]
    s_val = clf.predict_proba(np.asarray(val_db)[:, None])[:, 1]
    t = train.choose_threshold(s_train, train_y)
    return {
        "model": "logistic regression on RMS dBFS, class_weight=balanced",
        "coef_per_db": float(clf.coef_[0, 0]),
        "intercept": float(clf.intercept_[0]),
        "threshold_from": "train, max balanced accuracy",
        "train": train.window_metrics(s_train, train_y, t),
        "val": train.window_metrics(s_val, val_y, t),
    }


def _summary(db: np.ndarray) -> dict:
    q = np.percentile(db, [5, 25, 50, 75, 95])
    return {"n": int(len(db)), **{f"p{p}": float(v) for p, v in zip((5, 25, 50, 75, 95), q)}}


def main() -> int:
    import json

    import dataset
    import runs

    rec = runs.start_record("level_check", goal="Phase 3 step 4b: does clip loudness alone separate the classes?")
    out_dir = runs.run_dir(rec)
    rows = dataset.load_manifest()
    levels, labels, dist, caches = {}, {}, {}, {}
    for split in ("train", "val"):
        cache = dataset.build_cache(dataset.MANIFEST, dataset.DATA_ROOT, dataset.CACHE_DIR, split)
        caches[split] = cache
        levels[split] = rms_dbfs(np.load(cache["waves"], mmap_mode="r"))
        labels[split] = np.load(cache["labels"])
        split_rows = [r for r in rows if r["split"] == split]
        meta = json.loads(cache["meta"].read_text(encoding="utf-8"))["rows"]
        assert [(r["clip_id"], r["offset_s"]) for r in split_rows] == [(m["clip_id"], m["offset_s"]) for m in meta]
        dist[split] = np.array([r["closest_distance"] for r in split_rows])

    per_class = {}
    for split in levels:
        per_class[split] = {
            "no_vessel": _summary(levels[split][labels[split] == 0]),
            "vessel": _summary(levels[split][labels[split] == 1]),
            **{f"vessel_{d}": _summary(levels[split][(labels[split] == 1) & (dist[split] == d)]) for d in "NMF"},
        }
    result = level_only_classifier(levels["train"], labels["train"], levels["val"], labels["val"])
    rec.update({
        "data": train._data_record(caches),
        "method": "RMS of each cached 3 s, 32 kHz window in dBFS (full scale 1.0); logistic regression on that single number",
        "results": {"rms_dbfs_percentiles": per_class, "level_only_classifier": result},
        "reproduce": ".venv/Scripts/python.exe level_check.py",
        "finished_at": runs.now_iso(),
    })
    runs.save_json(out_dir / "record.json", rec)
    v = result["val"]
    print(f"level-only classifier on val: ROC-AUC {v['roc_auc']:.3f}, balanced accuracy {v['balanced_accuracy']:.3f}")
    for split, pc in per_class.items():
        print(f"{split}: median dBFS no_vessel {pc['no_vessel']['p50']:.1f}, vessel {pc['vessel']['p50']:.1f} "
              f"(N {pc['vessel_N']['p50']:.1f}, M {pc['vessel_M']['p50']:.1f}, F {pc['vessel_F']['p50']:.1f})")
    print(f"record: {out_dir / 'record.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
