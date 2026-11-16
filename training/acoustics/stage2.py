"""Stage 2 labels: motorboat (1) or other vessel (0), for clips that stage 1 calls vessel.

Definition (decided 2026-11-16, see TRAINING.md): a motorboat is a powered
watercraft under 12 m long (outboard, inboard, sterndrive or jet; gasoline,
diesel or electric). Other is any vessel 12 m or longer.

QiandaoEar22 gives names, not lengths. Following the dataset's own Task 2
(target present or absent), the rule is:
  - motorboat: a named small craft is present, even with large ships in the clip
    (the node reports motorboat when both are present);
  - other: vessel sources, none of them small craft. Named ships (QianDao,
    TheEarl, No7, ...) count as large craft: the labelers gave small craft
    their own names (SpeedBoat, FishBoat, MotorBoat, ...);
  - left out: no small craft and a UUV (not a surface boat) or an unnamed
    source (might be a small boat).
Non-vessel sources (artificial signals, car, helicopter) are ignored.

  .venv/Scripts/python.exe stage2.py                          # build the views, save the label record
  .venv/Scripts/python.exe stage2.py breakdown <run_dir>      # validation accuracy per subgroup

The views reuse the stage 1 audio caches (no new decoding): per split, an index
into the cached waveforms, the new labels and the matching rows.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

import dataset
import qiandao
import runs

MOTORBOAT = {"SpeedBoat", "MotorBoat", "FishBoat", "PoliceBoat", "CivilianBoats"}
LARGE = {"KaiYuan", "KaiYan", "BigPassengerShip", "Cargo", "WorkShip", "QianDao", "QianDao296", "QianDao351",
         "QianDao_M_MS", "GreenCity", "TheEarl", "TheKnight", "No7", "No7_Slow_Down", "No5"}
UNNAMED = {"Unknown", ""}
UUV = {"UUV"}
IGNORED = set(qiandao.NON_VESSEL_SOURCES)
MAPPING = {
    "version": 2,
    "definition": "motorboat = powered watercraft under 12 m long; other = vessel 12 m or longer",
    "rule": "motorboat if any small-craft name is present (as in the dataset's Task 2 target rule); other if "
            "only large or named ships; left out if no small craft and a UUV or an unnamed source",
    "small_craft": sorted(MOTORBOAT), "large_or_named_ship": sorted(LARGE), "unnamed": sorted(UNNAMED),
    "uuv": sorted(UUV), "ignored_non_vessel": sorted(IGNORED),
    "evidence": "QiandaoEar22 papers (arXiv 2406.04353, 2406.04354): SpeedBoat is a category of many speedboats; "
                "KaiYuan is a passenger ship; the SpeedBoat experiment's noise came 'primarily from sightseeing "
                "boats and speedboats'. QianDao, GreenCity, TheEarl, TheKnight, No7 and No5 are not described.",
}
TASK = "motorboat"


def source_names(sources: str) -> list[str]:
    return [part.split(":")[0] for part in sources.split("&")]


def _vessel_names(sources: str) -> list[str]:
    names = [n for n in source_names(sources) if n not in IGNORED]
    for n in names:
        if not (n in MOTORBOAT or n in LARGE or n in UNNAMED or n in UUV):
            raise KeyError(f"source name {n!r} is not in the stage 2 mapping")
    return names


def vessel_count(sources: str) -> int:
    """Vessels in the clip (each listed source except non-vessels)."""
    return len(_vessel_names(sources))


def clip_class(sources: str) -> tuple[str | None, str]:
    """(class, reason): class is 'motorboat', 'other' or None (left out, reason says why)."""
    names = _vessel_names(sources)
    if not names:
        return None, "no_vessel_source"
    if any(n in MOTORBOAT for n in names):
        return "motorboat", "motorboat_with_large" if any(n in LARGE for n in names) else "motorboat"
    if any(n in UUV for n in names):
        return None, "uuv"
    if any(n in UNNAMED for n in names):
        return None, "unknown_source"
    return "other", "other"


_DIST_ORDER = {"N": 0, "M": 1, "F": 2}


def clip_groups(sources: str) -> dict:
    """Subgroups for reporting: one or several vessels; motorboat alone or with large ships; the
    nearest small craft's distance (N/M/F); whether a small craft is the nearest vessel."""
    kind, reason = clip_class(sources)
    parts = [p.split(":") for p in sources.split("&")]
    vessels = [p for p in parts if p[0] not in IGNORED]
    dist = lambda p: _DIST_ORDER.get(p[1], 3) if len(p) > 1 else 3
    small = [p for p in vessels if p[0] in MOTORBOAT]
    out = {"vessels": "single" if len(vessels) == 1 else "multiple",
           "kind": {"motorboat": "motorboat_alone"}.get(reason, reason),
           "small_craft_distance": None, "small_craft_closest": None}
    if small:
        nearest = min(small, key=dist)
        out["small_craft_distance"] = nearest[1] if len(nearest) > 1 else None
        out["small_craft_closest"] = dist(nearest) <= min(dist(p) for p in vessels)
    return out


def breakdown(run_dir: Path, split: str = "val", scores_name: str | None = None,
              threshold: float | None = None, out_name: str | None = None) -> Path:
    """Accuracy per subgroup at the run's threshold; writes <split>_stage2_breakdown.json."""
    import pandas as pd
    run_dir = Path(run_dir)
    rec = json.loads((run_dir / "record.json").read_text(encoding="utf-8"))
    threshold = rec["selection"]["threshold"] if threshold is None else threshold
    scores_name = scores_name or f"{split}_scores.csv"
    df = pd.read_csv(run_dir / scores_name, dtype={"offset_s": str})
    man = {(r["clip_id"], r["offset_s"]): r for r in dataset.load_manifest() if r["split"] == split}
    g = pd.DataFrame([clip_groups(man[(c, o)]["sources"]) for c, o in zip(df["clip_id"], df["offset_s"])])
    df = pd.concat([df.reset_index(drop=True), g], axis=1)
    df["correct"] = (df["score"] >= threshold).astype(int) == df["label"]

    def acc(d):
        return {"clips": int(len(d)), "accuracy": float(d["correct"].mean()) if len(d) else None}

    def both(d):
        return {"motorboat": acc(d[d["label"] == 1]), "other": acc(d[d["label"] == 0]),
                "balanced_accuracy": (float((d[d["label"] == 1]["correct"].mean() + d[d["label"] == 0]["correct"].mean()) / 2)
                                      if d["label"].nunique() == 2 else None)}
    mb = df[df["label"] == 1]
    out = {
        "run_id": rec["run_id"], "split": split, "scores": scores_name, "threshold": threshold,
        "made_at": runs.now_iso(), "code_git": runs.envinfo.git_info(dataset.HERE),
        "note": "accuracy = share of clips classified correctly; for motorboat clips this is motorboat recall",
        "all": both(df),
        "single_vessel": both(df[df["vessels"] == "single"]),
        "multiple_vessels": both(df[df["vessels"] == "multiple"]),
        "motorboat_by_kind": {k: acc(d) for k, d in mb.groupby("kind")},
        "motorboat_by_small_craft_distance": {k: acc(d) for k, d in mb.groupby("small_craft_distance")},
        "motorboat_by_small_craft_closest": {str(k): acc(d) for k, d in mb.groupby("small_craft_closest")},
    }
    return runs.save_json(run_dir / (out_name or f"{split}_stage2_breakdown.json"), out)


def relabel(meta_rows: list[dict], manifest: list[dict]) -> tuple[np.ndarray, np.ndarray, dict]:
    """Index into the cache, labels (1 motorboat, 0 other) and a count of every reason."""
    by_key = {(r["clip_id"], r["offset_s"]): r for r in manifest}
    index, labels, counts = [], [], Counter()
    for i, row in enumerate(meta_rows):
        m = by_key[(row["clip_id"], row["offset_s"])]
        if str(m["label"]) != "1":
            counts["no_vessel_window"] += 1
            continue
        kind, reason = clip_class(m["sources"])
        counts[reason] += 1
        if kind is not None:
            index.append(i)
            labels.append(1 if kind == "motorboat" else 0)
    return np.array(index, np.int64), np.array(labels, np.int64), dict(counts)


def build_view(base: dict, manifest: list[dict], out_dir: Path) -> dict:
    """Write index, labels and meta for one split next to its stage 1 cache."""
    meta = json.loads(Path(base["meta"]).read_text(encoding="utf-8"))
    index, labels, counts = relabel(meta["rows"], manifest)
    key = hashlib.sha256(json.dumps({"base": base["key"], "mapping": MAPPING}, sort_keys=True).encode()).hexdigest()
    stem = Path(base["waves"]).name.replace("_waves.npy", "") + f"_{TASK}_{key[:8]}"
    out_dir = Path(out_dir)
    paths = {"labels": out_dir / f"{stem}_labels.npy", "index": out_dir / f"{stem}_index.npy",
             "meta": out_dir / f"{stem}_meta.json"}
    np.save(paths["labels"], labels)
    np.save(paths["index"], index)
    rows = [meta["rows"][i] for i in index]
    paths["meta"].write_text(json.dumps({"key": key, "task": TASK, "base_key": base["key"], "rows": rows},
                                        indent=1), encoding="utf-8")
    return {**paths, "waves": base["waves"], "key": key, "counts": counts}


def view(split: str) -> dict:
    base = dataset.build_cache(dataset.MANIFEST, dataset.DATA_ROOT, dataset.CACHE_DIR, split)
    manifest = [r for r in dataset.load_manifest() if r["split"] == split]
    return build_view(base, manifest, dataset.CACHE_DIR)


def main() -> int:
    import sys
    if len(sys.argv) == 3 and sys.argv[1] == "breakdown":
        print(breakdown(Path(sys.argv[2]).resolve(), "val"))
        return 0
    out = {"made_at": runs.now_iso(), "code_git": runs.envinfo.git_info(dataset.HERE),
           "split_manifest_sha256": dataset.MANIFEST_SHA256, "mapping": MAPPING, "splits": {}}
    for split in ("train", "val", "test"):
        v = view(split)
        labels = np.load(v["labels"])
        rows = json.loads(Path(v["meta"]).read_text(encoding="utf-8"))["rows"]
        man = {(r["clip_id"], r["offset_s"]): r for r in dataset.load_manifest() if r["split"] == split}
        single = np.array([vessel_count(man[(r["clip_id"], r["offset_s"])]["sources"]) == 1 for r in rows])
        out["splits"][split] = {"kept": int(len(labels)), "motorboat": int(labels.sum()),
                                "other": int(len(labels) - labels.sum()),
                                "single_vessel": {"motorboat": int((single & (labels == 1)).sum()),
                                                  "other": int((single & (labels == 0)).sum())},
                                "reasons": v["counts"], "view_key": v["key"]}
    path = runs.save_json(dataset.HERE / "results" / "stage2_labels.json", out)
    print(json.dumps(out["splits"], indent=1))
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
