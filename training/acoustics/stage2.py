"""Stage 2 labels: motorboat (1) or other vessel (0), for clips that stage 1 calls vessel.

Definition (decided 2026-11-16, see TRAINING.md): a motorboat is a powered
watercraft under 12 m long (outboard, inboard, sterndrive or jet; gasoline,
diesel or electric). Other is any vessel 12 m or longer. QiandaoEar22 gives
names, not lengths, so the definition is applied through the name mapping below.

A vessel clip is kept only if all its vessel sources fall in one class. Left out:
clips with a ship of unknown size, with a UUV, or with both classes ("mixed").
Non-vessel sources (artificial signals, car, helicopter) are ignored.

  .venv/Scripts/python.exe stage2.py     # build the relabeled views and save the label record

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
OTHER = {"KaiYuan", "KaiYan", "BigPassengerShip", "Cargo", "WorkShip"}
UNKNOWN_SIZE = {"QianDao", "QianDao296", "QianDao351", "QianDao_M_MS", "GreenCity", "TheEarl", "TheKnight",
                "No7", "No7_Slow_Down", "No5", "Unknown", ""}
UUV = {"UUV"}
IGNORED = set(qiandao.NON_VESSEL_SOURCES)
MAPPING = {
    "definition": "motorboat = powered watercraft under 12 m long; other = vessel 12 m or longer",
    "motorboat": sorted(MOTORBOAT), "other": sorted(OTHER), "left_out_unknown_size": sorted(UNKNOWN_SIZE),
    "left_out_uuv": sorted(UUV), "ignored_non_vessel": sorted(IGNORED),
    "sure": {"motorboat": ["SpeedBoat", "MotorBoat"], "other": ["KaiYuan", "KaiYan", "BigPassengerShip", "Cargo"]},
    "by_name_only": {"motorboat": ["FishBoat", "PoliceBoat", "CivilianBoats"], "other": ["WorkShip"]},
    "evidence": "QiandaoEar22 papers (arXiv 2406.04353, 2406.04354): SpeedBoat is a category of many speedboats; "
                "KaiYuan is a passenger ship. Other names are not described; mapped by name.",
}
TASK = "motorboat"


def source_names(sources: str) -> list[str]:
    return [part.split(":")[0] for part in sources.split("&")]


def clip_class(sources: str) -> tuple[str | None, str]:
    """(class, reason): class is 'motorboat', 'other' or None (left out, reason says why)."""
    names = [n for n in source_names(sources) if n not in IGNORED]
    for n in names:
        if not (n in MOTORBOAT or n in OTHER or n in UNKNOWN_SIZE or n in UUV):
            raise KeyError(f"source name {n!r} is not in the stage 2 mapping")
    if not names:
        return None, "no_vessel_source"
    if any(n in UUV for n in names):
        return None, "uuv"
    if any(n in UNKNOWN_SIZE for n in names):
        return None, "unknown_size"
    kinds = {"motorboat" if n in MOTORBOAT else "other" for n in names}
    if len(kinds) > 1:
        return None, "mixed"
    kind = kinds.pop()
    return kind, kind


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
    out = {"made_at": runs.now_iso(), "code_git": runs.envinfo.git_info(dataset.HERE),
           "split_manifest_sha256": dataset.MANIFEST_SHA256, "mapping": MAPPING, "splits": {}}
    for split in ("train", "val", "test"):
        v = view(split)
        labels = np.load(v["labels"])
        out["splits"][split] = {"kept": int(len(labels)), "motorboat": int(labels.sum()),
                                "other": int(len(labels) - labels.sum()), "reasons": v["counts"],
                                "view_key": v["key"]}
    path = runs.save_json(dataset.HERE / "results" / "stage2_labels.json", out)
    print(json.dumps(out["splits"], indent=1))
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
