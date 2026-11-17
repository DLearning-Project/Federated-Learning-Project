"""Stage 2 labels for clips that stage 1 calls vessel.

Two tasks share the name lists below:
  - craft (current, decided 2026-11-16): two independent yes/no outputs per clip,
    "small craft present?" and "large craft present?" (1 yes, 0 no, -1 masked:
    the names cannot tell, so that output is not graded on that clip);
  - motorboat (stage 2 run 1): one output, motorboat (1) or other vessel (0).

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
  .venv/Scripts/python.exe stage2.py --task craft             # same for the two-output labels
  .venv/Scripts/python.exe stage2.py breakdown <run_dir>      # validation accuracy per subgroup
  .venv/Scripts/python.exe stage2.py craft-breakdown <run_dir>  # same, per output, for --task craft runs
  .venv/Scripts/python.exe stage2.py compare <out.json> <run_dir> ...  # headline validation numbers side by side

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
CRAFT_MAPPING = {
    "version": 1,
    "outputs": ["small_craft", "large_craft"],
    "definition": "small craft = powered watercraft roughly under 12 m (speedboats, fishing boats, small patrol "
                  "boats, ...); large craft = ferries, tour and passenger boats, work boats, cargo ships. 12 m is a "
                  "guide for labelling field recordings, not a hard line",
    "rule": "per output: 1 if a name of that class is present; 0 if every vessel source has a known name and none "
            "is of that class; -1 (masked, not graded) if none is of that class but a UUV or unnamed source is "
            "present; clips with no known output (only UUV or unnamed sources) are left out",
    "small_craft": sorted(MOTORBOAT), "large_craft": sorted(LARGE), "unknown_sources": sorted(UNNAMED | UUV),
    "ignored_non_vessel": sorted(IGNORED),
    "evidence": MAPPING["evidence"],
}
MASKED = -1
TASKS = {"motorboat": MAPPING, "craft": CRAFT_MAPPING}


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


def craft_labels(sources: str) -> tuple[int, int] | None:
    """(small, large), each 1 / 0 / -1 (masked); None if neither is known (clip left out)."""
    names = _vessel_names(sources)
    unknown = any(n in UNNAMED or n in UUV for n in names)

    def one(cls: set) -> int:
        return 1 if any(n in cls for n in names) else (MASKED if unknown else 0)
    small, large = one(MOTORBOAT), one(LARGE)
    return None if not names or (small == MASKED and large == MASKED) else (small, large)


_CRAFT_REASON = {(1, 1): "both", (1, 0): "small_only", (1, MASKED): "small_only",
                 (0, 1): "large_only", (MASKED, 1): "large_only"}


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


def craft_groups(sources: str) -> dict:
    """Subgroups for the two-output report: one or several vessels; which classes are present;
    for each class, its nearest member's distance (N/M/F) and whether it is the nearest vessel."""
    parts = [p.split(":") for p in sources.split("&")]
    vessels = [p for p in parts if p[0] not in IGNORED]
    dist = lambda p: _DIST_ORDER.get(p[1], 3) if len(p) > 1 else 3
    nearest_all = min((dist(p) for p in vessels), default=3)
    small = [p for p in vessels if p[0] in MOTORBOAT]
    large = [p for p in vessels if p[0] in LARGE]
    out = {"vessels": "single" if len(vessels) == 1 else "multiple",
           "kind": "both" if small and large else ("small_only" if small else "large_only")}
    for name, members in (("small_craft", small), ("large_craft", large)):
        nearest = min(members, key=dist) if members else None
        out[f"{name}_distance"] = nearest[1] if nearest and len(nearest) > 1 and nearest[1] else None
        out[f"{name}_closest"] = (dist(nearest) <= nearest_all) if nearest else None
    return out


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float | None, float | None]:
    """95% Wilson score interval for k successes in n trials."""
    if n == 0:
        return None, None
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / (1 + z * z / n)
    return centre - half, centre + half


def craft_breakdown(run_dir: Path, split: str = "val", scores_name: str | None = None,
                    thresholds: dict | None = None, out_name: str | None = None) -> Path:
    """Per output, at its threshold: accuracy on 'yes' and 'no' clips (= recall of each answer) with
    95% Wilson intervals, for all clips, single-vessel and multiple-vessel clips, and subgroups of the
    'yes' clips. Masked labels are not graded. Writes <split>_craft_breakdown.json."""
    import pandas as pd
    run_dir = Path(run_dir)
    rec = json.loads((run_dir / "record.json").read_text(encoding="utf-8"))
    thresholds = thresholds or rec["selection"]["threshold"]
    scores_name = scores_name or f"{split}_scores.csv"
    df = pd.read_csv(run_dir / scores_name, dtype={"offset_s": str})
    man = {(r["clip_id"], r["offset_s"]): r for r in dataset.load_manifest() if r["split"] == split}
    in_man = [(c, o) in man for c, o in zip(df["clip_id"], df["offset_s"])]
    others = int(len(df) - sum(in_man))  # rows from other datasets (PORTIA): see portia.py breakdown
    df = df[in_man].reset_index(drop=True)
    g = pd.DataFrame([craft_groups(man[(c, o)]["sources"]) for c, o in zip(df["clip_id"], df["offset_s"])])
    df = pd.concat([df.reset_index(drop=True), g], axis=1)

    def acc(correct) -> dict:
        n, k = int(len(correct)), int(correct.sum())
        lo, hi = wilson(k, n)
        return {"clips": n, "accuracy": k / n if n else None, "ci95": [lo, hi]}

    out = {"run_id": rec["run_id"], "split": split, "scores": scores_name, "thresholds": thresholds,
           "rows_not_in_manifest": others,
           "made_at": runs.now_iso(), "code_git": runs.envinfo.git_info(dataset.HERE),
           "note": "per output: 'yes' accuracy = recall of clips where the class is present, 'no' accuracy = "
                   "recall of clips where it is absent; masked clips (label -1) are not graded; ci95 = Wilson"}
    for name in CRAFT_MAPPING["outputs"]:
        d = df[df[f"label_{name}"] >= 0].copy()
        d["correct"] = (d[f"score_{name}"] >= thresholds[name]).astype(int) == d[f"label_{name}"]

        def both(x):
            yes, no = x[x[f"label_{name}"] == 1]["correct"], x[x[f"label_{name}"] == 0]["correct"]
            return {"yes": acc(yes), "no": acc(no),
                    "balanced_accuracy": float((yes.mean() + no.mean()) / 2) if len(yes) and len(no) else None}
        yes = d[d[f"label_{name}"] == 1]
        out[name] = {
            "all": both(d), "single_vessel": both(d[d["vessels"] == "single"]),
            "multiple_vessels": both(d[d["vessels"] == "multiple"]),
            "yes_by_kind": {k: acc(x["correct"]) for k, x in yes.groupby("kind")},
            "yes_by_distance": {k: acc(x["correct"]) for k, x in yes.groupby(f"{name}_distance")},
            "yes_by_closest": {str(k): acc(x["correct"]) for k, x in yes.groupby(f"{name}_closest")},
            "no_by_kind": {k: acc(x["correct"]) for k, x in d[d[f"label_{name}"] == 0].groupby("kind")},
        }
    return runs.save_json(run_dir / (out_name or f"{split}_craft_breakdown.json"), out)


def compare(run_dirs: list[Path], out_path: Path) -> Path:
    """Headline validation numbers of several two-output runs, from their saved breakdowns
    (val_craft_breakdown, val_portia_breakdown, val_event_classification), into one record."""
    def load(run: Path, name: str):
        p = Path(run) / name
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    rows = []
    for run in map(Path, run_dirs):
        rec, b = load(run, "record.json"), load(run, "val_craft_breakdown.json")
        p, e = load(run, "val_portia_breakdown.json"), load(run, "val_event_classification.json")
        row = {"run_id": rec["run_id"], "seed": rec["training"]["seed"], "task": rec["data"]["task"],
               "best_epoch": rec["selection"]["best_epoch"], "thresholds": rec["selection"]["threshold"]}
        for o in CRAFT_MAPPING["outputs"]:
            row[o] = {"balanced_accuracy_all": b[o]["all"]["balanced_accuracy"],
                      "balanced_accuracy_single_vessel": b[o]["single_vessel"]["balanced_accuracy"],
                      "yes_all": b[o]["all"]["yes"]["accuracy"], "no_all": b[o]["all"]["no"]["accuracy"]}
        row["small_craft"]["yes_with_large_ship"] = b["small_craft"]["yes_by_kind"].get("both", {}).get("accuracy")
        row["portia_large_craft_recall"] = p["large_craft_recall"]["accuracy"] if p else None
        row["passes"] = ({o: {k: [c["correct"], c["passes"]] for k, c in e[o]["all"].items()}
                          for o in CRAFT_MAPPING["outputs"]} if e else None)
        rows.append(row)
    out = {"made_at": runs.now_iso(), "code_git": runs.envinfo.git_info(dataset.HERE), "split": "val",
           "note": "QiandaoEar22 rows (val_craft_breakdown) unless named portia; passes = [correct, passes]",
           "runs": rows}
    return runs.save_json(Path(out_path), out)


def relabel(meta_rows: list[dict], manifest: list[dict],
            task: str = "motorboat") -> tuple[np.ndarray, np.ndarray, dict]:
    """Index into the cache, labels and a count of every reason.

    motorboat: labels (n,), 1 motorboat / 0 other. craft: labels (n, 2), columns small, large,
    each 1 / 0 / -1 (masked)."""
    by_key = {(r["clip_id"], r["offset_s"]): r for r in manifest}
    index, labels, counts = [], [], Counter()
    for i, row in enumerate(meta_rows):
        m = by_key[(row["clip_id"], row["offset_s"])]
        if str(m["label"]) != "1":
            counts["no_vessel_window"] += 1
            continue
        if task == "craft":
            y = craft_labels(m["sources"])
            counts[_CRAFT_REASON[y] if y else "no_known_label"] += 1
            if y is not None:
                index.append(i)
                labels.append(list(y))
            continue
        kind, reason = clip_class(m["sources"])
        counts[reason] += 1
        if kind is not None:
            index.append(i)
            labels.append(1 if kind == "motorboat" else 0)
    labels = np.array(labels, np.int64)
    if task == "craft":
        labels = labels.reshape(-1, 2)
    return np.array(index, np.int64), labels, dict(counts)


def build_view(base: dict, manifest: list[dict], out_dir: Path, task: str = "motorboat") -> dict:
    """Write index, labels and meta for one split next to its stage 1 cache."""
    meta = json.loads(Path(base["meta"]).read_text(encoding="utf-8"))
    index, labels, counts = relabel(meta["rows"], manifest, task)
    # The motorboat key is computed as in run 1 (same files); craft adds the task to the key.
    key_src = {"base": base["key"], "mapping": TASKS[task]} | ({"task": task} if task != "motorboat" else {})
    key = hashlib.sha256(json.dumps(key_src, sort_keys=True).encode()).hexdigest()
    stem = Path(base["waves"]).name.replace("_waves.npy", "") + f"_{task}_{key[:8]}"
    out_dir = Path(out_dir)
    paths = {"labels": out_dir / f"{stem}_labels.npy", "index": out_dir / f"{stem}_index.npy",
             "meta": out_dir / f"{stem}_meta.json"}
    np.save(paths["labels"], labels)
    np.save(paths["index"], index)
    rows = [meta["rows"][i] for i in index]
    paths["meta"].write_text(json.dumps({"key": key, "task": task, "base_key": base["key"], "rows": rows},
                                        indent=1), encoding="utf-8")
    return {**paths, "waves": base["waves"], "key": key, "counts": counts}


def view(split: str, task: str = "motorboat") -> dict:
    base = dataset.build_cache(dataset.MANIFEST, dataset.DATA_ROOT, dataset.CACHE_DIR, split)
    manifest = [r for r in dataset.load_manifest() if r["split"] == split]
    return build_view(base, manifest, dataset.CACHE_DIR, task)


def craft_split_summary(labels: np.ndarray, single: np.ndarray) -> dict:
    """Per output: yes / no / masked counts, for all clips and single-vessel clips."""
    def count(col: np.ndarray) -> dict:
        return {"yes": int((col == 1).sum()), "no": int((col == 0).sum()), "masked": int((col == MASKED).sum())}
    return {"kept": int(len(labels)),
            **{name: {"all": count(labels[:, j]), "single_vessel": count(labels[single, j])}
               for j, name in enumerate(CRAFT_MAPPING["outputs"])}}


def main() -> int:
    import sys
    if len(sys.argv) == 3 and sys.argv[1] == "breakdown":
        print(breakdown(Path(sys.argv[2]).resolve(), "val"))
        return 0
    if len(sys.argv) >= 4 and sys.argv[1] == "compare":  # compare <out.json> <run_dir> ...
        print(compare([Path(r).resolve() for r in sys.argv[3:]], Path(sys.argv[2]).resolve()))
        return 0
    if len(sys.argv) == 3 and sys.argv[1] == "craft-breakdown":
        print(craft_breakdown(Path(sys.argv[2]).resolve(), "val"))
        return 0
    if sys.argv[1:] not in ([], ["--task", "craft"]):
        raise SystemExit("usage: stage2.py [--task craft] | stage2.py breakdown <run_dir>")
    task = "craft" if sys.argv[1:] else "motorboat"
    out = {"made_at": runs.now_iso(), "code_git": runs.envinfo.git_info(dataset.HERE), "task": task,
           "split_manifest_sha256": dataset.MANIFEST_SHA256, "mapping": TASKS[task], "splits": {}}
    for split in ("train", "val", "test"):
        v = view(split, task)
        labels = np.load(v["labels"])
        rows = json.loads(Path(v["meta"]).read_text(encoding="utf-8"))["rows"]
        man = {(r["clip_id"], r["offset_s"]): r for r in dataset.load_manifest() if r["split"] == split}
        single = np.array([vessel_count(man[(r["clip_id"], r["offset_s"])]["sources"]) == 1 for r in rows],
                          bool).reshape(-1)
        if task == "craft":
            out["splits"][split] = {**craft_split_summary(labels, single), "reasons": v["counts"],
                                    "view_key": v["key"]}
            continue
        out["splits"][split] = {"kept": int(len(labels)), "motorboat": int(labels.sum()),
                                "other": int(len(labels) - labels.sum()),
                                "single_vessel": {"motorboat": int((single & (labels == 1)).sum()),
                                                  "other": int((single & (labels == 0)).sum())},
                                "reasons": v["counts"], "view_key": v["key"]}
    name = "stage2_craft_labels.json" if task == "craft" else "stage2_labels.json"
    path = runs.save_json(dataset.HERE / "results" / name, out)
    print(json.dumps(out["splits"], indent=1))
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
