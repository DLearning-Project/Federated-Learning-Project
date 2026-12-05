"""Phase 5: export measured centralized and FedAvg results for the web app.

Reads saved run records (never trains, never re-scores) and writes one JSON
file that the backend serves at GET /acoustics/experiments:

  .venv/Scripts/python.exe export_web.py                       # runs under ./results/runs
  .venv/Scripts/python.exe export_web.py --root <other training/acoustics>

Every number comes from a saved record: per-epoch / per-round validation
curves, the selected checkpoint's validation metrics, the one-time test
evaluation (test_evaluation.json, only if it exists), test recall per closest
distance and per sound source (from test_scores.csv and the split manifest),
client partitions and measured bytes. Missing test evaluations stay null.
"""
from __future__ import annotations

import argparse
import json
import statistics
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
OUT = REPO / "backend" / "app" / "data" / "acoustics_experiments.json"

# The experiments shown on the site: id -> run folder name. Only runs that exist are exported.
EXPERIMENTS = [
    {"id": "centralized", "label": "Centralized", "method": "centralized", "partition": None, "local_epochs": None,
     "run": "20261113-005739_lr3e-5_ls0.1"},
    {"id": "fedavg_iid_e1", "label": "FedAvg, IID, 1 local epoch", "method": "fedavg", "partition": "iid",
     "local_epochs": 1, "run_suffix": "_fedavg_iid_E1"},
    {"id": "fedavg_day_e1", "label": "FedAvg, by day, 1 local epoch", "method": "fedavg", "partition": "day",
     "local_epochs": 1, "run_suffix": "_fedavg_day_E1"},
    {"id": "fedavg_iid_e3", "label": "FedAvg, IID, 3 local epochs", "method": "fedavg", "partition": "iid",
     "local_epochs": 3, "run_suffix": "_fedavg_iid_E3"},
    {"id": "fedavg_day_e3", "label": "FedAvg, by day, 3 local epochs", "method": "fedavg", "partition": "day",
     "local_epochs": 3, "run_suffix": "_fedavg_day_E3"},
]

METRIC_KEYS = ("accuracy", "balanced_accuracy", "precision_vessel", "recall_vessel", "f1_vessel",
               "precision_no_vessel", "recall_no_vessel", "f1_no_vessel", "macro_f1", "roc_auc", "threshold", "n",
               "confusion")


def _metrics(m: dict | None) -> dict | None:
    return None if m is None else {k: m[k] for k in METRIC_KEYS if k in m}


def _find_run(runs_dir: Path, spec: dict) -> Path | None:
    if "run" in spec:
        p = runs_dir / spec["run"]
        return p if p.exists() else None
    # Latest finished run with this suffix (a record.json with a selection).
    for p in sorted(runs_dir.glob(f"*{spec['run_suffix']}"), reverse=True):
        rec = p / "record.json"
        if rec.exists() and "selection" in json.loads(rec.read_text(encoding="utf-8")):
            return p
    return None


def _curve(rec: dict, method: str) -> list[dict]:
    """One point per pass over the training data (epoch, or round x local epochs)."""
    hist = rec["results"]["history"]
    out = []
    if method == "centralized":
        for h in hist:
            out.append({"step": h["epoch"], "passes": h["epoch"], "stage": h["stage"],
                        "train_loss": h["train_loss"], "val_loss": h["val_loss"], "val_roc_auc": h["val_roc_auc"],
                        "val_balanced_accuracy_at_0_5": h["val_balanced_accuracy_at_0.5"], "seconds": h["seconds"]})
        return out
    E = rec["federated"]["local_epochs"]
    sizes = rec["federated"]["client_sample_counts"]
    for h in hist:
        # Training loss of the round: clients' mean local losses weighted like the aggregation.
        tl = sum(l * n for l, n in zip(h["client_train_loss"], sizes)) / sum(sizes)
        out.append({"step": h["round"], "passes": h["round"] * E, "stage": h["stage"],
                    "train_loss": tl, "client_train_loss": h["client_train_loss"],
                    "val_loss": h["val_loss"], "val_roc_auc": h["val_roc_auc"],
                    "val_balanced_accuracy_at_0_5": h["val_balanced_accuracy_at_0.5"],
                    "client_val_roc_auc": h.get("client_val_roc_auc"),
                    "bytes_cumulative": h["bytes_sent_cumulative"], "seconds": h["seconds"]})
    return out


def _test_breakdowns(run_dir: Path, manifest, threshold: float) -> dict | None:
    """Test recall of the vessel class per closest distance and per sound source (top sources)."""
    import pandas as pd
    scores = run_dir / "test_scores.csv"
    if not scores.exists():
        return None
    t = pd.read_csv(scores, dtype={"offset_s": str})
    m = manifest[manifest["split"] == "test"][["clip_id", "offset_s", "sources", "closest_distance"]]
    t = t.merge(m, on=["clip_id", "offset_s"], how="left", validate="one_to_one")
    v = t[t["label"] == 1].copy()
    v["hit"] = v["score"] >= threshold
    names = {"N": "near", "M": "medium", "F": "far"}
    by_distance = [{"group": names.get(d, "unknown"), "windows": int(len(g)), "recall": float(g["hit"].mean())}
                   for d, g in v.groupby(v["closest_distance"].fillna("?"))]
    v["src"] = v["sources"].fillna("").str.split("&").apply(lambda s: sorted({x.split(":")[0] for x in s if x.split(":")[0]}))
    ex = v.explode("src")
    top = ex["src"].value_counts()
    top = top[top >= 50].head(8).index
    by_source = [{"group": s, "windows": int((ex["src"] == s).sum()), "recall": float(ex.loc[ex["src"] == s, "hit"].mean())}
                 for s in top]
    bg = t[t["label"] == 0]
    return {"threshold": threshold, "vessel_recall_by_distance": by_distance,
            "vessel_recall_by_source": by_source,
            "background_windows": int(len(bg)),
            "note": "A vessel window can contain several sources, so source rows overlap. Sources with "
                    "fewer than 50 test windows are left out."}


def _sources_per_client(root: Path, manifest, scheme: str) -> dict:
    """Vessel windows per sound source for every client (all sources, not just the top 8), from the saved partition."""
    import pandas as pd
    part = pd.read_csv(root / "results" / "federated" / "partitions" / f"{scheme}.csv", dtype={"offset_s": str, "recording": str})
    m = manifest[manifest["split"] == "train"][["clip_id", "offset_s", "sources"]]
    t = part[part["label"] == 1].merge(m, on=["clip_id", "offset_s"], how="left", validate="one_to_one")
    t["src"] = t["sources"].fillna("").str.split("&").apply(lambda s: sorted({x.split(":")[0] for x in s if x.split(":")[0]}))
    ex = t.explode("src").dropna(subset=["src"])
    return {c: {s: int(n) for s, n in g["src"].value_counts().items()} for c, g in ex.groupby("client")}


def _model_summary() -> dict:
    import torch
    import model as model_mod
    net = model_mod.VesselDetector(outputs=1)
    blocks = []
    bb = net.backbone
    for name, mod in bb.named_children():
        n = sum(p.numel() for p in mod.parameters())
        blocks.append({"name": name, "type": type(mod).__name__, "parameters": int(n)})
    head = [{"name": n, "type": type(m).__name__, "parameters": int(sum(p.numel() for p in m.parameters()))}
            for n, m in net.named_children() if n != "backbone"]
    total = sum(p.numel() for p in net.parameters())
    state = sum(t.numel() * t.element_size() for t in net.state_dict().values())
    with torch.no_grad():
        x = torch.zeros(1, 96000)
        out = net.eval()(x)
    return {"name": "PANN MobileNetV2 (AudioSet-pretrained), new 1-logit head",
            "input": "3 s of audio at 32 kHz (96,000 samples)",
            "front_end": model_mod.FRONT_END, "backbone_blocks": blocks, "head": head,
            "total_parameters": int(total), "state_dict_bytes": int(state),
            "output_shape": list(out.shape)}


def export(root: Path) -> dict:
    import pandas as pd
    runs_dir = root / "results" / "runs"
    manifest = pd.read_csv(root / "splits" / "split_manifest.csv", dtype={"recording": str, "offset_s": str})
    counts = {s: {"windows": int((manifest["split"] == s).sum()),
                  "vessel": int(((manifest["split"] == s) & (manifest["label"] == 1)).sum()),
                  "no_vessel": int(((manifest["split"] == s) & (manifest["label"] == 0)).sum())}
              for s in ("train", "val", "test")}
    experiments = []
    for spec in EXPERIMENTS:
        run_dir = _find_run(runs_dir, spec)
        if run_dir is None:
            continue
        rec = json.loads((run_dir / "record.json").read_text(encoding="utf-8"))
        sel = rec["selection"]
        fp32 = run_dir / "selection_fp32.json"
        fp32 = json.loads(fp32.read_text(encoding="utf-8")) if fp32.exists() else None
        test = run_dir / "test_evaluation.json"
        test = json.loads(test.read_text(encoding="utf-8")) if test.exists() else None
        curve = _curve(rec, spec["method"])
        seconds = [c["seconds"] for c in curve]
        fed = rec.get("federated")
        best_step = sel.get("best_round", sel.get("best_epoch"))
        E = spec["local_epochs"] or 1
        experiments.append({
            "id": spec["id"], "label": spec["label"], "method": spec["method"], "partition": spec["partition"],
            "local_epochs": spec["local_epochs"], "run_id": rec["run_id"],
            "clients": 1 if fed is None else len(fed["client_sample_counts"]),
            "step_unit": "epoch" if fed is None else "round",
            "curve": curve,
            "selected": {"step": best_step, "passes": best_step * E, "val_roc_auc": sel.get("best_val_roc_auc")},
            "val": _metrics(fp32["val_at_threshold"] if fp32 else sel["val_at_threshold"]),
            "val_scoring": "float32 re-score (selection_fp32.json)" if fp32 else "training-time scoring (record.json)",
            "test": _metrics(test["window_metrics_at_threshold"]) if test else None,
            "test_breakdown": _test_breakdowns(run_dir, manifest, test["threshold"]) if test else None,
            "training": {
                "steps": len(curve), "passes_over_training_data": curve[-1]["passes"] if curve else 0,
                "median_seconds_per_step": statistics.median(seconds) if seconds else None,
                "seconds_total_recorded": rec["results"]["train_seconds"],
                "seconds_note": ("total includes time the laptop was asleep (two epochs took hours); use the "
                                 "median per epoch" if fed is None else None),
                "peak_vram_mb": rec["results"].get("peak_vram_mb"),
                "lr": rec["training"].get("lr") or [s for s in rec["training"]["stages"] if s["name"] == "all"][0]["lr"],
                "label_smoothing": rec["training"].get("label_smoothing"),
                "batch_size": rec["training"]["batch_size"],
                "early_stopping": rec["training"].get("early_stopping"),
                "optimizer": rec["training"].get("optimizer"),
            },
            "federated": None if fed is None else {
                "client_sample_counts": fed["client_sample_counts"],
                "aggregation_weights": fed["aggregation_weights"],
                "head_rounds": fed["head_rounds"], "rounds_all_layers": fed["rounds_all_layers"],
                "total_rounds": fed["total_rounds"], "local_epochs": fed["local_epochs"],
                "bytes_total": fed["bytes"]["total"], "model_state_bytes": fed["bytes"]["model_state_bytes"],
                "optimizer_reset": fed["optimizer_reset"], "participation": fed["participation"],
            },
            "code": {"commit": rec["env"].get("git", {}).get("commit"), "dirty": rec["env"].get("git", {}).get("dirty")},
            "reproduce": rec.get("reproduce"),
        })
    partitions = json.loads((root / "results" / "federated" / "partitions" / "summary.json").read_text(encoding="utf-8"))
    for scheme in ("iid", "day"):
        full = _sources_per_client(root, manifest, scheme)
        for c in partitions[scheme]["clients"]:
            c["sources_all"] = full.get(c["client"], {})
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": "training/acoustics/export_web.py (from saved run records; nothing is trained or re-scored)",
        "task": "vessel present / no vessel in a 3 s window (binary)",
        "dataset": {"name": "QiandaoEar22", "split_counts": counts,
                    "grouping": "recording sessions never span train / validation / test"},
        "experiments": experiments,
        "partitions": {k: partitions[k]["clients"] for k in ("iid", "day")},
        "partition_rule": partitions["rule"],
        "model": _model_summary(),
        "selection_rule": "checkpoint with the highest validation ROC-AUC; threshold = max validation balanced "
                          "accuracy; test evaluated once afterwards",
        "limitations": [
            "One training seed per configuration, so small differences between runs may be noise.",
            "Three simulated stations on one GPU; no real network, dropouts or stragglers.",
            "Training accuracy was not recorded; training loss is the class-weighted, label-smoothed loss.",
            "The model detects whether any vessel is present; it does not name vessel classes. Per-source rows "
            "show how often vessel windows containing that source were detected.",
        ],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default=str(HERE), help="training/acoustics folder holding results/ and splits/")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    data = export(Path(args.root))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, indent=1, allow_nan=False)
        f.write("\n")
    print(f"{len(data['experiments'])} experiments -> {out}")
    for e in data["experiments"]:
        t = e["test"]
        print(f"  {e['id']}: val AUC {e['selected']['val_roc_auc']:.4f}, test "
              + (f"AUC {t['roc_auc']:.4f} BA {t['balanced_accuracy']:.4f}" if t else "not evaluated"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
