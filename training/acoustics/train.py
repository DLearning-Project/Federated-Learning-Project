"""Phase 3 training: reusable train/predict/fit functions, plus the overfit test and the
centralized baseline run.

The functions take any model whose forward returns one logit per example, so
FedAvg (Phase 4) can call train_one_epoch for each client's local epochs and
predict/window_metrics for the global model.

  .venv/Scripts/python.exe train.py overfit          # step 4: memorize 20 clips
  .venv/Scripts/python.exe train.py train            # step 5: train, select on val

Every run writes results/runs/<run_id>/ (record.json, history, scores).
The test split is never touched here; see evaluate.py.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, roc_curve
from torch.utils.data import DataLoader, Subset

HERE = Path(__file__).resolve().parent
CHECKPOINT_DIR = HERE / "checkpoints"
SEED = 20261112


# --- basics ---------------------------------------------------------------------

def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def class_weights(labels: np.ndarray) -> torch.Tensor:
    """[w_no_vessel, w_vessel] = N / (2 * n_class): each class contributes equally to the loss.

    Labels (n, outputs) with -1 = masked: one row [w_no, w_yes] per output, from its unmasked labels."""
    labels = np.asarray(labels)
    if labels.ndim == 2:
        return torch.stack([class_weights(labels[labels[:, j] >= 0, j]) for j in range(labels.shape[1])])
    counts = np.bincount(np.asarray(labels, dtype=np.int64), minlength=2).astype(np.float64)
    return torch.tensor(len(labels) / (2 * counts), dtype=torch.float32)


def weighted_bce(logits: torch.Tensor, y: torch.Tensor, weights: torch.Tensor,
                 smoothing: float = 0.0) -> torch.Tensor:
    """Binary cross-entropy, each example weighted by its class weight (weighted mean).

    smoothing > 0 trains toward y * (1 - smoothing) + smoothing / 2 instead of 0 / 1,
    so the model is not pushed to ever more extreme scores.

    Two-dimensional y (batch, outputs) with -1 = masked: the mean over outputs of each
    output's weighted BCE on its unmasked labels (weights: one [w_no, w_yes] row per output).
    Masked labels add nothing to the loss or the gradient."""
    if y.dim() == 2:
        losses = []
        for j in range(y.shape[1]):
            keep = y[:, j] >= 0
            if keep.any():
                losses.append(weighted_bce(logits[keep, j], y[keep, j], weights[j], smoothing))
        return torch.stack(losses).mean() if losses else logits.sum() * 0.0
    w = weights.to(logits.device)[y.long()]
    target = y.float() * (1 - smoothing) + smoothing / 2
    per = F.binary_cross_entropy_with_logits(logits.float(), target, reduction="none")
    return (per * w).sum() / w.sum()


def _autocast(device: str, amp: bool):
    return torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp and device.startswith("cuda"))


# --- one epoch / prediction ----------------------------------------------------

def train_one_epoch(model, loader, optimizer, device: str, weights: torch.Tensor,
                    amp: bool = False, grad_clip: float | None = None, smoothing: float = 0.0) -> dict:
    model.train()
    total, n = 0.0, 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with _autocast(device, amp):
            logits = model(x)
        loss = weighted_bce(logits, y, weights, smoothing)
        loss.backward()
        if grad_clip:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        total += loss.item() * len(y)
        n += len(y)
    return {"loss": total / n}


@torch.no_grad()
def predict(model, loader, device: str) -> tuple[np.ndarray, np.ndarray]:
    """Vessel scores (sigmoid of the logit) and labels, in loader order.

    Always float32, even inside a caller's autocast: bfloat16 logits leave only a
    few hundred distinct scores, so windows tie with the threshold and the scores
    differ from the float32 ONNX model KRAKEN runs."""
    model.eval()
    scores, labels = [], []
    for x, y in loader:
        with torch.autocast("cuda", enabled=False), torch.autocast("cpu", enabled=False):
            logits = model(x.to(device).float())
        scores.append(torch.sigmoid(logits.float()).cpu().numpy())
        labels.append(y.numpy())
    return np.concatenate(scores), np.concatenate(labels).astype(np.int64)


# --- metrics -------------------------------------------------------------------

def window_metrics(scores: np.ndarray, labels: np.ndarray, threshold: float) -> dict:
    """Per-window metrics; score >= threshold means vessel."""
    labels = np.asarray(labels).astype(int)
    pred = (np.asarray(scores) >= threshold).astype(int)
    tp = int(((pred == 1) & (labels == 1)).sum())
    tn = int(((pred == 0) & (labels == 0)).sum())
    fp = int(((pred == 1) & (labels == 0)).sum())
    fn = int(((pred == 0) & (labels == 1)).sum())

    def ratio(a, b):
        return a / b if b else float("nan")

    def f1(p, r):
        return 2 * p * r / (p + r) if (p + r) else 0.0

    p1, r1 = ratio(tp, tp + fp), ratio(tp, tp + fn)
    p0, r0 = ratio(tn, tn + fn), ratio(tn, tn + fp)
    both = len(set(labels.tolist())) == 2
    return {
        "threshold": float(threshold),
        "n": int(len(labels)),
        "confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "precision_vessel": p1, "recall_vessel": r1, "f1_vessel": f1(p1, r1),
        "precision_no_vessel": p0, "recall_no_vessel": r0, "f1_no_vessel": f1(p0, r0),
        "macro_f1": (f1(p1, r1) + f1(p0, r0)) / 2,
        "accuracy": (tp + tn) / len(labels),
        "balanced_accuracy": (r1 + r0) / 2,
        "roc_auc": float(roc_auc_score(labels, scores)) if both else float("nan"),
    }


def output_metrics(scores: np.ndarray, labels: np.ndarray, thresholds, names: list[str]) -> dict:
    """window_metrics per output on its unmasked rows (label -1 = masked), plus the mean ROC-AUC.
    In each output's metrics, "vessel" means "yes" (class present) and "no_vessel" means "no"."""
    out = {}
    for j, name in enumerate(names):
        keep = labels[:, j] >= 0
        out[name] = window_metrics(scores[keep, j], labels[keep, j], thresholds[j])
    out["mean_roc_auc"] = float(np.mean([out[n]["roc_auc"] for n in names]))
    out["mean_balanced_accuracy"] = float(np.mean([out[n]["balanced_accuracy"] for n in names]))
    return out


def choose_thresholds(scores: np.ndarray, labels: np.ndarray) -> list[float]:
    """choose_threshold for each output, on its unmasked rows."""
    return [choose_threshold(scores[labels[:, j] >= 0, j], labels[labels[:, j] >= 0, j])
            for j in range(labels.shape[1])]


def choose_threshold(scores: np.ndarray, labels: np.ndarray) -> float:
    """The score threshold with the highest balanced accuracy (ties: the lowest threshold)."""
    fpr, tpr, thr = roc_curve(labels, scores)
    ok = np.isfinite(thr)
    ba = (tpr[ok] + 1 - fpr[ok]) / 2
    return float(thr[ok][np.argmax(ba)])


# --- fit -----------------------------------------------------------------------

def fit(model, train_loader, val_loader, stages: list[dict], device: str, weights: torch.Tensor,
        patience: int, out_dir: Path | None = None, amp: bool = False,
        weight_decay: float = 0.01, grad_clip: float | None = None, smoothing: float = 0.0,
        log=print) -> dict:
    """Train stage by stage, check validation ROC-AUC after every epoch, keep the best.

    stage: {"name", "epochs", "lr", optional "trainable": "head" | "all"}.
    Each stage gets a fresh AdamW and a cosine learning-rate decay over its epochs.
    Validation loss always uses the true 0 / 1 labels (no smoothing).
    Stops when ROC-AUC has not improved for `patience` epochs. On return the
    model holds the best weights, saved to out_dir/best.pt if out_dir is given.
    """
    history, best_auc, best_state, best_epoch, since_best, epoch = [], -1.0, None, 0, 0, 0
    stopped = False
    for stage in stages:
        if "trainable" in stage:
            model.set_trainable(stage["trainable"])
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=stage["lr"], weight_decay=weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(stage["epochs"], 1))
        for _ in range(stage["epochs"]):
            epoch += 1
            if device.startswith("cuda"):
                torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            lr = opt.param_groups[0]["lr"]
            tr = train_one_epoch(model, train_loader, opt, device, weights, amp, grad_clip, smoothing)
            sched.step()
            s, y = predict(model, val_loader, device)
            logits = torch.logit(torch.from_numpy(s).double(), eps=1e-7).float()
            val_loss = weighted_bce(logits, torch.from_numpy(y).float(), weights).item()
            if y.ndim == 2:  # several outputs: select on the mean ROC-AUC
                names = [str(j) for j in range(y.shape[1])]
                om = output_metrics(s, y, [0.5] * len(names), names)
                m = {"roc_auc": om["mean_roc_auc"], "balanced_accuracy": om["mean_balanced_accuracy"]}
                per_output = {"val_roc_auc_per_output": {n: om[n]["roc_auc"] for n in names},
                              "val_balanced_accuracy_at_0.5_per_output": {n: om[n]["balanced_accuracy"]
                                                                          for n in names}}
            else:
                m, per_output = window_metrics(s, y, 0.5), {}
            row = {
                "epoch": epoch, "stage": stage["name"], "lr": lr,
                "train_loss": tr["loss"], "val_loss": val_loss,
                "val_roc_auc": m["roc_auc"], "val_balanced_accuracy_at_0.5": m["balanced_accuracy"],
                **per_output,
                "seconds": time.perf_counter() - t0,
                "peak_vram_mb": (torch.cuda.max_memory_allocated() / 2**20) if device.startswith("cuda") else None,
            }
            history.append(row)
            log(f"epoch {epoch} [{stage['name']}] train_loss {row['train_loss']:.4f} "
                f"val_loss {val_loss:.4f} val_auc {m['roc_auc']:.4f} ({row['seconds']:.0f}s)")
            if m["roc_auc"] > best_auc:
                best_auc, best_epoch, since_best = m["roc_auc"], epoch, 0
                best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
            else:
                since_best += 1
                if since_best >= patience:
                    stopped = True
                    break
        if stopped:
            break

    model.load_state_dict(best_state)
    out = {"history": history, "best_epoch": best_epoch, "best_val_roc_auc": best_auc,
           "early_stopped": stopped, "best_path": None}
    if out_dir is not None:
        path = Path(out_dir) / "best.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(best_state, path)
        out["best_path"] = path
        out["best_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return out


# --- command-line runs -----------------------------------------------------------

TASKS = {
    "vessel": {"classes": ["no_vessel", "vessel"],
               "goal": "Phase 3 step 5: centralized baseline, PANN MobileNetV2 fine-tuned for vessel / no vessel, "
                       "selected on validation"},
    "craft": {"outputs": ["small_craft", "large_craft"],
              "goal": "KRAKEN stage 2: PANN MobileNetV2 fine-tuned with two independent outputs, small craft "
                      "present? and large craft present?, on vessel clips only (stage2.py craft labels, -1 = "
                      "masked), selected on validation"},
    "craft_portia": {"outputs": ["small_craft", "large_craft"],
                     "goal": "KRAKEN stage 2: as craft, plus PORTIA large-craft windows (portia.py: cargo, "
                             "passenger, tanker, tug within 1 km, split by ship, 200 per ship; small craft masked)"},
    "motorboat": {"classes": ["other_vessel", "motorboat"],
                  "goal": "KRAKEN stage 2: PANN MobileNetV2 fine-tuned for motorboat (under 12 m) / other vessel, "
                          "on vessel clips only (stage2.py labels), selected on validation"},
}


def combine_caches(parts: list[dict], out_dir: Path, name: str) -> dict:
    """One labels file and one meta file for several caches read one after another (no audio copied).
    Returns a cache-like dict; "parts" lists the original caches in order."""
    out_dir = Path(out_dir)
    key = hashlib.sha256(json.dumps([p["key"] for p in parts]).encode()).hexdigest()
    labels = np.concatenate([np.load(p["labels"]) for p in parts])
    rows = [r for p in parts for r in json.loads(Path(p["meta"]).read_text(encoding="utf-8"))["rows"]]
    paths = {"labels": out_dir / f"{name}_{key[:8]}_labels.npy", "meta": out_dir / f"{name}_{key[:8]}_meta.json"}
    np.save(paths["labels"], labels)
    paths["meta"].write_text(json.dumps({"key": key, "parts": [p["key"] for p in parts], "rows": rows}, indent=1),
                             encoding="utf-8")
    return {**paths, "key": key, "waves": parts[0]["waves"],
            "parts": [{"waves": Path(p["waves"]).name, "key": p["key"], "rows": int(len(np.load(p["labels"])))}
                      for p in parts]}


def _data(split: str, augment: bool, seed: int, task: str = "vessel"):
    import dataset
    if task == "craft_portia":
        import pandas as pd
        import portia
        import stage2
        from torch.utils.data import ConcatDataset
        q = stage2.view(split, "craft")
        p = portia.build_cache(pd.read_csv(portia.SELECTION_CSV), split)
        cache = combine_caches([q, p], dataset.CACHE_DIR, f"{split}_craft_portia")
        ds = ConcatDataset([dataset.WaveformDataset(c, augment=augment, seed=seed) for c in (q, p)])
        return cache, ds
    if task in ("motorboat", "craft"):
        import stage2
        cache = stage2.view(split, task)
        return cache, dataset.WaveformDataset(cache, augment=augment, seed=seed)
    cache = dataset.build_cache(dataset.MANIFEST, dataset.DATA_ROOT, dataset.CACHE_DIR, split)
    return cache, dataset.WaveformDataset(cache, augment=augment, seed=seed)


def _data_record(caches: dict) -> dict:
    import dataset
    return {
        "dataset": "QiandaoEar22 (official OneDrive distribution, see TRAINING.md 'Data source')",
        "license": "unknown (see TRAINING.md); no audio committed",
        "archive_hashes": "results/audit/archives.csv",
        "label_rule": "vessel = ship clip (all_far_weak kept); no vessel = 3 s windows of background files; Car-only clips excluded",
        "split_manifest": "splits/split_manifest.csv",
        "split_manifest_sha256": dataset.MANIFEST_SHA256,
        "grouping": "30-minute blocks of ship sessions with 5-minute gaps; noise sessions (see splits/split_summary.json)",
        "caches": {s: ({"parts": c["parts"], "key": c["key"]} if "parts" in c else
                       {"file": c["waves"].name, "key": c["key"]}) for s, c in caches.items()},
        "preprocessing": dataset.PREPROCESS,
    }


def run_overfit(args) -> int:
    """Step 4: memorize 10 vessel + 10 no-vessel training clips. Failure means a bug."""
    import model as model_mod
    import runs

    seed_everything(args.seed)
    rec = runs.start_record("overfit", goal="Phase 3 step 4: the model must memorize 20 training clips")
    out_dir = runs.run_dir(rec)
    cache, ds = _data("train", augment=False, seed=args.seed)
    rng = np.random.default_rng(args.seed)
    idx = np.concatenate([rng.choice(np.flatnonzero(ds.labels == c), 10, replace=False) for c in (0, 1)])
    sub = Subset(ds, idx.tolist())
    loader = DataLoader(sub, batch_size=10, shuffle=True, generator=torch.Generator().manual_seed(args.seed))
    ordered = DataLoader(sub, batch_size=20)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = model_mod.VesselDetector.from_pretrained(spec_augment=False, dropout=0.0).to(device)
    net.set_trainable("all")
    weights = class_weights(ds.labels[idx])
    opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)
    history = []
    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        tr = train_one_epoch(net, loader, opt, device, weights, amp=True)
        t1 = time.perf_counter()
        s, y = predict(net, ordered, device)
        t2 = time.perf_counter()
        m = window_metrics(s, y, 0.5)
        logits = torch.logit(torch.from_numpy(s).double(), eps=1e-7).float()
        ev_loss = weighted_bce(logits, torch.from_numpy(y).float(), weights).item()
        history.append({"epoch": epoch, "train_loss": tr["loss"], "eval_loss": ev_loss, "eval_accuracy": m["accuracy"],
                        "train_seconds": t1 - t0, "predict_seconds": t2 - t1})
        print(f"epoch {epoch} train_loss {tr['loss']:.4f} eval_loss {ev_loss:.4f} eval_acc {m['accuracy']:.3f}")
    final = history[-1]
    passed = final["eval_accuracy"] == 1.0 and final["eval_loss"] < 0.05
    rec.update({
        "data": {**_data_record({"train": cache}), "subset": {"clip_rows": idx.tolist(), "rule": "10 per class, rng seed"}},
        "model": {**model_mod.describe(), "spec_augment": False, "dropout": 0.0, "trainable": "all"},
        "training": {"loss": "class-weighted BCE", "class_weights": weights.tolist(), "optimizer": "AdamW",
                     "lr": args.lr, "weight_decay": 0.0, "batch_size": 10, "epochs": args.epochs,
                     "mixed_precision": "bfloat16 autocast (front end float32)", "augmentation": "none", "seed": args.seed},
        "results": {"history": history, "final": final,
                    "pass_rule": "eval-mode accuracy 1.0 and weighted loss < 0.05 on the 20 clips", "passed": passed},
        "reproduce": f".venv/Scripts/python.exe train.py overfit --epochs {args.epochs} --lr {args.lr} --seed {args.seed}",
        "finished_at": runs.now_iso(),
    })
    runs.save_json(out_dir / "record.json", rec)
    print(f"{'PASSED' if passed else 'FAILED'}; record: {out_dir / 'record.json'}")
    return 0 if passed else 1


def save_scores_csv(path: Path, cache: dict, scores: np.ndarray, labels: np.ndarray,
                    outputs: list[str] | None = None) -> Path:
    """One row per window: clip_id, offset_s, label, score (LF line endings).

    With outputs: label_<name> ... then score_<name> ... per output (label -1 = masked)."""
    import csv
    import json
    rows = json.loads(Path(cache["meta"]).read_text(encoding="utf-8"))["rows"]
    assert len(rows) == len(scores) == len(labels)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        if outputs:
            w.writerow(["clip_id", "offset_s", *[f"label_{n}" for n in outputs], *[f"score_{n}" for n in outputs]])
            for r, y, s in zip(rows, labels, scores):
                w.writerow([r["clip_id"], r["offset_s"], *[int(v) for v in y], *[f"{float(v):.9g}" for v in s]])
            return path
        w.writerow(["clip_id", "offset_s", "label", "score"])
        for r, y, s in zip(rows, labels, scores):
            w.writerow([r["clip_id"], r["offset_s"], int(y), f"{float(s):.9g}"])  # float32 round-trips
    return path


def plot_history(history: list[dict], best_epoch: int, path: Path) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ep = [h["epoch"] for h in history]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.5))
    a.plot(ep, [h["train_loss"] for h in history], marker="o", label="train")
    a.plot(ep, [h["val_loss"] for h in history], marker="o", label="validation")
    a.set_xlabel("epoch"); a.set_ylabel("class-weighted BCE"); a.legend()
    b.plot(ep, [h["val_roc_auc"] for h in history], marker="o", color="C2")
    b.axvline(best_epoch, color="0.6", ls="--", label=f"selected (epoch {best_epoch})")
    b.set_xlabel("epoch"); b.set_ylabel("validation ROC-AUC"); b.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def run_train(args) -> int:
    """Step 5: centralized baseline. Selects on validation; never reads the test split."""
    import dataset
    import model as model_mod
    import runs

    seed_everything(args.seed)
    task = TASKS[args.task]
    rec = runs.start_record(args.name, goal=task["goal"])
    out_dir = runs.run_dir(rec, Path(args.runs_dir))
    ckpt_dir = Path(args.checkpoint_dir) / rec["run_id"]
    train_cache, train_ds = _data("train", augment=True, seed=args.seed, task=args.task)
    val_cache, val_ds = _data("val", augment=False, seed=args.seed, task=args.task)
    if args.limit:
        rng = np.random.default_rng(args.seed)
        train_ds = Subset(train_ds, sorted(rng.choice(len(train_ds), args.limit, replace=False).tolist()))
        val_idx = sorted(rng.choice(len(val_ds), args.limit, replace=False).tolist())
        val_ds = Subset(val_ds, val_idx)
    train_labels = np.load(train_cache["labels"])
    if args.limit:
        train_labels = train_labels[train_ds.indices]
    weights = class_weights(train_labels)
    outputs = task.get("outputs")

    loader_kw = dict(batch_size=args.batch_size, num_workers=args.workers, pin_memory=True,
                     persistent_workers=args.workers > 0)
    train_loader = DataLoader(train_ds, shuffle=True, drop_last=False,
                              generator=torch.Generator().manual_seed(args.seed), **loader_kw)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kw)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = model_mod.VesselDetector.from_pretrained(spec_augment=True, dropout=0.5,
                                                   outputs=len(outputs) if outputs else 1).to(device)
    stages = [
        {"name": "head", "trainable": "head", "epochs": args.head_epochs, "lr": args.head_lr},
        {"name": "all", "trainable": "all", "epochs": args.epochs, "lr": args.lr},
    ]
    t0 = time.perf_counter()
    out = fit(net, train_loader, val_loader, stages=stages, device=device, weights=weights,
              patience=args.patience, out_dir=ckpt_dir, amp=True, weight_decay=args.weight_decay,
              grad_clip=args.grad_clip, smoothing=args.label_smoothing)
    train_seconds = time.perf_counter() - t0

    # Threshold on validation, with the selected (best) weights now loaded.
    s_val, y_val = predict(net, val_loader, device)
    if outputs:
        thresholds = choose_thresholds(s_val, y_val)
        threshold = dict(zip(outputs, thresholds))
        val_at_threshold = output_metrics(s_val, y_val, thresholds, outputs)
        val_at_half = output_metrics(s_val, y_val, [0.5] * len(outputs), outputs)
    else:
        threshold = choose_threshold(s_val, y_val)
        val_at_threshold = window_metrics(s_val, y_val, threshold)
        val_at_half = window_metrics(s_val, y_val, 0.5)
    if not args.limit:
        save_scores_csv(out_dir / "val_scores.csv", val_cache, s_val, y_val, outputs=outputs)

    def counts(labels: np.ndarray):
        if labels.ndim == 2:
            return {n: {"yes": int((labels[:, j] == 1).sum()), "no": int((labels[:, j] == 0).sum()),
                        "masked": int((labels[:, j] < 0).sum())} for j, n in enumerate(outputs)}
        return np.bincount(labels, minlength=2).tolist()

    if outputs:
        weights_rec = {n: {"no": weights[j, 0].item(), "yes": weights[j, 1].item()} for j, n in enumerate(outputs)}
    else:
        weights_rec = {task["classes"][0]: weights[0].item(), task["classes"][1]: weights[1].item()}
    plot_history(out["history"], out["best_epoch"], out_dir / "curves.png")

    rec.update({
        "data": {**_data_record({"train": train_cache, "val": val_cache}),
                 "task": args.task, **({"outputs": outputs} if outputs else {"classes": task["classes"]}),
                 **({"label_rule": __import__("stage2").TASKS["craft" if args.task == "craft_portia"
                                                               else args.task]["rule"],
                     "stage2_labels": ("results/stage2_craft_labels.json" if args.task in ("craft", "craft_portia")
                                       else "results/stage2_labels.json"),
                     "stage2_view_keys": {"train": train_cache["key"], "val": val_cache["key"]}}
                    if args.task in ("motorboat", "craft", "craft_portia") else {}),
                 **({"portia": {"rule": __import__("portia").RULE,
                                "selection": "results/portia_selection.csv",
                                "selection_record": "results/portia_selection.json",
                                "license": "CC BY 4.0 (Zenodo 21409381 v2)"}}
                    if args.task == "craft_portia" else {}),
                 "class_counts": {"train": counts(train_labels), "val": counts(y_val)},
                 "limit": args.limit or None, "test_split": "not read"},
        "augmentation": {**dataset.AUGMENT, "spec_augment": "PANN SpecAugmentation (2 time stripes of up to 64 "
                                                            "frames, 2 frequency stripes of up to 8 mel bins)"},
        "model": {**model_mod.describe(len(outputs) if outputs else 1), "dropout": 0.5},
        "training": {
            "loss": ("binary cross-entropy, each example weighted by its class weight N/(2 n_class)" +
                     ("; per output on its unmasked labels (weights from its unmasked training labels), "
                      "then the mean over outputs" if outputs else "")),
            "label_smoothing": args.label_smoothing,
            "class_weights": weights_rec,
            "optimizer": "AdamW, fresh per stage", "weight_decay": args.weight_decay,
            "schedule": "cosine decay over each stage's epochs, stepped per epoch",
            "stages": stages, "batch_size": args.batch_size, "early_stopping": {"metric": "val ROC-AUC",
                                                                               "patience": args.patience},
            "mixed_precision": "bfloat16 autocast for training steps only; normalization and STFT / log-Mel "
                               "in float32; all scoring (validation, threshold) in float32",
            "grad_clip": args.grad_clip, "seed": args.seed, "dataloader_workers": args.workers,
            "device": device,
        },
        "results": {
            "history": out["history"],
            "epochs_run": len(out["history"]),
            "early_stopped": out["early_stopped"],
            "train_seconds": train_seconds,
            "peak_vram_mb": max((h["peak_vram_mb"] or 0) for h in out["history"]),
        },
        "selection": {
            "rule": ("epoch with the highest mean validation ROC-AUC over outputs; per output, threshold = max "
                     "validation balanced accuracy on its unmasked clips" if outputs else
                     "epoch with the highest validation ROC-AUC; threshold = max validation balanced accuracy"),
            "best_epoch": out["best_epoch"],
            "best_val_roc_auc": out["best_val_roc_auc"],
            "checkpoint": (out["best_path"].relative_to(HERE).as_posix() if out["best_path"].is_relative_to(HERE)
                           else str(out["best_path"])),
            "checkpoint_sha256": out.get("best_sha256"),
            "threshold": threshold,
            "val_at_threshold": val_at_threshold,
            "val_at_0.5": val_at_half,
            "val_scores": "val_scores.csv" if not args.limit else None,
            "test": "not evaluated here; see evaluate.py (once)",
        },
        "reproduce": ".venv/Scripts/python.exe train.py train " + " ".join(
            f"--{k.replace('_', '-')} {v}" for k, v in vars(args).items()
            if k not in ("cmd", "runs_dir", "checkpoint_dir") and v is not None),
        "finished_at": runs.now_iso(),
    })
    runs.save_json(out_dir / "record.json", rec)
    if outputs:
        for n in outputs:
            print(f"{n}: val ROC-AUC {val_at_threshold[n]['roc_auc']:.4f}, threshold {threshold[n]:.4f}, "
                  f"val balanced accuracy {val_at_threshold[n]['balanced_accuracy']:.4f}")
    else:
        print(f"best epoch {out['best_epoch']}, val ROC-AUC {out['best_val_roc_auc']:.4f}, "
              f"threshold {threshold:.4f}, val balanced accuracy {val_at_threshold['balanced_accuracy']:.4f}")
    print(f"record: {out_dir / 'record.json'}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Phase 3 training")
    sub = ap.add_subparsers(dest="cmd", required=True)
    o = sub.add_parser("overfit")
    o.add_argument("--epochs", type=int, default=40)
    o.add_argument("--lr", type=float, default=1e-3)
    o.add_argument("--seed", type=int, default=SEED)
    t = sub.add_parser("train")
    t.add_argument("--name", default="baseline")
    t.add_argument("--task", default="vessel", choices=sorted(TASKS),
                   help="vessel = stage 1; motorboat = stage 2 run 1; craft = stage 2 two outputs "
                        "(small / large craft present?); craft_portia = craft plus PORTIA large craft")
    t.add_argument("--batch-size", type=int, default=16)
    t.add_argument("--head-epochs", type=int, default=2)
    t.add_argument("--head-lr", type=float, default=1e-3)
    t.add_argument("--epochs", type=int, default=15, help="max epochs of full fine-tuning")
    t.add_argument("--lr", type=float, default=1e-4)
    t.add_argument("--weight-decay", type=float, default=0.01)
    t.add_argument("--patience", type=int, default=4)
    t.add_argument("--grad-clip", type=float, default=None)
    t.add_argument("--label-smoothing", type=float, default=0.0)
    t.add_argument("--workers", type=int, default=4)
    t.add_argument("--seed", type=int, default=SEED)
    t.add_argument("--limit", type=int, default=0, help="smoke test: use only this many train and val clips")
    t.add_argument("--runs-dir", default=str(HERE / "results" / "runs"))
    t.add_argument("--checkpoint-dir", default=str(CHECKPOINT_DIR))
    args = ap.parse_args()
    if args.cmd == "overfit":
        return run_overfit(args)
    if args.cmd == "train":
        import runs
        with runs.keep_awake():
            return run_train(args)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
