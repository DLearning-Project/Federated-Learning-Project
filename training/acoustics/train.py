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
    """[w_no_vessel, w_vessel] = N / (2 * n_class): each class contributes equally to the loss."""
    counts = np.bincount(np.asarray(labels, dtype=np.int64), minlength=2).astype(np.float64)
    return torch.tensor(len(labels) / (2 * counts), dtype=torch.float32)


def weighted_bce(logits: torch.Tensor, y: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Binary cross-entropy, each example weighted by its class weight (weighted mean)."""
    w = weights.to(logits.device)[y.long()]
    per = F.binary_cross_entropy_with_logits(logits.float(), y.float(), reduction="none")
    return (per * w).sum() / w.sum()


def _autocast(device: str, amp: bool):
    return torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp and device.startswith("cuda"))


# --- one epoch / prediction ----------------------------------------------------

def train_one_epoch(model, loader, optimizer, device: str, weights: torch.Tensor,
                    amp: bool = False, grad_clip: float | None = None) -> dict:
    model.train()
    total, n = 0.0, 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with _autocast(device, amp):
            logits = model(x)
        loss = weighted_bce(logits, y, weights)
        loss.backward()
        if grad_clip:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        total += loss.item() * len(y)
        n += len(y)
    return {"loss": total / n}


@torch.no_grad()
def predict(model, loader, device: str, amp: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Vessel scores (sigmoid of the logit) and labels, in loader order."""
    model.eval()
    scores, labels = [], []
    for x, y in loader:
        with _autocast(device, amp):
            logits = model(x.to(device))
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


def choose_threshold(scores: np.ndarray, labels: np.ndarray) -> float:
    """The score threshold with the highest balanced accuracy (ties: the lowest threshold)."""
    fpr, tpr, thr = roc_curve(labels, scores)
    ok = np.isfinite(thr)
    ba = (tpr[ok] + 1 - fpr[ok]) / 2
    return float(thr[ok][np.argmax(ba)])


# --- fit -----------------------------------------------------------------------

def fit(model, train_loader, val_loader, stages: list[dict], device: str, weights: torch.Tensor,
        patience: int, out_dir: Path | None = None, amp: bool = False,
        weight_decay: float = 0.01, grad_clip: float | None = None, log=print) -> dict:
    """Train stage by stage, check validation ROC-AUC after every epoch, keep the best.

    stage: {"name", "epochs", "lr", optional "trainable": "head" | "all"}.
    Each stage gets a fresh AdamW and a cosine learning-rate decay over its epochs.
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
            tr = train_one_epoch(model, train_loader, opt, device, weights, amp, grad_clip)
            sched.step()
            s, y = predict(model, val_loader, device, amp)
            logits = torch.logit(torch.from_numpy(s).double(), eps=1e-7).float()
            val_loss = weighted_bce(logits, torch.from_numpy(y).float(), weights).item()
            m = window_metrics(s, y, 0.5)
            row = {
                "epoch": epoch, "stage": stage["name"], "lr": lr,
                "train_loss": tr["loss"], "val_loss": val_loss,
                "val_roc_auc": m["roc_auc"], "val_balanced_accuracy_at_0.5": m["balanced_accuracy"],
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

def _data(split: str, augment: bool, seed: int):
    import dataset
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
        "caches": {s: {"file": c["waves"].name, "key": c["key"]} for s, c in caches.items()},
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
        s, y = predict(net, ordered, device, amp=True)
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


def main() -> int:
    ap = argparse.ArgumentParser(description="Phase 3 training")
    sub = ap.add_subparsers(dest="cmd", required=True)
    o = sub.add_parser("overfit")
    o.add_argument("--epochs", type=int, default=40)
    o.add_argument("--lr", type=float, default=1e-3)
    o.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()
    if args.cmd == "overfit":
        return run_overfit(args)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
