"""Phase 4: FedAvg with 3 simulated stations, IID and non-IID (by recording day).

The stations are simulated one after another on one GPU. Each round every
station starts from the global weights, trains locally with a fresh AdamW, and
sends its weights back; the server averages them weighted by each station's
number of training windows (McMahan et al. 2017). Everything else matches the
Phase 3 centralized run 2 (pretrained PANN MobileNetV2, head warm-up then all
layers, lr 3e-5 with cosine decay, label smoothing 0.1, batch 16), so the only
difference is how the training data is held.

  .venv/Scripts/python.exe fedavg.py partitions                 # save both partition manifests
  .venv/Scripts/python.exe fedavg.py train --scheme iid         # one FedAvg run
  .venv/Scripts/python.exe fedavg.py train --scheme day --local-epochs 3 --rounds 5

Partitions (training split only; validation and test are untouched):
  iid: every window goes to a random station, stratified by label.
  day: vessel windows by recording day (A: 24-25 June, B: 26 June, C: 28 June).
       Background files have no date, so each station gets its own contiguous
       stretch of background (whole 5-minute files, in time order), sized so
       every station has about the same vessel share. The skew is in recording
       conditions, not in labels.

Every run writes results/runs/<run_id>/ (record.json, rounds, val scores).
The test split is never read here; see evaluate.py.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

import train

HERE = Path(__file__).resolve().parent
PARTITION_DIR = HERE / "results" / "federated" / "partitions"
CLIENTS = 3
CLIENT_NAMES = ["Station A", "Station B", "Station C"]
DAY_CLIENTS = [("20220624", "20220625"), ("20220626",), ("20220628",)]
SCHEMES = ("iid", "day")
PARTITION_SEED = 20261205


# --- aggregation ------------------------------------------------------------------

def aggregation_weights(sizes) -> list[float]:
    """FedAvg weight of each client: n_k / n."""
    sizes = np.asarray(sizes, dtype=np.float64)
    return (sizes / sizes.sum()).tolist()


def average_states(states: list[dict], sizes) -> dict:
    """Weighted average of state dicts (FedAvg).

    Floating-point tensors (weights, BatchNorm running mean / variance) are
    averaged with weights n_k / n. Integer buffers (BatchNorm num_batches_tracked)
    cannot be averaged meaningfully; the largest value is kept."""
    keys = list(states[0])
    if any(list(s) != keys for s in states[1:]):
        raise ValueError("clients sent state dicts with different keys")
    w = aggregation_weights(sizes)
    out = {}
    for k in keys:
        ref = states[0][k]
        if ref.is_floating_point():
            acc = torch.zeros_like(ref, dtype=torch.float64)
            for s, wk in zip(states, w):
                acc += s[k].double() * wk
            out[k] = acc.to(ref.dtype)
        else:
            out[k] = torch.stack([s[k] for s in states]).max(dim=0).values
    return out


def state_bytes(state: dict) -> int:
    return int(sum(t.numel() * t.element_size() for t in state.values()))


# --- partitions -------------------------------------------------------------------

def partition_iid(labels: np.ndarray, clients: int = CLIENTS, seed: int = PARTITION_SEED) -> list[np.ndarray]:
    """Random windows per client, stratified by label (sizes differ by at most one per class)."""
    rng = np.random.default_rng(seed)
    parts = [[] for _ in range(clients)]
    for c in np.unique(labels):
        idx = rng.permutation(np.flatnonzero(labels == c))
        for k, chunk in enumerate(np.array_split(idx, clients)):
            parts[k].append(chunk)
    return [np.sort(np.concatenate(p)) for p in parts]


def _whole_files(targets: np.ndarray, n_files: int) -> np.ndarray:
    """Split n_files among clients in proportion to targets (largest remainder, at least one each)."""
    exact = targets / targets.sum() * n_files
    counts = np.maximum(np.floor(exact).astype(int), 1)
    while counts.sum() > n_files:
        counts[np.argmax(counts - exact)] -= 1
    while counts.sum() < n_files:
        counts[np.argmax(exact - counts)] += 1
    return counts


def partition_by_day(df: pd.DataFrame, day_clients=DAY_CLIENTS) -> list[np.ndarray]:
    """Vessel windows by recording day; background in contiguous whole files sized to each client's vessel share.

    df: training rows in cache order with columns label, recording (ship recordings start with YYYYMMDD;
    background recordings are SESSION/FILE)."""
    label = df["label"].to_numpy()
    rec = df["recording"].astype(str).to_numpy()
    ship = label == 1
    day = np.array([r[:8] for r in rec])
    parts = []
    for days in day_clients:
        parts.append(list(np.flatnonzero(ship & np.isin(day, days))))
    missing = ship & ~np.isin(day, [d for ds in day_clients for d in ds])
    if missing.any():
        raise ValueError(f"vessel days not assigned to a client: {sorted(set(day[missing]))}")
    noise_files = sorted(set(rec[~ship]))
    counts = _whole_files(np.array([len(p) for p in parts], float), len(noise_files))
    start = 0
    for k, n in enumerate(counts):
        mine = noise_files[start:start + n]
        parts[k].extend(np.flatnonzero(~ship & np.isin(rec, mine)))
        start += n
    return [np.sort(np.asarray(p, dtype=np.int64)) for p in parts]


def train_rows() -> pd.DataFrame:
    """Training rows of the split manifest in cache order (checked against the cache)."""
    import json

    import dataset
    m = pd.read_csv(dataset.MANIFEST, dtype={"recording": str})
    df = m[m["split"] == "train"].reset_index(drop=True)
    cache = dataset.build_cache(dataset.MANIFEST, dataset.DATA_ROOT, dataset.CACHE_DIR, "train")
    rows = json.loads(Path(cache["meta"]).read_text(encoding="utf-8"))["rows"]
    if len(rows) != len(df) or any(r["clip_id"] != c or float(r["offset_s"]) != float(o)
                                   for r, c, o in zip(rows, df["clip_id"], df["offset_s"])):
        raise RuntimeError("training cache rows do not match the manifest order")
    return df


def make_partition(scheme: str, df: pd.DataFrame) -> list[np.ndarray]:
    if scheme == "iid":
        return partition_iid(df["label"].to_numpy(), CLIENTS, PARTITION_SEED)
    if scheme == "day":
        return partition_by_day(df, DAY_CLIENTS)
    raise ValueError(scheme)


def partition_summary(df: pd.DataFrame, parts: list[np.ndarray]) -> list[dict]:
    out = []
    for name, p in zip(CLIENT_NAMES, parts):
        sub = df.iloc[p]
        ship = sub[sub["label"] == 1]
        out.append({
            "client": name,
            "windows": int(len(p)),
            "vessel": int((sub["label"] == 1).sum()),
            "no_vessel": int((sub["label"] == 0).sum()),
            "vessel_share": float((sub["label"] == 1).mean()),
            "recording_days": {d: int(n) for d, n in ship["recording"].str[:8].value_counts().sort_index().items()},
            "ship_sessions": int(ship["group"].nunique()),
            "background_files": int(sub.loc[sub["label"] == 0, "recording"].nunique()),
            # Windows in which each sound source is heard (a window can hold several), top 8.
            "sources_top": {t: int(n) for t, n in ship["sources"].fillna("").str.split("&")
                            .apply(lambda s: sorted({x.split(":")[0] for x in s if x})).explode()
                            .value_counts().head(8).items()},
            "multiple_sources_share": float((ship["multi"] == "M").mean()) if len(ship) else 0.0,
            "closest_distance": {d: int(n) for d, n in ship["closest_distance"].value_counts().sort_index().items()},
        })
    return out


def save_partition(scheme: str, df: pd.DataFrame, parts: list[np.ndarray]) -> dict:
    PARTITION_DIR.mkdir(parents=True, exist_ok=True)
    client = np.full(len(df), -1)
    for k, p in enumerate(parts):
        client[p] = k
    out = df[["clip_id", "offset_s", "label", "recording"]].copy()
    out["client"] = [CLIENT_NAMES[k] for k in client]
    path = PARTITION_DIR / f"{scheme}.csv"
    out.to_csv(path, index=False, lineterminator="\n")
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    return {"path": path.relative_to(HERE).as_posix(), "sha256": sha}


def run_partitions(args) -> int:
    import runs
    df = train_rows()
    summary = {"seed": PARTITION_SEED, "rule": __doc__.split("Partitions")[1].split("Every run")[0].strip()}
    for scheme in SCHEMES:
        parts = make_partition(scheme, df)
        summary[scheme] = {**save_partition(scheme, df, parts), "clients": partition_summary(df, parts)}
        for c in summary[scheme]["clients"]:
            print(f"{scheme:4s} {c['client']}: {c['windows']} windows, {c['vessel']} vessel, "
                  f"{c['no_vessel']} background, days {c['recording_days']}")
    runs.save_json(PARTITION_DIR / "summary.json", summary)
    return 0


# --- training ---------------------------------------------------------------------

def cosine_lr(base: float, t: int, total: int) -> float:
    """Same values as CosineAnnealingLR(T_max=total) stepped once per epoch, at epoch t (0-based)."""
    return base * (1 + math.cos(math.pi * t / max(total, 1))) / 2


def local_update(net, global_state: dict, loader, mode: str, lrs: list[float], device: str,
                 weights: torch.Tensor, args) -> tuple[dict, list[float]]:
    """One client's round: start from the global weights, fresh AdamW, len(lrs) local epochs."""
    net.load_state_dict(global_state)
    net.set_trainable(mode)
    opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=lrs[0],
                            weight_decay=args.weight_decay)
    losses = []
    for lr in lrs:
        for g in opt.param_groups:
            g["lr"] = lr
        losses.append(train.train_one_epoch(net, loader, opt, device, weights, amp=True,
                                            smoothing=args.label_smoothing)["loss"])
    return {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}, losses


def evaluate_val(net, val_loader, device: str, weights: torch.Tensor) -> tuple[dict, np.ndarray, np.ndarray]:
    s, y = train.predict(net, val_loader, device)
    logits = torch.logit(torch.from_numpy(s).double(), eps=1e-7).float()
    loss = train.weighted_bce(logits, torch.from_numpy(y).float(), weights).item()
    m = train.window_metrics(s, y, 0.5)
    return {"val_loss": loss, "val_roc_auc": m["roc_auc"], "val_balanced_accuracy_at_0.5": m["balanced_accuracy"],
            "val_accuracy_at_0.5": m["accuracy"]}, s, y


def plot_rounds(history: list[dict], best_round: int, path: Path) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    r = [h["round"] for h in history]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.5))
    a.plot(r, [h["val_loss"] for h in history], marker="o", label="global, validation")
    for k, name in enumerate(CLIENT_NAMES):
        a.plot(r, [h["client_train_loss"][k] for h in history], ls="--", label=f"{name}, local training")
    a.set_xlabel("round"); a.set_ylabel("class-weighted BCE"); a.legend(fontsize=8)
    b.plot(r, [h["val_roc_auc"] for h in history], marker="o", color="C2", label="global model")
    if history and history[0].get("client_val_roc_auc"):
        for k, name in enumerate(CLIENT_NAMES):
            b.plot(r, [h["client_val_roc_auc"][k] for h in history], ls=":", label=f"{name} before averaging")
    b.axvline(best_round, color="0.6", ls="--", label=f"selected (round {best_round})")
    b.set_xlabel("round"); b.set_ylabel("validation ROC-AUC"); b.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def run_train(args) -> int:
    import dataset
    import model as model_mod
    import runs

    train.seed_everything(args.seed)
    name = args.name or f"fedavg_{args.scheme}_E{args.local_epochs}"
    rec = runs.start_record(name, goal=f"Phase 4: FedAvg, {CLIENTS} simulated stations, {args.scheme} partition, "
                                       f"{args.local_epochs} local epoch(s) per round; selected on validation")
    out_dir = runs.run_dir(rec, Path(args.runs_dir))
    ckpt_dir = Path(args.checkpoint_dir) / rec["run_id"]

    df = train_rows()
    parts = make_partition(args.scheme, df)
    part_file = save_partition(args.scheme, df, parts)
    train_cache, train_ds = train._data("train", augment=True, seed=args.seed)
    val_cache, val_ds = train._data("val", augment=False, seed=args.seed)
    train_labels = np.load(train_cache["labels"])
    sizes = [len(p) for p in parts]
    agg_w = aggregation_weights(sizes)
    client_weights = [train.class_weights(train_labels[p]) for p in parts]
    val_weights = train.class_weights(train_labels)  # validation loss as in Phase 3

    loader_kw = dict(batch_size=args.batch_size, num_workers=args.workers, pin_memory=True,
                     persistent_workers=args.workers > 0)
    client_loaders = [DataLoader(Subset(train_ds, p.tolist()), shuffle=True,
                                 generator=torch.Generator().manual_seed(args.seed + k), **loader_kw)
                      for k, p in enumerate(parts)]
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kw)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = model_mod.VesselDetector.from_pretrained(spec_augment=True, dropout=0.5).to(device)
    global_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    model_bytes = state_bytes(global_state)
    net.set_trainable("head")
    head_bytes = int(sum(p.numel() * p.element_size() for p in net.parameters() if p.requires_grad))

    E = args.local_epochs
    schedule = ([("head", r) for r in range(args.head_rounds)] + [("all", r) for r in range(args.rounds)])
    history, best = [], {"auc": -1.0, "round": 0, "state": None}
    bytes_sent = 0
    t_start = time.perf_counter()
    for rnd, (mode, r) in enumerate(schedule, start=1):
        if device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        n_stage = args.head_rounds if mode == "head" else args.rounds
        base = args.head_lr if mode == "head" else args.lr
        lrs = [cosine_lr(base, r * E + e, n_stage * E) for e in range(E)]
        states, losses, client_auc = [], [], []
        for k in range(CLIENTS):
            st, ls = local_update(net, global_state, client_loaders[k], mode, lrs, device, client_weights[k], args)
            states.append(st)
            losses.append(ls)
            if args.eval_clients:
                client_auc.append(evaluate_val(net, val_loader, device, val_weights)[0]["val_roc_auc"])
        global_state = average_states(states, sizes)
        net.load_state_dict(global_state)
        m, _, _ = evaluate_val(net, val_loader, device, val_weights)
        # Download + upload of the full state dict per client per round.
        bytes_sent += 2 * CLIENTS * model_bytes
        row = {
            "round": rnd, "stage": mode, "lr_per_local_epoch": lrs,
            "client_train_loss": [float(np.mean(ls)) for ls in losses],
            "client_train_loss_per_epoch": losses,
            **m,
            "client_val_roc_auc": client_auc or None,
            "bytes_sent_cumulative": bytes_sent,
            "seconds": time.perf_counter() - t0,
            "peak_vram_mb": (torch.cuda.max_memory_allocated() / 2**20) if device.startswith("cuda") else None,
        }
        history.append(row)
        extra = (" clients " + " ".join(f"{a:.3f}" for a in client_auc)) if client_auc else ""
        print(f"round {rnd} [{mode}] val_loss {m['val_loss']:.4f} val_auc {m['val_roc_auc']:.4f}{extra} "
              f"({row['seconds']:.0f}s)", flush=True)
        if m["val_roc_auc"] > best["auc"]:
            best = {"auc": m["val_roc_auc"], "round": rnd, "state": copy.deepcopy(global_state)}
    train_seconds = time.perf_counter() - t_start

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_path = ckpt_dir / "best.pt"
    torch.save(best["state"], best_path)
    net.load_state_dict(best["state"])
    s_val, y_val = train.predict(net, val_loader, device)
    threshold = train.choose_threshold(s_val, y_val)
    train.save_scores_csv(out_dir / "val_scores.csv", val_cache, s_val, y_val)
    plot_rounds(history, best["round"], out_dir / "curves.png")

    rec.update({
        "data": {**train._data_record({"train": train_cache, "val": val_cache}),
                 "task": "vessel", "classes": ["no_vessel", "vessel"],
                 "class_counts": {"train": np.bincount(train_labels, minlength=2).tolist(),
                                  "val": np.bincount(y_val, minlength=2).tolist()},
                 "test_split": "not read"},
        "federated": {
            "algorithm": "FedAvg (McMahan et al. 2017), simulated sequentially on one GPU",
            "scheme": args.scheme,
            "partition_rule": __doc__.split("Partitions")[1].split("Every run")[0].strip(),
            "partition_manifest": part_file,
            "partition_seed": PARTITION_SEED if args.scheme == "iid" else None,
            "clients": partition_summary(df, parts),
            "client_sample_counts": sizes,
            "aggregation_weights": agg_w,
            "aggregation": "weighted mean of every floating-point tensor in the state dict (weights and "
                           "BatchNorm running statistics); num_batches_tracked = max over clients",
            "participation": "all clients every round",
            "head_rounds": args.head_rounds, "rounds_all_layers": args.rounds,
            "total_rounds": len(schedule), "local_epochs": E,
            "optimizer_reset": "fresh AdamW per client per round (moments not kept between rounds)",
            "client_class_weights": [w.tolist() for w in client_weights],
            "bytes": {"model_state_bytes": model_bytes, "head_parameter_bytes": head_bytes,
                      "rule": "every round each client downloads and uploads the full float32 state dict",
                      "total": bytes_sent,
                      "note": "head-only rounds could send only the head; counted as full here"},
        },
        "augmentation": {**dataset.AUGMENT, "spec_augment": "PANN SpecAugmentation (as Phase 3)"},
        "model": {**model_mod.describe(1), "dropout": 0.5},
        "training": {
            "loss": "binary cross-entropy, each example weighted by its client's class weight N/(2 n_class)",
            "label_smoothing": args.label_smoothing, "optimizer": "AdamW", "weight_decay": args.weight_decay,
            "schedule": "cosine decay over each stage's local epochs (round r, local epoch e -> t = r*E + e), "
                        "same values as Phase 3's per-epoch CosineAnnealingLR",
            "head_lr": args.head_lr, "lr": args.lr, "batch_size": args.batch_size,
            "early_stopping": "none (all rounds run; best round selected on validation)",
            "mixed_precision": "bfloat16 autocast for training steps; scoring in float32",
            "seed": args.seed, "dataloader_workers": args.workers, "device": device,
            "comparable_to": "Phase 3 run 2 (20261113-005739_lr3e-5_ls0.1): same start weights, lr, smoothing, "
                             "batch; 2 head epochs + up to 15 all-layer epochs of the full training data",
        },
        "results": {"history": history, "train_seconds": train_seconds,
                    "peak_vram_mb": max((h["peak_vram_mb"] or 0) for h in history)},
        "selection": {
            "rule": "round with the highest global-model validation ROC-AUC; threshold = max validation "
                    "balanced accuracy",
            "best_round": best["round"], "best_val_roc_auc": best["auc"],
            "checkpoint": best_path.relative_to(HERE).as_posix() if best_path.is_relative_to(HERE) else str(best_path),
            "checkpoint_sha256": hashlib.sha256(best_path.read_bytes()).hexdigest(),
            "threshold": threshold,
            "val_at_threshold": train.window_metrics(s_val, y_val, threshold),
            "val_at_0.5": train.window_metrics(s_val, y_val, 0.5),
            "val_scores": "val_scores.csv",
            "test": "not evaluated here; see evaluate.py (once)",
        },
        "reproduce": ".venv/Scripts/python.exe fedavg.py train " + " ".join(
            (f"--{k.replace('_', '-')}" if isinstance(v, bool) else f"--{k.replace('_', '-')} {v}")
            for k, v in vars(args).items()
            if k not in ("cmd", "runs_dir", "checkpoint_dir") and v is not None and v is not False),
        "finished_at": runs.now_iso(),
    })
    runs.save_json(out_dir / "record.json", rec)
    print(f"best round {best['round']}, val ROC-AUC {best['auc']:.4f}, threshold {threshold:.4f}; "
          f"{train_seconds / 60:.1f} min, {bytes_sent / 2**20:.0f} MiB sent")
    print(f"record: {out_dir / 'record.json'}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Phase 4 FedAvg")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("partitions")
    t = sub.add_parser("train")
    t.add_argument("--scheme", choices=SCHEMES, required=True)
    t.add_argument("--name", default=None)
    t.add_argument("--local-epochs", type=int, default=1)
    t.add_argument("--head-rounds", type=int, default=2)
    t.add_argument("--rounds", type=int, default=15, help="rounds with all layers trainable")
    t.add_argument("--head-lr", type=float, default=1e-3)
    t.add_argument("--lr", type=float, default=3e-5)
    t.add_argument("--weight-decay", type=float, default=0.01)
    t.add_argument("--label-smoothing", type=float, default=0.1)
    t.add_argument("--batch-size", type=int, default=16)
    t.add_argument("--workers", type=int, default=2)
    t.add_argument("--seed", type=int, default=train.SEED)
    t.add_argument("--eval-clients", action="store_true",
                   help="also score each client's local model on validation before averaging")
    t.add_argument("--runs-dir", default=str(HERE / "results" / "runs"))
    t.add_argument("--checkpoint-dir", default=str(train.CHECKPOINT_DIR))
    args = ap.parse_args()
    if args.cmd == "partitions":
        return run_partitions(args)
    import runs
    with runs.keep_awake():
        return run_train(args)


if __name__ == "__main__":
    raise SystemExit(main())
