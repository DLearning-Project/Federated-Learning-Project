"""Experiment (2026-11-17): fine-tune the PANN network on HearMyShip instead of keeping it frozen.

  .venv/Scripts/python.exe stage2_finetune.py     # -> results/stage2_cv/finetune_hms.json

Same yardsticks as stage2_cv.py: 5 folds by recording day on HearMyShip (per pass, small craft and
large craft), and cross-site: trained on all of HearMyShip, scored on QiandaoEar22 train + val (the
test split is not read). Early stopping uses whole days held out from each training part (20%), never
the test days. Settings as stage 2 run 2: VesselDetector(outputs=2) from the AudioSet checkpoint,
head 2 epochs at 1e-3, then all layers up to 15 epochs at 3e-5, patience 4, label smoothing 0.1,
class-weighted BCE, batch 16, random time shift. Compare with the frozen network + linear classifier
(hms__pann_frozen+demon+lofar: 0.895 by day; transfer to QiandaoEar22 0.577, frozen PANN alone 0.603).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

import stage2_cv

HERE = Path(__file__).resolve().parent
SEED = 20261117
OUTPUTS = ["small", "large"]


class Windows(Dataset):
    """(waveform, labels) for given rows of a waves .npy; random circular shift when augment."""

    def __init__(self, waves_path: Path, rows: np.ndarray, labels: np.ndarray, augment: bool = False, seed: int = 0):
        self.waves_path, self.rows, self.labels = Path(waves_path), np.asarray(rows), np.asarray(labels)
        self.augment, self.seed, self._w, self._rng = augment, seed, None, None

    def __getstate__(self):
        return {**self.__dict__, "_w": None, "_rng": None}

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        if self._w is None:
            self._w = np.load(self.waves_path, mmap_mode="r")
            info = torch.utils.data.get_worker_info()
            self._rng = np.random.default_rng([self.seed, info.id if info else 0])
        x = np.array(self._w[self.rows[i]], dtype=np.float32)
        if self.augment:
            x = np.roll(x, int(self._rng.integers(0, len(x))))
        return torch.from_numpy(x), torch.as_tensor(self.labels[i], dtype=torch.float32)


def inner_split(t: pd.DataFrame, train_idx: np.ndarray, share: float = 0.2, seed: int = SEED):
    """Whole days of the training part for early stopping (about `share` of its windows), both classes."""
    rng = np.random.default_rng(seed)
    part = t.loc[train_idx]
    days = list(part["group"].unique())
    for _ in range(100):
        rng.shuffle(days)
        stop, n = [], 0
        for d in days:
            if n >= share * len(part):
                break
            stop.append(d)
            n += int((part["group"] == d).sum())
        mask = part["group"].isin(stop).to_numpy()
        if set(part.loc[mask, "small"]) == {0, 1}:
            return train_idx[~mask], train_idx[mask]
    raise RuntimeError("could not find early-stopping days with both classes")


def _train(waves: Path, rows_fit, y_fit, rows_stop, y_stop, device: str, log=print):
    import model as model_mod
    import train
    train.seed_everything(SEED)
    net = model_mod.VesselDetector.from_pretrained(spec_augment=True, dropout=0.5, outputs=2).to(device)
    kw = dict(batch_size=16, num_workers=4, pin_memory=True, persistent_workers=True)
    fit_loader = DataLoader(Windows(waves, rows_fit, y_fit, augment=True, seed=SEED), shuffle=True,
                            generator=torch.Generator().manual_seed(SEED), **kw)
    stop_loader = DataLoader(Windows(waves, rows_stop, y_stop), shuffle=False, **kw)
    stages = [{"name": "head", "trainable": "head", "epochs": 2, "lr": 1e-3},
              {"name": "all", "trainable": "all", "epochs": 15, "lr": 3e-5}]
    out = train.fit(net, fit_loader, stop_loader, stages, device, train.class_weights(y_fit), patience=4,
                    amp=True, weight_decay=0.01, smoothing=0.1, log=log)
    return net, out


def _predict(net, waves: Path, rows, device: str) -> np.ndarray:
    import train
    loader = DataLoader(Windows(waves, rows, np.zeros((len(rows), 2))), batch_size=64, shuffle=False)
    return train.predict(net, loader, device)[0]


def _metrics(t: pd.DataFrame, p: np.ndarray) -> dict:
    out = {}
    for j, o in enumerate(OUTPUTS):
        k = (t[o] >= 0).to_numpy()
        tk = t[k].reset_index(drop=True)
        out[o] = {"per_window": stage2_cv._window_metrics(tk[o].to_numpy(), p[k, j]),
                  "per_pass": stage2_cv.pass_metrics(tk, p[k, j], o)}
    return out


def run() -> Path:
    import runs
    code_git = runs.envinfo.git_info(HERE)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t, views = stage2_cv.load_table_hms()
    waves = Path(views[0]["waves"])
    y = t[OUTPUTS].to_numpy()
    p = np.full((len(t), 2), np.nan)
    folds = []
    t0 = time.perf_counter()
    for k, (tr, te) in enumerate(stage2_cv.make_folds(t, seed=stage2_cv.SEED)):
        fit_idx, stop_idx = inner_split(t, tr)
        net, out = _train(waves, t.loc[fit_idx, "view_row"].to_numpy(), y[fit_idx],
                          t.loc[stop_idx, "view_row"].to_numpy(), y[stop_idx], device,
                          log=lambda m, k=k: print(f"fold {k}: {m}", flush=True))
        p[te] = _predict(net, waves, t.loc[te, "view_row"].to_numpy(), device)
        m = _metrics(t.loc[te].reset_index(drop=True), p[te])
        folds.append({"fold": k, "best_epoch": out["best_epoch"], "early_stop_days": int(t.loc[stop_idx, "group"].nunique()),
                      "small_per_pass": m["small"]["per_pass"]["all"]["balanced_accuracy"]})
        print(f"fold {k}: small craft per pass {folds[-1]['small_per_pass']:.3f}", flush=True)
    cv = _metrics(t, p)
    # cross-site: all of HearMyShip (early stopping on 20% of its days), scored on QiandaoEar22 train + val
    fit_idx, stop_idx = inner_split(t, t.index.to_numpy())
    net, out = _train(waves, t.loc[fit_idx, "view_row"].to_numpy(), y[fit_idx],
                      t.loc[stop_idx, "view_row"].to_numpy(), y[stop_idx], device,
                      log=lambda m: print(f"all: {m}", flush=True))
    q, qviews = stage2_cv.load_table(("train", "val"))
    qp = np.concatenate([train_predict_batch(net, w, device) for w in stage2_cv.iter_waves(q, qviews, ("train", "val"))])
    transfer = _metrics(q, qp)
    res = {"made_at": runs.now_iso(), "code_git": code_git, "experiment": "fine-tune PANN on HearMyShip",
           "settings": "run 2 settings; early stopping on 20% of training days; folds as stage2_cv (by day)",
           "minutes": (time.perf_counter() - t0) / 60, "folds": folds,
           "hms_by_day": cv, "transfer_to_qiandao_train_val": transfer,
           "all_hms_model": {"best_epoch": out["best_epoch"], "early_stop_days": int(t.loc[stop_idx, "group"].nunique())},
           "compare_with": {"frozen_linear_by_day": "results/stage2_cv/hms__pann_frozen+demon+lofar.json",
                            "frozen_transfer": ["results/stage2_cv/transfer__hms_to_qiandao__pann_frozen.json",
                                                "results/stage2_cv/transfer__hms_to_qiandao__pann_frozen__sitenorm.json"]},
           "reproduce": ".venv/Scripts/python.exe stage2_finetune.py"}
    return runs.save_json(HERE / "results" / "stage2_cv" / "finetune_hms.json", res)


def train_predict_batch(net, w: np.ndarray, device: str) -> np.ndarray:
    import train
    loader = DataLoader(torch.utils.data.TensorDataset(torch.from_numpy(w), torch.zeros(len(w), 2)), batch_size=64)
    return train.predict(net, loader, device)[0]


if __name__ == "__main__":
    print(run())
