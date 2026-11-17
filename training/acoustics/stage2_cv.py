"""Stage 2 candidates compared by block-grouped cross-validation (decided 2026-11-17, see TRAINING.md).

  .venv/Scripts/python.exe stage2_cv.py run <features>     # e.g. pann_frozen, logmel_stats -> results/stage2_cv/

Why: run 2 looked fine on validation and was at chance on test, because
validation and training shared too few, too similar recording sessions. Here
every candidate is scored on whole 30-minute blocks (the split's `group`)
that its classifier never saw: QiandaoEar22 train + val clips (test stays
out), 5 folds stratified by the small-craft label, no block in two folds.

The target (decided 2026-11-17): balanced accuracy of the small-craft
(motorboat) answer per vessel pass, the pass's answer being its mean
probability >= 0.5. Large craft is reported as a secondary output.
Classifier: standardize, then logistic regression with balanced class weights.
Masked labels (-1) are left out.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "results" / "stage2_cv"
N_FOLDS = 5
SEED = 20261117
THRESHOLD = 0.5
C = 1.0


# --- folds and metrics ------------------------------------------------------------------------

def make_folds(t: pd.DataFrame, n_folds: int = N_FOLDS, seed: int = SEED, label: str = "small") -> list:
    """[(train_index, test_index)] of t's index; groups never split; stratified by label."""
    from sklearn.model_selection import StratifiedGroupKFold
    cv = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    idx = t.index.to_numpy()
    return [(idx[a], idx[b]) for a, b in cv.split(np.zeros(len(t)), t[label].to_numpy(), t["group"].to_numpy())]


def _ba(yes_c, yes_n, no_c, no_n):
    return (yes_c / yes_n + no_c / no_n) / 2 if yes_n and no_n else None


def pass_metrics(t: pd.DataFrame, p: np.ndarray, label: str, threshold: float = THRESHOLD) -> dict:
    """Per pass: mean probability >= threshold is the answer; right/wrong against the pass label."""
    d = t.assign(_p=p).groupby("pass_id").agg(y=(label, "first"), p=("_p", "mean"), single=("single", "first"))
    d["right"] = (d["p"] >= threshold).astype(int) == d["y"]
    out = {}
    for name, x in (("all", d), ("single_vessel", d[d["single"]]), ("multiple_vessels", d[~d["single"]])):
        yes, no = x[x["y"] == 1], x[x["y"] == 0]
        out[name] = {"yes": {"passes": int(len(yes)), "correct": int(yes["right"].sum())},
                     "no": {"passes": int(len(no)), "correct": int(no["right"].sum())},
                     "balanced_accuracy": _ba(yes["right"].sum(), len(yes), no["right"].sum(), len(no))}
    return out


def _window_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    from sklearn.metrics import roc_auc_score
    pred = p >= THRESHOLD
    yes, no = y == 1, y == 0
    return {"roc_auc": float(roc_auc_score(y, p)) if yes.any() and no.any() else None,
            "yes_recall": float(pred[yes].mean()) if yes.any() else None,
            "no_recall": float((~pred[no]).mean()) if no.any() else None,
            "balanced_accuracy": _ba(pred[yes].sum(), yes.sum(), (~pred[no]).sum(), no.sum())}


def classifier():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=5000))


def cross_validate(X: np.ndarray, t: pd.DataFrame, label: str, n_folds: int = N_FOLDS, seed: int = SEED,
                   make_model=classifier) -> dict:
    """Out-of-fold probabilities for one output, then per-window, per-pass and per-fold metrics."""
    keep = (t[label] >= 0).to_numpy()
    X, t = np.asarray(X)[keep], t[keep].reset_index(drop=True)
    p = np.full(len(t), np.nan)
    per_fold = []
    for k, (tr, te) in enumerate(make_folds(t, n_folds, seed, label)):
        m = make_model().fit(X[tr], t.loc[tr, label].to_numpy())
        p[te] = m.predict_proba(X[te])[:, 1]
        tt = t.loc[te]
        pm = pass_metrics(tt, p[te], label)
        per_fold.append({"fold": k, "test_groups": int(tt["group"].nunique()), "test_windows": int(len(te)),
                         "roc_auc": _window_metrics(tt[label].to_numpy(), p[te])["roc_auc"],
                         "balanced_accuracy_per_pass": pm["all"]["balanced_accuracy"],
                         "passes": pm["all"]["yes"]["passes"] + pm["all"]["no"]["passes"]})
    y = t[label].to_numpy()
    return {"label": label, "windows": int(len(t)), "groups": int(t["group"].nunique()),
            "passes": int(t["pass_id"].nunique()),
            "per_window": _window_metrics(y, p), "per_pass": pass_metrics(t, p, label),
            "per_fold": per_fold, "oof_probability": p}


# --- data and features ------------------------------------------------------------------------

def load_table(splits=("train", "val")) -> tuple[pd.DataFrame, list]:
    """One row per stage 2 (craft) clip of the given splits, and per split its view (cache) dict."""
    import dataset
    import qiandao
    import stage2
    man = {(r["clip_id"], r["offset_s"]): r for r in dataset.load_manifest()}
    rows, views = [], []
    for split in splits:
        v = stage2.view(split, "craft")
        views.append(v)
        labels = np.load(v["labels"])
        meta = json.loads(Path(v["meta"]).read_text(encoding="utf-8"))["rows"]
        for i, (r, y) in enumerate(zip(meta, labels)):
            m = man[(r["clip_id"], r["offset_s"])]
            s = qiandao.parse_ship_stem(Path(r["clip_id"]).stem)
            rows.append({"split": split, "view_row": i, "clip_id": r["clip_id"], "offset_s": r["offset_s"],
                         "group": m["group"], "recording": m["recording"], "sources": m["sources"],
                         "pass_id": f"{s['recording_ts']}|{m['sources']}|{s['n']}",
                         "single": stage2.vessel_count(m["sources"]) == 1,
                         "small": int(y[0]), "large": int(y[1])})
    return pd.DataFrame(rows), views


def iter_waves(t: pd.DataFrame, views: list, splits, batch: int = 64):
    """Waveform batches (float32, (b, 96000)) in table order."""
    by_split = {}
    for split, v in zip(splits, views):
        by_split[split] = (np.load(v["waves"], mmap_mode="r"), np.load(v["index"]))
    for start in range(0, len(t), batch):
        part = t.iloc[start:start + batch]
        yield np.stack([np.asarray(by_split[s][0][by_split[s][1][i]], np.float32)
                        for s, i in zip(part["split"], part["view_row"])])


def _front_end():
    import torch
    import model as model_mod
    net = model_mod.VesselDetector.from_pretrained(spec_augment=False).eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return net.to(device), device


def feat_pann_frozen(waves_iter) -> np.ndarray:
    """1024-d embedding of the AudioSet-pretrained PANN MobileNetV2 (not fine-tuned), input RMS-normalized."""
    import torch
    import model as model_mod
    net, device = _front_end()
    out = []
    with torch.no_grad():
        for w in waves_iter:
            x = model_mod.normalize_rms(torch.from_numpy(w).to(device))
            out.append(net.backbone.embed(x).float().cpu().numpy())
    return np.concatenate(out)


def feat_logmel_stats(waves_iter) -> np.ndarray:
    """Mean and standard deviation over time of each of the 64 log-mel bands (the model's front end)."""
    import torch
    import model as model_mod
    net, device = _front_end()
    out = []
    with torch.no_grad():
        for w in waves_iter:
            x = model_mod.normalize_rms(torch.from_numpy(w).to(device))
            s = net.backbone.logmel_extractor(net.backbone.spectrogram_extractor(x))[:, 0]  # (b, time, mel)
            out.append(torch.cat([s.mean(1), s.std(1)], 1).cpu().numpy())
    return np.concatenate(out)


FEATURES = {"pann_frozen": feat_pann_frozen, "logmel_stats": feat_logmel_stats}


def features(name: str, t: pd.DataFrame, views: list, splits) -> tuple[np.ndarray, str]:
    """Cached features for the table's clips; the key covers the clips and the extractor's source."""
    import dataset
    import inspect
    fn = FEATURES[name]
    key = hashlib.sha256(json.dumps({"clips": list(zip(t["clip_id"], t["offset_s"])),
                                     "views": [v["key"] for v in views],
                                     "code": inspect.getsource(fn)}).encode()).hexdigest()
    path = dataset.CACHE_DIR / f"stage2cv_{name}_{key[:12]}.npy"
    if not path.exists():
        np.save(path, fn(iter_waves(t, views, splits)).astype(np.float32))
    return np.load(path), key


def run(name: str, splits=("train", "val")) -> Path:
    import runs
    code_git = runs.envinfo.git_info(HERE)
    t, views = load_table(splits)
    X, key = features(name, t, views, splits)
    res = {o: cross_validate(X, t, o) for o in ("small", "large")}
    oof = {o: res[o].pop("oof_probability") for o in res}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    keep = {o: (t[o] >= 0).to_numpy() for o in oof}
    pd.DataFrame({"clip_id": t["clip_id"], "offset_s": t["offset_s"], "group": t["group"], "pass_id": t["pass_id"],
                  "small": t["small"], "large": t["large"],
                  **{f"oof_{o}": _scatter(oof[o], keep[o]) for o in oof}}
                 ).to_csv(OUT_DIR / f"{name}_oof.csv", index=False, lineterminator="\n")
    out = {"made_at": runs.now_iso(), "code_git": code_git, "features": name, "feature_dims": int(X.shape[1]),
           "feature_key": key, "splits": list(splits), "folds": N_FOLDS, "seed": SEED, "threshold": THRESHOLD,
           "classifier": f"StandardScaler + LogisticRegression(C={C}, class_weight=balanced)",
           "target": "small craft balanced accuracy per pass (mean probability >= 0.5)",
           "small_craft": res["small"], "large_craft": res["large"],
           "oof_scores": f"{name}_oof.csv",
           "reproduce": f".venv/Scripts/python.exe stage2_cv.py run {name}"}
    return runs.save_json(OUT_DIR / f"{name}.json", out)


def _scatter(values: np.ndarray, keep: np.ndarray) -> np.ndarray:
    out = np.full(len(keep), np.nan)
    out[keep] = values
    return out


def main() -> int:
    if len(sys.argv) == 3 and sys.argv[1] == "run":
        path = run(sys.argv[2])
        d = json.loads(path.read_text(encoding="utf-8"))
        s = d["small_craft"]
        print(f"{sys.argv[2]}: small craft per pass BA {s['per_pass']['all']['balanced_accuracy']:.3f} "
              f"(single-vessel {s['per_pass']['single_vessel']['balanced_accuracy']}), "
              f"per window AUC {s['per_window']['roc_auc']:.3f}; folds "
              f"{[None if f['balanced_accuracy_per_pass'] is None else round(f['balanced_accuracy_per_pass'], 3) for f in s['per_fold']]}")
        print(path)
        return 0
    raise SystemExit("usage: stage2_cv.py run <" + "|".join(FEATURES) + ">")


if __name__ == "__main__":
    raise SystemExit(main())
