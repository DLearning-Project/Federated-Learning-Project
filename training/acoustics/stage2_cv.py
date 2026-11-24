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


def classifier_hgb():
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(learning_rate=0.05, max_iter=200, max_leaf_nodes=15, min_samples_leaf=10,
                                          l2_regularization=1.0, class_weight="balanced", random_state=SEED)


MODELS = {"lr": classifier, "hgb": classifier_hgb}
MODEL_TEXT = {"lr": f"StandardScaler + LogisticRegression(C={C}, class_weight=balanced)",
              "hgb": "HistGradientBoostingClassifier(learning_rate=0.05, max_iter=200, max_leaf_nodes=15, "
                     "min_samples_leaf=10, l2_regularization=1.0, class_weight=balanced)"}


def pass_table(X: np.ndarray, t: pd.DataFrame, label: str) -> tuple[np.ndarray, pd.DataFrame]:
    """One row per pass: the mean of its windows' features, its label, group and single flag."""
    keep = (t[label] >= 0).to_numpy()
    t = t[keep].reset_index(drop=True)
    X = np.asarray(X)[keep]
    codes, uniq = pd.factorize(t["pass_id"], sort=True)
    sums = np.zeros((len(uniq), X.shape[1]))
    np.add.at(sums, codes, X)
    means = sums / np.bincount(codes)[:, None]
    first = t.groupby("pass_id", sort=True).first().loc[uniq]
    pt = pd.DataFrame({"pass_id": uniq, "group": first["group"].to_numpy(), label: first[label].to_numpy(),
                       "single": first["single"].to_numpy()})
    return means, pt


def cross_validate_passes(X: np.ndarray, t: pd.DataFrame, label: str, n_folds: int = N_FOLDS, seed: int = SEED,
                          make_model=classifier) -> dict:
    """Classify whole passes from their mean window features (the node: mean over the event's windows).
    Same block-grouped folds; per-pass metrics only (there are no per-window answers)."""
    Xp, pt = pass_table(X, t, label)
    p = np.full(len(pt), np.nan)
    per_fold = []
    for k, (tr, te) in enumerate(make_folds(pt, n_folds, seed, label)):
        m = make_model().fit(Xp[tr], pt.loc[tr, label].to_numpy())
        p[te] = m.predict_proba(Xp[te])[:, 1]
        pm = pass_metrics(pt.loc[te], p[te], label)
        per_fold.append({"fold": k, "test_groups": int(pt.loc[te, "group"].nunique()),
                         "balanced_accuracy_per_pass": pm["all"]["balanced_accuracy"], "passes": int(len(te))})
    return {"label": label, "unit": "pass (mean window features)", "groups": int(pt["group"].nunique()),
            "passes": int(len(pt)), "per_pass": pass_metrics(pt, p, label),
            "per_pass_roc_auc": _window_metrics(pt[label].to_numpy(), p)["roc_auc"], "per_fold": per_fold,
            "oof_probability": p, "pass_ids": pt["pass_id"].tolist()}


def site_normalise(X: np.ndarray) -> np.ndarray:
    """z-score each feature with this site's own mean and spread (no labels needed)."""
    X = np.asarray(X, np.float64)
    return (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-9)


def transfer(Xa: np.ndarray, a: pd.DataFrame, Xb: np.ndarray, b: pd.DataFrame, label: str,
             make_model=classifier, per_site_norm: bool = False) -> dict:
    """Train on every labelled window of dataset a, score dataset b: a new site, hydrophone and fleet.
    per_site_norm: z-score each dataset's features with its own statistics first (all its windows,
    unlabelled), as a node could from its own recordings."""
    if per_site_norm:
        Xa, Xb = site_normalise(Xa), site_normalise(Xb)
    ka, kb = (a[label] >= 0).to_numpy(), (b[label] >= 0).to_numpy()
    m = make_model().fit(np.asarray(Xa)[ka], a.loc[ka, label].to_numpy())
    bb = b[kb].reset_index(drop=True)
    p = m.predict_proba(np.asarray(Xb)[kb])[:, 1]
    return {"label": label, "train_windows": int(ka.sum()), "test_windows": int(kb.sum()),
            "test_passes": int(bb["pass_id"].nunique()), "per_window": _window_metrics(bb[label].to_numpy(), p),
            "per_pass": pass_metrics(bb, p, label)}


def run_transfer(name: str, train_data: str, test_data: str, model: str = "lr", per_site_norm: bool = False) -> Path:
    import runs
    code_git = runs.envinfo.git_info(HERE)
    (la, sa), (lb, sb) = DATASETS[train_data], DATASETS[test_data]
    a, va = la()
    b, vb = lb()
    Xa, ka = features(name, a, va, sa)
    Xb, kb = features(name, b, vb, sb)
    res = {o: transfer(Xa, a, Xb, b, o, make_model=MODELS[model], per_site_norm=per_site_norm)
           for o in ("small", "large")}
    tag = (f"transfer__{train_data}_to_{test_data}__{name}" + ("" if model == "lr" else f"__{model}")
           + ("__sitenorm" if per_site_norm else ""))
    out = {"made_at": runs.now_iso(), "code_git": code_git, "features": name, "train": train_data,
           "test": test_data, "feature_keys": [ka, kb], "classifier": MODEL_TEXT[model], "threshold": THRESHOLD,
           "per_site_norm": per_site_norm,
           "note": "trained on all labelled windows of the train dataset; per pass on the test dataset",
           "small_craft": res["small"], "large_craft": res["large"],
           "reproduce": f".venv/Scripts/python.exe stage2_cv.py transfer {name} {train_data} {test_data} "
                        f"--model {model}" + (" --per-site-norm" if per_site_norm else "")}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    return runs.save_json(OUT_DIR / f"{tag}.json", out)


def learning_curve(X: np.ndarray, t: pd.DataFrame, label: str, sizes=(10, 20, 40, 80, 160, None), repeats: int = 5,
                   n_folds: int = N_FOLDS, seed: int = SEED, extra=None, make_model=classifier) -> list[dict]:
    """Per-pass balanced accuracy on held-out groups when the classifier sees only n labelled passes from the
    other groups of the same site (balanced by class, drawn at random, `repeats` draws per fold).
    extra = (X_other, t_other): labelled windows from other sites, added to every training set."""
    keep = (t[label] >= 0).to_numpy()
    X, t = np.asarray(X)[keep], t[keep].reset_index(drop=True)
    if extra is not None:
        ke = (extra[1][label] >= 0).to_numpy()
        Xe, ye = np.asarray(extra[0])[ke], extra[1].loc[ke, label].to_numpy()
    rng = np.random.default_rng(seed)
    folds = make_folds(t, n_folds, seed, label)
    out = []
    for n in sizes:
        scores = []
        for tr, te in folds:
            passes = t.loc[tr].groupby("pass_id")[label].first()
            for _ in range(repeats if n is not None else 1):
                if n is None:
                    chosen = passes.index
                else:
                    per = {c: passes[passes == c].index.to_numpy() for c in (0, 1)}
                    k = {0: n // 2, 1: n - n // 2}
                    chosen = np.concatenate([rng.choice(per[c], min(k[c], len(per[c])), replace=False) for c in (0, 1)])
                rows = tr[t.loc[tr, "pass_id"].isin(chosen).to_numpy()]
                Xtr, ytr = X[rows], t.loc[rows, label].to_numpy()
                if extra is not None:
                    Xtr, ytr = np.vstack([Xtr, Xe]), np.concatenate([ytr, ye])
                m = make_model().fit(Xtr, ytr)
                scores.append(pass_metrics(t.loc[te], m.predict_proba(X[te])[:, 1], label)["all"]["balanced_accuracy"])
        scores = [x for x in scores if x is not None]
        out.append({"train_passes": "all" if n is None else n, "runs": len(scores),
                    "balanced_accuracy_mean": float(np.mean(scores)), "balanced_accuracy_min": float(np.min(scores)),
                    "balanced_accuracy_max": float(np.max(scores))})
    return out


def run_learning_curve(name: str, data: str = "hms", extra_data: str | None = None, per_site_norm: bool = True) -> Path:
    import runs
    code_git = runs.envinfo.git_info(HERE)
    loader, splits = DATASETS[data]
    t, views = loader()
    X, key = features(name, t, views, splits)
    extra = None
    if extra_data:
        le, se = DATASETS[extra_data]
        te_, ve = le()
        Xe, _ = features(name, te_, ve, se)
        extra = (site_normalise(Xe) if per_site_norm else Xe, te_)
    if per_site_norm:
        X = site_normalise(X)
    curve = learning_curve(X, t, "small", extra=extra)
    tag = f"curve__{data}__{name}" + (f"__plus_{extra_data}" if extra_data else "") + ("__sitenorm" if per_site_norm else "")
    out = {"made_at": runs.now_iso(), "code_git": code_git, "features": name, "data": data, "extra_training_data": extra_data,
           "per_site_norm": per_site_norm, "classifier": MODEL_TEXT["lr"], "folds": N_FOLDS, "repeats": 5,
           "target": "small craft balanced accuracy per pass on held-out groups, training on n passes (balanced)",
           "curve": curve,
           "reproduce": f".venv/Scripts/python.exe stage2_cv.py curve {name} --data {data}"
                        + (f" --extra {extra_data}" if extra_data else "")}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    return runs.save_json(OUT_DIR / f"{tag}.json", out)


def cross_validate_sites(sites: dict, label: str, per_site_norm: bool = False, n_folds: int = N_FOLDS,
                         seed: int = SEED, make_model=classifier) -> dict:
    """One classifier trained on several sites together; folds hold out whole groups of every site
    (QiandaoEar22 blocks, HearMyShip days); results per site and overall. sites: name -> (X, table)."""
    Xs, ts = [], []
    for name, (X, t) in sites.items():
        X = site_normalise(X) if per_site_norm else np.asarray(X, np.float64)
        keep = (t[label] >= 0).to_numpy()
        tt = t[keep].copy()
        tt["site"] = name
        tt["group"] = name + "|" + tt["group"].astype(str)
        tt["pass_id"] = name + "|" + tt["pass_id"].astype(str)
        Xs.append(X[keep])
        ts.append(tt)
    X, t = np.vstack(Xs), pd.concat(ts, ignore_index=True)
    p = np.full(len(t), np.nan)
    for tr, te in make_folds(t, n_folds, seed, label):
        p[te] = make_model().fit(X[tr], t.loc[tr, label].to_numpy()).predict_proba(X[te])[:, 1]
    per_site = {}
    for name in sites:
        k = (t["site"] == name).to_numpy()
        tk = t[k].reset_index(drop=True)
        per_site[name] = {"windows": int(k.sum()), "passes": int(tk["pass_id"].nunique()),
                          "per_window": _window_metrics(tk[label].to_numpy(), p[k]),
                          "per_pass": pass_metrics(tk, p[k], label)}
    return {"label": label, "windows": int(len(t)), "passes": int(t["pass_id"].nunique()),
            "groups": int(t["group"].nunique()), "per_site": per_site, "per_pass": pass_metrics(t, p, label)}


def run_combined(name: str, per_site_norm: bool = False, model: str = "lr") -> Path:
    import runs
    code_git = runs.envinfo.git_info(HERE)
    sites, keys = {}, {}
    for data in ("qiandao", "hms"):
        loader, splits = DATASETS[data]
        t, views = loader()
        X, keys[data] = features(name, t, views, splits)
        sites[data] = (X, t)
    res = {o: cross_validate_sites(sites, o, per_site_norm, make_model=MODELS[model]) for o in ("small", "large")}
    tag = f"both__{name}" + ("" if model == "lr" else f"__{model}") + ("__sitenorm" if per_site_norm else "")
    out = {"made_at": runs.now_iso(), "code_git": code_git, "features": name, "data": ["qiandao", "hms"],
           "feature_keys": keys, "per_site_norm": per_site_norm, "classifier": MODEL_TEXT[model], "folds": N_FOLDS,
           "seed": SEED, "threshold": THRESHOLD,
           "note": "one classifier trained on QiandaoEar22 (train+val) and HearMyShip together; folds hold out whole "
                   "QiandaoEar22 blocks and HearMyShip days; per-site results compare with the single-site CV",
           "small_craft": res["small"], "large_craft": res["large"],
           "reproduce": f".venv/Scripts/python.exe stage2_cv.py combined {name}"
                        + (" --per-site-norm" if per_site_norm else "")}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    return runs.save_json(OUT_DIR / f"{tag}.json", out)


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


def cross_validate_train_subsets(X: np.ndarray, t: pd.DataFrame, label: str, subsets: dict, n_folds: int = N_FOLDS,
                                 seed: int = SEED, make_model=classifier) -> dict:
    """Paired comparison of training sets: the same block-grouped folds and held-out windows for every
    subset; only the training rows differ. subsets: name -> boolean column of t (True = may train on).
    A fold whose training rows lack a class is skipped for that subset (recorded)."""
    keep = (t[label] >= 0).to_numpy()
    X, t = np.asarray(X)[keep], t[keep].reset_index(drop=True)
    folds = make_folds(t, n_folds, seed, label)
    out = {}
    for name, col in subsets.items():
        allowed = t[col].to_numpy()
        p = np.full(len(t), np.nan)
        per_fold = []
        for k, (tr, te) in enumerate(folds):
            rows = tr[allowed[tr]]
            y = t.loc[rows, label].to_numpy()
            info = {"fold": k, "train_windows": int(len(rows)), "train_passes": int(t.loc[rows, "pass_id"].nunique()),
                    "train_yes_passes": int(t.loc[rows][t.loc[rows, label] == 1]["pass_id"].nunique()),
                    "train_no_passes": int(t.loc[rows][t.loc[rows, label] == 0]["pass_id"].nunique())}
            if len(np.unique(y)) < 2:
                info["skipped"] = "training rows hold one class only"
            else:
                p[te] = make_model().fit(X[rows], y).predict_proba(X[te])[:, 1]
                info["balanced_accuracy_per_pass"] = pass_metrics(t.loc[te], p[te], label)["all"]["balanced_accuracy"]
            per_fold.append(info)
        scored = ~np.isnan(p)
        ts = t[scored]
        out[name] = {"scored_windows": int(scored.sum()),
                     "per_window": _window_metrics(ts[label].to_numpy(), p[scored]),
                     "per_window_single_vessel": _window_metrics(ts.loc[ts["single"], label].to_numpy(),
                                                                 p[scored][ts["single"].to_numpy()]),
                     "per_pass": pass_metrics(ts, p[scored], label), "per_fold": per_fold}
    return {"label": label, "windows": int(len(t)), "passes": int(t["pass_id"].nunique()),
            "single_vessel_passes": int(t.loc[t["single"], "pass_id"].nunique()), "train_sets": out}


def run_single(name: str, model: str = "lr") -> Path:
    """QiandaoEar22 train+val: train on all clips vs on single-vessel clips only, same held-out blocks."""
    import runs
    code_git = runs.envinfo.git_info(HERE)
    loader, splits = DATASETS["qiandao"]
    t, views = loader()
    X, key = features(name, t, views, splits)
    t = t.assign(all_clips=True)
    subsets = {"all_clips": "all_clips", "single_vessel_only": "single"}
    res = {o: cross_validate_train_subsets(X, t, o, subsets, make_model=MODELS[model]) for o in ("small", "large")}
    tag = f"single__{name}" + ("" if model == "lr" else f"__{model}")
    out = {"made_at": runs.now_iso(), "code_git": code_git, "features": name, "feature_key": key, "data": "qiandao",
           "splits": list(splits), "folds": N_FOLDS, "seed": SEED, "threshold": THRESHOLD,
           "classifier": MODEL_TEXT[model],
           "question": "does training only on single-vessel clips (one vessel per clip) beat training on all clips, "
                       "judged on held-out single-vessel passes? Same folds and held-out windows for both.",
           "small_craft": res["small"], "large_craft": res["large"],
           "reproduce": f".venv/Scripts/python.exe stage2_cv.py single {name} --model {model}"}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    return runs.save_json(OUT_DIR / f"{tag}.json", out)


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


def load_table_hms() -> tuple[pd.DataFrame, list]:
    """HearMyShip: one row per CPA window; group = recording day, pass = recording, all single-vessel."""
    import hearmyship
    c = hearmyship.build_cache(hearmyship.load_vessels())
    labels = np.load(c["labels"])
    meta = json.loads(Path(c["meta"]).read_text(encoding="utf-8"))["rows"]
    t = pd.DataFrame([{"split": "hms", "view_row": i, "clip_id": r["clip_id"], "offset_s": r["offset_s"],
                       "group": r["day"], "recording": r["clip_id"], "sources": r["category"],
                       "pass_id": r["pass_id"], "single": True, "small": int(y[0]), "large": int(y[1]),
                       "length": r["length"]} for i, (r, y) in enumerate(zip(meta, labels))])
    return t, [c]


DATASETS = {"qiandao": (lambda: load_table(("train", "val")), ("train", "val")),
            "hms": (load_table_hms, ("hms",))}


def iter_waves(t: pd.DataFrame, views: list, splits, batch: int = 64):
    """Waveform batches (float32, (b, 96000)) in table order."""
    by_split = {}
    for split, v in zip(splits, views):
        waves = np.load(v["waves"], mmap_mode="r")
        by_split[split] = (waves, np.load(v["index"]) if v.get("index") else np.arange(len(waves)))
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


from craft_features import (RATE, DEMON_BANDS, DEMON_ENV_RATE, DEMON_EDGES, LOFAR_EDGES,  # noqa: E402,F401
                             LOFAR_TONAL_BANDS, demon_spectrum, demon_features, lofar_features, _rms_normalize)


def feat_demon(waves_iter) -> np.ndarray:
    return np.concatenate([demon_features(w) for w in waves_iter])


def feat_lofar(waves_iter) -> np.ndarray:
    return np.concatenate([lofar_features(w) for w in waves_iter])


FEATURES = {"pann_frozen": feat_pann_frozen, "logmel_stats": feat_logmel_stats, "demon": feat_demon,
            "lofar": feat_lofar}


def features(name: str, t: pd.DataFrame, views: list, splits) -> tuple[np.ndarray, str]:
    """Cached features for the table's clips; the key covers the clips and the extractor's source."""
    import dataset
    import inspect
    if "+" in name:  # e.g. pann_frozen+demon: the parts side by side
        parts = [features(p, t, views, splits) for p in name.split("+")]
        return np.hstack([x for x, _ in parts]), hashlib.sha256("".join(k for _, k in parts).encode()).hexdigest()
    fn = FEATURES[name]
    key = hashlib.sha256(json.dumps({"clips": list(zip(t["clip_id"], t["offset_s"])),
                                     "views": [v["key"] for v in views],
                                     "code": inspect.getsource(fn)}).encode()).hexdigest()
    path = dataset.CACHE_DIR / f"stage2cv_{name}_{key[:12]}.npy"
    if not path.exists():
        np.save(path, fn(iter_waves(t, views, splits)).astype(np.float32))
    return np.load(path), key


def run(name: str, model: str = "lr", unit: str = "window", data: str = "qiandao") -> Path:
    """unit "window": classify windows, a pass's answer is its mean probability; unit "pass": classify
    each pass from its mean window features."""
    import runs
    code_git = runs.envinfo.git_info(HERE)
    loader, splits = DATASETS[data]
    t, views = loader()
    X, key = features(name, t, views, splits)
    make = MODELS[model]
    tag = (("" if data == "qiandao" else f"{data}__") + name + ("" if model == "lr" else f"__{model}")
           + ("" if unit == "window" else "__pass"))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if unit == "pass":
        res = {o: cross_validate_passes(X, t, o, make_model=make) for o in ("small", "large")}
        for o in res:
            pd.DataFrame({"pass_id": res[o].pop("pass_ids"), f"oof_{o}": res[o].pop("oof_probability")}
                         ).to_csv(OUT_DIR / f"{tag}_{o}_oof.csv", index=False, lineterminator="\n")
        oof_files = [f"{tag}_small_oof.csv", f"{tag}_large_oof.csv"]
    else:
        res = {o: cross_validate(X, t, o, make_model=make) for o in ("small", "large")}
        oof = {o: res[o].pop("oof_probability") for o in res}
        keep = {o: (t[o] >= 0).to_numpy() for o in oof}
        pd.DataFrame({"clip_id": t["clip_id"], "offset_s": t["offset_s"], "group": t["group"],
                      "pass_id": t["pass_id"], "small": t["small"], "large": t["large"],
                      **{f"oof_{o}": _scatter(oof[o], keep[o]) for o in oof}}
                     ).to_csv(OUT_DIR / f"{tag}_oof.csv", index=False, lineterminator="\n")
        oof_files = [f"{tag}_oof.csv"]
    out = {"made_at": runs.now_iso(), "code_git": code_git, "features": name, "feature_dims": int(X.shape[1]),
           "feature_key": key, "data": data, "splits": list(splits), "folds": N_FOLDS, "seed": SEED, "threshold": THRESHOLD,
           "classifier": MODEL_TEXT[model], "unit": unit,
           "target": "small craft balanced accuracy per pass",
           "small_craft": res["small"], "large_craft": res["large"], "oof_scores": oof_files,
           "reproduce": f".venv/Scripts/python.exe stage2_cv.py run {name} --model {model} --unit {unit} --data {data}"}
    return runs.save_json(OUT_DIR / f"{tag}.json", out)


def _scatter(values: np.ndarray, keep: np.ndarray) -> np.ndarray:
    out = np.full(len(keep), np.nan)
    out[keep] = values
    return out


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("features", help="|".join(FEATURES) + ", or several joined with +")
    r.add_argument("--model", default="lr", choices=sorted(MODELS))
    r.add_argument("--unit", default="window", choices=["window", "pass"])
    r.add_argument("--data", default="qiandao", choices=sorted(DATASETS),
                   help="qiandao: QiandaoEar22 train+val, 30-min blocks; hms: HearMyShip, recording days")
    tr = sub.add_parser("transfer", help="train on one dataset, test on another (per pass)")
    tr.add_argument("features")
    tr.add_argument("train_data", choices=sorted(DATASETS))
    tr.add_argument("test_data", choices=sorted(DATASETS))
    tr.add_argument("--model", default="lr", choices=sorted(MODELS))
    tr.add_argument("--per-site-norm", action="store_true", help="z-score each dataset's features by itself")
    cu = sub.add_parser("curve", help="accuracy vs number of labelled passes from the same site")
    cu.add_argument("features")
    cu.add_argument("--data", default="hms", choices=sorted(DATASETS))
    cu.add_argument("--extra", default=None, choices=sorted(DATASETS), help="add this dataset to every training set")
    co = sub.add_parser("combined", help="one classifier on QiandaoEar22 + HearMyShip, results per site")
    co.add_argument("features")
    co.add_argument("--per-site-norm", action="store_true")
    si = sub.add_parser("single", help="QiandaoEar22: train on all clips vs single-vessel clips only")
    si.add_argument("features")
    si.add_argument("--model", default="lr", choices=sorted(MODELS))
    args = ap.parse_args()
    if args.cmd == "single":
        path = run_single(args.features, args.model)
        d = json.loads(path.read_text(encoding="utf-8"))
        for o in ("small_craft", "large_craft"):
            for name, r in d[o]["train_sets"].items():
                pp = r["per_pass"]
                fmt = lambda v: "n/a" if v is None else f"{v:.3f}"
                sv = pp["single_vessel"]
                print(f"{o:12s} {name:19s} pass BA all {fmt(pp['all']['balanced_accuracy'])}  "
                      f"single {fmt(sv['balanced_accuracy'])} (yes {sv['yes']['correct']}/{sv['yes']['passes']}, "
                      f"no {sv['no']['correct']}/{sv['no']['passes']})  multiple "
                      f"{fmt(pp['multiple_vessels']['balanced_accuracy'])}  "
                      f"window AUC single {fmt(r['per_window_single_vessel']['roc_auc'])}")
        print(path)
        return 0
    if args.cmd == "combined":
        path = run_combined(args.features, args.per_site_norm)
        d = json.loads(path.read_text(encoding="utf-8"))
        for o in ("small_craft", "large_craft"):
            ps = d[o]["per_site"]
            print(f"{path.stem} {o}: " + ", ".join(
                f"{k} {v['per_pass']['all']['balanced_accuracy']:.3f}" for k, v in ps.items()))
        print(path)
        return 0
    if args.cmd == "curve":
        path = run_learning_curve(args.features, args.data, args.extra)
        for r in json.loads(path.read_text(encoding="utf-8"))["curve"]:
            print(f"  {r['train_passes']!s:>4} passes: BA {r['balanced_accuracy_mean']:.3f} "
                  f"({r['balanced_accuracy_min']:.3f} to {r['balanced_accuracy_max']:.3f}, {r['runs']} runs)")
        print(path)
        return 0
    if args.cmd == "transfer":
        path = run_transfer(args.features, args.train_data, args.test_data, args.model, args.per_site_norm)
        d = json.loads(path.read_text(encoding="utf-8"))
        for o in ("small_craft",):
            pp = d[o]["per_pass"]
            print(f"{path.stem}: {o} per pass BA {pp['all']['balanced_accuracy']:.3f} "
                  f"(single-vessel {pp['single_vessel']['balanced_accuracy']}), "
                  f"yes {pp['all']['yes']}, no {pp['all']['no']}, window AUC {d[o]['per_window']['roc_auc']:.3f}")
        print(path)
        return 0
    path = run(args.features, args.model, args.unit, args.data)
    s = json.loads(path.read_text(encoding="utf-8"))["small_craft"]
    folds = [None if f["balanced_accuracy_per_pass"] is None else round(f["balanced_accuracy_per_pass"], 3)
             for f in s["per_fold"]]
    single = s["per_pass"]["single_vessel"]["balanced_accuracy"]
    print(f"{path.stem}: small craft per pass BA {s['per_pass']['all']['balanced_accuracy']:.3f} "
          f"(single-vessel {single if single is None else round(single, 3)}); folds {folds}")
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
