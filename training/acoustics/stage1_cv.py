"""Cross-site check for stage 1 (2026-11-18): do DEMON / LOFAR help vessel detection at a new site?

  .venv/Scripts/python.exe stage1_cv.py   # -> results/stage1_cross_site.json

Detectors trained on QiandaoEar22 (stage 1 labels: vessel clip vs background windows), scored per window
on PORTIA (Port of Valencia; results/portia_detection_selection.csv: 800 background windows with no AIS
vessel nearby, 800 with a vessel within 1 km; channel 0). Candidates:
  cnn       the stage 1 network as deployed (run 20261113-005739, float32), threshold 0.9387
  pann      frozen PANN embedding + linear;  physics  DEMON + LOFAR + linear;  pann+physics
  hybrid    stage 1 network logit + DEMON + LOFAR + linear, trained on QiandaoEar22 val only (the network
            has seen the train split, so its scores there are overconfident)
Linear = StandardScaler + LogisticRegression(class_weight=balanced), threshold 0.5. PORTIA background can
contain craft without AIS, so its "background" labels are noisy.
"""
from __future__ import annotations

import hashlib
import inspect
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STAGE1_RUN = HERE / "results" / "runs" / "20261113-005739_lr3e-5_ls0.1"


def portia_windows(selection: pd.DataFrame, wav_dir: Path):
    """Channel-0 waveforms of the selected windows that are exactly 3 s at 32 kHz; labels; kept ids."""
    import soundfile as sf
    waves, labels, kept = [], [], []
    for w, y in zip(selection["window_id"], selection["label_vessel"]):
        x, sr = sf.read(str(Path(wav_dir) / w), dtype="float32", always_2d=True)
        if sr == 32000 and len(x) == 96000:
            waves.append(x[:, 0])
            labels.append(int(y))
            kept.append(w)
    return np.stack(waves), np.array(labels), kept


def scores(y: np.ndarray, p: np.ndarray, threshold: float) -> dict:
    from sklearn.metrics import roc_auc_score
    pred = p >= threshold
    vr, br = float(pred[y == 1].mean()), float((~pred[y == 0]).mean())
    return {"windows": int(len(y)), "threshold": float(threshold), "roc_auc": float(roc_auc_score(y, p)),
            "vessel_recall": vr, "background_recall": br, "balanced_accuracy": (vr + br) / 2}


def _cached(name: str, ids: list, fn, waves_fn):
    import dataset
    key = hashlib.sha256(json.dumps({"ids": ids, "code": inspect.getsource(fn)}).encode()).hexdigest()[:12]
    path = dataset.CACHE_DIR / f"stage1cv_{name}_{key}.npy"
    if not path.exists():
        np.save(path, fn(waves_fn()).astype(np.float32))  # one call: the extractor loads its model once
    return np.load(path)


def _batches(waves: np.ndarray, size: int = 64):
    for i in range(0, len(waves), size):
        yield np.ascontiguousarray(waves[i:i + size])


def _cnn_scores(waves_batches) -> np.ndarray:
    import torch
    import evaluate
    import train
    from torch.utils.data import DataLoader, TensorDataset
    _, net, device, _ = evaluate._load_selected(STAGE1_RUN)
    out = []
    for w in waves_batches:
        loader = DataLoader(TensorDataset(torch.from_numpy(w), torch.zeros(len(w))), batch_size=64)
        out.append(train.predict(net, loader, device)[0])
    return np.concatenate(out)


def run() -> Path:
    import dataset
    import portia
    import runs
    import stage2_cv
    code_git = runs.envinfo.git_info(HERE)
    sel = pd.read_csv(portia.DETECTION_CSV)
    pw, py, kept = portia_windows(sel, portia.DATA / "detection_wavs")
    q = {}
    for split in ("train", "val"):
        c = dataset.build_cache(dataset.MANIFEST, dataset.DATA_ROOT, dataset.CACHE_DIR, split)
        rows = json.loads(Path(c["meta"]).read_text(encoding="utf-8"))["rows"]
        q[split] = (np.load(c["waves"], mmap_mode="r"), np.load(c["labels"]).astype(int),
                    [f"{r['clip_id']}@{r['offset_s']}" for r in rows])

    def feats(name, waves, ids):
        fn = {"pann": stage2_cv.feat_pann_frozen, "demon": stage2_cv.feat_demon, "lofar": stage2_cv.feat_lofar}[name]
        return _cached(name, ids, fn, lambda: _batches(waves))

    F = {}
    for name in ("pann", "demon", "lofar"):
        F[name] = {"portia": feats(name, pw, kept), "train": feats(name, q["train"][0], q["train"][2]),
                   "val": feats(name, q["val"][0], q["val"][2])}
    cnn = {"portia": _cnn_scores(_batches(pw)), "val": _cnn_scores(_batches(q["val"][0]))}
    t_on = json.loads((STAGE1_RUN / "selection_fp32.json").read_text(encoding="utf-8"))["threshold"]

    def stack(names, part):
        return np.hstack([F[n][part] for n in names])

    def fit_score(Xtr, ytr, Xte):
        return stage2_cv.classifier().fit(Xtr, ytr).predict_proba(Xte)[:, 1]

    ytrv = np.concatenate([q["train"][1], q["val"][1]])
    res = {"cnn": scores(py, cnn["portia"], t_on)}
    for label, names in (("pann", ["pann"]), ("physics", ["demon", "lofar"]), ("pann+physics", ["pann", "demon", "lofar"])):
        Xtr = np.vstack([stack(names, "train"), stack(names, "val")])
        res[label] = scores(py, fit_score(Xtr, ytrv, stack(names, "portia")), 0.5)
    logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    Xh_val = np.hstack([logit(cnn["val"])[:, None], stack(["demon", "lofar"], "val")])
    Xh_por = np.hstack([logit(cnn["portia"])[:, None], stack(["demon", "lofar"], "portia")])
    res["hybrid"] = scores(py, fit_score(Xh_val, q["val"][1], Xh_por), 0.5)
    res["cnn_on_val_check"] = scores(q["val"][1], cnn["val"], t_on)
    out = {"made_at": runs.now_iso(), "code_git": code_git, "purpose": __doc__.splitlines()[0],
           "portia_windows": len(kept), "portia_per_class": {int(k): int(v) for k, v in pd.Series(py).value_counts().items()},
           "qiandao_windows": {s: int(len(q[s][1])) for s in q}, "stage1_threshold": t_on, "results": res,
           "notes": ["cnn_on_val_check: the network on QiandaoEar22 val, to compare with its recorded validation",
                     "PORTIA background = no AIS vessel nearby; craft without AIS may be heard"],
           "reproduce": ".venv/Scripts/python.exe stage1_cv.py"}
    return runs.save_json(HERE / "results" / "stage1_cross_site.json", out)


if __name__ == "__main__":
    print(run())
