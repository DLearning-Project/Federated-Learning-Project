"""Stage 1 at the lake: 20 Hz high-pass, fine-tuning on lake windows, and level over background.

All on the 2026-11-22 lake run (joined_48k.flac, AS-1) with the reviewed labels in
results/field/lake11-22/windows.csv (vessel / no_vessel windows only). Every method gets the 20 Hz
high-pass (stage1_hpf_check.py) in front. The run is split at the handling break into two parts; each
method is fitted on one part and scored on the other, both ways round (the parts are different water
conditions and boats, ~20 and ~44 minutes):

  packaged    stage1-v1.1.0 unchanged.
  level       loudness over background, which the network cannot see (it scales every window to
              -25 dBFS): per window, band level 50 Hz-14 kHz and 1-8 kHz in dB minus the 10th
              percentile of the same band over the previous 100 windows (5 min, causal, every window
              counted as a node would), plus the packaged logit; logistic regression.
  finetune    the packaged network fine-tuned on the fitting part's lake windows, mixed with
              QiandaoEar22 training clips (high-passed too) so it does not forget them. Fixed recipe,
              not tuned on the scored part: all layers, AdamW lr 3e-5 cosine, weight decay 0.01, 300
              steps of 16, draws balanced over {lake, QiandaoEar22} x {vessel, no vessel}, label
              smoothing 0.1, circular shift, SpecAugment.
  finetune+level   the fine-tuned logit plus the two level features; logistic regression.

Threshold: the score that catches 70% of vessel windows (the SRD 4.1.2 target), picked on the fitting
part. Where the fitting part also trains the method (finetune, finetune+level), the fitting part is
split into interleaved 30 s blocks: 3 of every 4 blocks train, the 4th picks the threshold (and fits
the logistic regression of finetune+level), because a network scores its own training windows too well.
Results on the scored part: ROC-AUC, recall and false alarm rate at that threshold, and, with the
packaged event rule (4 of 5 open, 4 below close) at that threshold, reviewed vessel stretches touched
by an event and events opened on a no_vessel window.

One recording: a method that wins here still needs a second lake session to show it carries over.
Level labels are partly circular (the windows were labelled from spectrograms, where loud = visible).

  .venv/Scripts/python.exe stage1_lake_adapt.py            # -> results/stage1_lake_adapt.json
  .venv/Scripts/python.exe stage1_lake_adapt.py --final    # also train on all lake windows -> checkpoints/
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import field_labels as fl
import stage1_hpf_check as hpf
from model import VesselDetector

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "stage1_lake_adapt.json"
SCORES_OUT = HERE / "data" / "field" / "lake11-22" / "stage1_lake_adapt_scores.csv"
FINAL_OUT = HERE / "checkpoints" / "stage1_lake_v1.2_candidate.pt"
CACHE = HERE / "data" / "cache"
SEED = 20261124
RECALL_TARGET = 0.70
HISTORY = 100      # windows of background history (5 min)
BLOCK = 10         # windows per interleaved block (30 s)
RECIPE = {"steps": 300, "batch": 16, "lr": 3e-5, "weight_decay": 0.01, "smoothing": 0.1,
          "qiandao_clips": 1500, "trainable": "all", "augment": "circular shift + SpecAugment"}
INFER, CONTRACT, RATE, HOP = hpf.INFER, hpf.CONTRACT, hpf.RATE, hpf.HOP
EV, RULE = CONTRACT["event"], CONTRACT["alert_rule"]


# --- data -------------------------------------------------------------------------------------------

def lake_windows() -> np.ndarray:
    x, sr = INFER.read_channel(hpf.LAKE / "joined_48k.flac", 0)
    y = INFER.to_model_rate(hpf.highpass(x, sr), sr, RATE)
    return np.ascontiguousarray(INFER.windows(y, hpf.SIZE, HOP), np.float32)


def qiandao_subset(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    w = np.load(CACHE / "train_d41dcaa7e218_waves.npy", mmap_mode="r")
    y = np.load(CACHE / "train_d41dcaa7e218_labels.npy").astype(int)
    half = RECIPE["qiandao_clips"] // 2
    idx = np.sort(np.concatenate([rng.choice(np.flatnonzero(y == c), half, replace=False) for c in (0, 1)]))
    x = np.stack([hpf.highpass(np.asarray(w[i], np.float32), RATE, steady_start=True) for i in idx])
    return x.astype(np.float32), y[idx]


def labels():
    rows = list(csv.DictReader(open(hpf.LABELS_CSV, encoding="utf-8")))
    lab = np.array([r["label"] for r in rows])
    t = [datetime.fromisoformat(r["start_utc"].replace("Z", "+00:00")) for r in rows]
    stretches = []
    for s in fl.load_segments(fl.LAKE / "segments.csv"):
        if s["label"] == "vessel":
            idx = [i for i, ti in enumerate(t) if s["start"] <= ti and ti + timedelta(seconds=3) <= s["end"]]
            if idx:
                stretches.append({"start_local": s["start"].strftime("%H:%M:%S"), "idx": idx})
    return lab, stretches


# --- level over background -------------------------------------------------------------------------

def band_levels(wins: np.ndarray) -> np.ndarray:
    f = np.fft.rfftfreq(wins.shape[1], 1 / RATE)
    bands = [(f >= 50) & (f <= 14000), (f >= 1000) & (f <= 8000)]
    out = np.empty((len(wins), 2))
    for i in range(0, len(wins), 64):
        p = np.abs(np.fft.rfft(wins[i:i + 64].astype(np.float64), axis=1)) ** 2
        out[i:i + 64] = np.stack([10 * np.log10(p[:, b].sum(1) + 1e-20) for b in bands], 1)
    return out


def over_background(levels: np.ndarray) -> np.ndarray:
    """dB above the 10th percentile of the previous HISTORY windows (causal); 0 with no history."""
    out = np.zeros_like(levels)
    for i in range(1, len(levels)):
        out[i] = levels[i] - np.percentile(levels[max(0, i - HISTORY):i], 10, axis=0)
    return out


# --- network --------------------------------------------------------------------------------------

def packaged_net(device: str) -> VesselDetector:
    net = VesselDetector(spec_augment=True, dropout=0.5)
    net.load_state_dict(torch.load(hpf.STAGE1 / "detector_state_dict.pt", map_location="cpu", weights_only=True))
    net.set_trainable("all")
    return net.to(device)


@torch.no_grad()
def logits_of(net: VesselDetector, x: np.ndarray, device: str) -> np.ndarray:
    net.eval()
    out = [net(torch.from_numpy(x[i:i + 64]).to(device).float()).float().cpu().numpy() for i in range(0, len(x), 64)]
    return np.concatenate(out)


def finetune(lake_x, lake_y, qd_x, qd_y, device: str, seed: int) -> VesselDetector:
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    net = packaged_net(device)
    groups = [(lake_x, lake_y, c) for c in (0, 1)] + [(qd_x, qd_y, c) for c in (0, 1)]
    pools = [(x, np.flatnonzero(y == c), c) for x, y, c in groups]
    opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=RECIPE["lr"],
                            weight_decay=RECIPE["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=RECIPE["steps"])
    s = RECIPE["smoothing"]
    for _ in range(RECIPE["steps"]):
        net.train()
        xb, yb = [], []
        for g in rng.integers(0, 4, RECIPE["batch"]):
            x, idx, c = pools[g]
            w = x[rng.choice(idx)]
            xb.append(np.roll(w, int(rng.integers(0, len(w)))))
            yb.append(c)
        xb = torch.from_numpy(np.stack(xb)).to(device)
        yb = torch.tensor(yb, dtype=torch.float32, device=device) * (1 - s) + s / 2
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            logit = net(xb)
        loss = F.binary_cross_entropy_with_logits(logit.float(), yb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    return net


# --- scoring --------------------------------------------------------------------------------------

def lr_fit(feats: np.ndarray, y: np.ndarray):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced")).fit(feats, y)


def recall_threshold(scores: np.ndarray, y: np.ndarray) -> float:
    return float(np.quantile(scores[y == 1], 1 - RECALL_TARGET))


def evaluate(scores, thr, lab, test_mask, stretches) -> dict:
    from sklearn.metrics import roc_auc_score
    v, q = (lab == "vessel") & test_mask, (lab == "no_vessel") & test_mask
    ev = INFER.track_events(scores, thr, RULE["k"], RULE["n"], thr, EV["m"], EV["max_windows"])
    st = [s for s in stretches if test_mask[s["idx"]].all()]
    opened = [int(np.flatnonzero(ev == e)[0]) for e in np.unique(ev[ev > 0])]
    return {"roc_auc": round(float(roc_auc_score(np.r_[np.ones(v.sum()), np.zeros(q.sum())],
                                                 np.r_[scores[v], scores[q]])), 4),
            "threshold": round(thr, 4),
            "recall": round(float((scores[v] >= thr).mean()), 4),
            "false_alarm_rate": round(float((scores[q] >= thr).mean()), 4),
            "stretches_detected": f"{sum(bool((ev[s['idx']] > 0).any()) for s in st)}/{len(st)}",
            "events_opened_on_no_vessel": sum(1 for i in opened if test_mask[i] and lab[i] == "no_vessel"),
            "events_in_part": sum(1 for i in opened if test_mask[i])}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", action="store_true", help="also fine-tune on all labelled lake windows")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    lab, stretches = labels()
    x = lake_windows()
    if len(x) != len(lab):
        raise ValueError(f"{len(x)} windows, {len(lab)} labels")
    start_s = np.arange(len(x)) * HOP / RATE
    part = np.where(start_s < hpf.BREAK_S, "before", "after")
    y = (lab == "vessel").astype(int)
    known = np.isin(lab, ["vessel", "no_vessel"])
    block_out = (np.arange(len(x)) // BLOCK) % 4 == 3
    lvl = over_background(band_levels(x))
    pk_logit = logits_of(packaged_net(device), x, device)
    qd_x, qd_y = qiandao_subset(np.random.default_rng(SEED))
    print(f"data ready in {time.time() - t0:.0f} s on {device}", flush=True)

    result = {"purpose": __doc__.splitlines()[0], "package": "stage1-v1.1.0", "filter": "20 Hz high-pass on every method",
              "recipe": RECIPE, "seed": SEED, "recall_target": RECALL_TARGET, "history_windows": HISTORY,
              "block_windows": BLOCK, "labels": str(hpf.LABELS_CSV.relative_to(HERE)),
              "parts": {p: {"vessel": int(((part == p) & (lab == "vessel")).sum()),
                            "no_vessel": int(((part == p) & (lab == "no_vessel")).sum()),
                            "stretches": sum(1 for s in stretches if (part[s["idx"]] == p).all())}
                        for p in ("before", "after")},
              "folds": {}}
    score_cols = {"packaged": 1 / (1 + np.exp(-pk_logit))}
    for fit_p, test_p in (("before", "after"), ("after", "before")):
        fit = known & (part == fit_p)
        test = part == test_p
        fold = {}
        # packaged
        s = score_cols["packaged"]
        fold["packaged"] = evaluate(s, recall_threshold(s[fit], y[fit]), lab, test, stretches)
        # level + packaged logit
        feats = np.column_stack([pk_logit, lvl])
        m = lr_fit(feats[fit], y[fit])
        s = m.predict_proba(feats)[:, 1]
        fold["level"] = evaluate(s, recall_threshold(s[fit], y[fit]), lab, test, stretches)
        fold["level"]["coefficients_std"] = dict(zip(["packaged_logit", "broad_db", "hi_db"],
                                                     np.round(m[-1].coef_[0], 3).tolist()))
        score_cols[f"level_fit_{fit_p}"] = s
        # level alone (diagnostic)
        m0 = lr_fit(lvl[fit], y[fit])
        s = m0.predict_proba(lvl)[:, 1]
        fold["level_only"] = evaluate(s, recall_threshold(s[fit], y[fit]), lab, test, stretches)
        # fine-tune
        tr, pick = fit & ~block_out, fit & block_out
        t1 = time.time()
        net = finetune(x[tr], y[tr], qd_x, qd_y, device, SEED)
        ft_logit = logits_of(net, x, device)
        qd_auc = None
        from sklearn.metrics import roc_auc_score
        val = np.load(CACHE / "val_825fc972b6ec_waves.npy", mmap_mode="r")
        val_y = np.load(CACHE / "val_825fc972b6ec_labels.npy").astype(int)
        val_x = np.stack([hpf.highpass(np.asarray(w, np.float32), RATE, steady_start=True) for w in val])
        qd_auc = round(float(roc_auc_score(val_y, logits_of(net, val_x, device))), 4)
        del net
        torch.cuda.empty_cache()
        s = 1 / (1 + np.exp(-ft_logit))
        fold["finetune"] = evaluate(s, recall_threshold(s[pick], y[pick]), lab, test, stretches)
        fold["finetune"]["qiandaoear22_val_roc_auc"] = qd_auc
        fold["finetune"]["windows"] = {"train": int(tr.sum()), "threshold_pick": int(pick.sum()),
                                       "threshold_pick_no_vessel": int((pick & (y == 0)).sum())}
        fold["finetune"]["seconds"] = round(time.time() - t1)
        score_cols[f"finetune_fit_{fit_p}"] = s
        # fine-tune + level (regression fitted on the held-out blocks)
        feats = np.column_stack([ft_logit, lvl])
        m = lr_fit(feats[pick], y[pick])
        s = m.predict_proba(feats)[:, 1]
        fold["finetune+level"] = evaluate(s, recall_threshold(s[pick], y[pick]), lab, test, stretches)
        score_cols[f"finetune_level_fit_{fit_p}"] = s
        key = f"fit_{fit_p}_score_{test_p}"
        result["folds"][key] = fold
        for k, r in fold.items():
            print(f"{key:24s} {k:15s} AUC {r['roc_auc']:.3f}  thr {r['threshold']:.3f}  recall {r['recall']:.3f}  "
                  f"FA {r['false_alarm_rate']:.3f}  stretches {r['stretches_detected']}  "
                  f"false events {r['events_opened_on_no_vessel']}", flush=True)

    if args.final:
        tr, pick = known & ~block_out, known & block_out
        net = finetune(x[tr], y[tr], qd_x, qd_y, device, SEED)
        s = 1 / (1 + np.exp(-logits_of(net, x, device)))
        thr = recall_threshold(s[pick], y[pick])
        FINAL_OUT.parent.mkdir(exist_ok=True)
        torch.save(net.state_dict(), FINAL_OUT)
        result["final"] = {"checkpoint": str(FINAL_OUT.relative_to(HERE)), "threshold": thr,
                           "trained_windows": int(tr.sum()), "threshold_pick_windows": int(pick.sum()),
                           "note": "trained on both parts: no lake windows are left to test it on"}
        print(f"final -> {FINAL_OUT}  threshold {thr:.4f}")

    with open(SCORES_OUT, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["start_s", "label", "part", *score_cols])
        for i in range(len(x)):
            w.writerow([f"{start_s[i]:.0f}", lab[i], part[i], *(f"{c[i]:.6f}" for c in score_cols.values())])
    result["reproduce"] = ".venv/Scripts/python.exe stage1_lake_adapt.py"
    OUT.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"-> {OUT}  ({time.time() - t0:.0f} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
