"""Stage 2 v1.1: final classifiers on frozen PANN + DEMON + LOFAR features (decided 2026-11-17).

  .venv/Scripts/python.exe stage2_v11.py train                       # -> results/runs/<id>_stage2_v11/
  .venv/Scripts/python.exe stage2_v11.py test <stage1_run> <run_dir>  # the one disclosed test look

Two weight sets, same features (`pann_frozen+demon+lofar`, stage2_cv.py): "main" trained on all of
HearMyShip (sailboats left out), "comparison" on HearMyShip + QiandaoEar22 train/val. Each: per output
(small craft, large craft) a StandardScaler + LogisticRegression(C=1, class_weight=balanced) on every
labelled window; masked labels left out. Exported as plain numbers (classifier.json) so the package
needs no scikit-learn. Threshold 0.5; an event's answer is the mean probability over its windows.

The test look (QiandaoEar22 test, its second use, disclosed) scores both weight sets; "main" was
chosen before looking. It is guarded to run once per run folder.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import stage2_cv

HERE = Path(__file__).resolve().parent
FEATURES = "pann_frozen+demon+lofar"
FEATURE_PARTS = [("pann_frozen", 1024), ("demon", 99), ("lofar", 27)]
WEIGHT_SETS = {"main": ["hms"], "comparison": ["qiandao", "hms"]}
OUTPUTS = {"small_craft": "small", "large_craft": "large"}
TEST_FILES = ("test_scores.csv", "test_scores_comparison.csv", "test_v11_evaluation.json")


def fit(X: np.ndarray, y: np.ndarray):
    return stage2_cv.classifier().fit(X, y)


def export_params(model) -> dict:
    scaler, lr = model[0], model[-1]
    return {"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(), "coef": lr.coef_[0].tolist(),
            "intercept": float(lr.intercept_[0])}


def predict(params: dict, X: np.ndarray) -> np.ndarray:
    z = (np.asarray(X, np.float64) - np.asarray(params["mean"])) / np.asarray(params["scale"])
    return 1.0 / (1.0 + np.exp(-(z @ np.asarray(params["coef"]) + params["intercept"])))


def _dataset(name: str):
    loader, splits = stage2_cv.DATASETS[name]
    t, views = loader()
    X, key = stage2_cv.features(FEATURES, t, views, splits)
    return X, t, key


def train() -> Path:
    import runs
    rec = runs.start_record("stage2_v11", goal="KRAKEN stage 2 v1.1: linear classifiers on frozen PANN + DEMON + "
                                                "LOFAR features; main = HearMyShip, comparison = HearMyShip + "
                                                "QiandaoEar22")
    out_dir = runs.run_dir(rec, HERE / "results" / "runs")
    data = {name: _dataset(name) for name in ("hms", "qiandao")}
    weights, counts = {}, {}
    for set_name, names in WEIGHT_SETS.items():
        X = np.vstack([data[n][0] for n in names])
        t = pd.concat([data[n][1] for n in names], ignore_index=True)
        weights[set_name], counts[set_name] = {}, {}
        for out, col in OUTPUTS.items():
            keep = (t[col] >= 0).to_numpy()
            y = t.loc[keep, col].to_numpy()
            weights[set_name][out] = export_params(fit(X[keep], y))
            counts[set_name][out] = {"windows_yes": int((y == 1).sum()), "windows_no": int((y == 0).sum()),
                                     "passes": int(t.loc[keep, "pass_id"].nunique())}
    clf = {"features": FEATURES, "feature_parts": FEATURE_PARTS, "outputs": list(OUTPUTS), "threshold": 0.5,
           "weight_sets": weights, "main": "main"}
    (out_dir / "classifier.json").write_text(json.dumps(clf), encoding="utf-8")
    rec.update({
        "data": {"weight_sets": WEIGHT_SETS, "outputs": list(OUTPUTS), "feature_keys": {n: d[2] for n, d in data.items()},
                 "hms_rule": __import__("hearmyship").RULE, "qiandao_rule": __import__("stage2").CRAFT_MAPPING["rule"],
                 "counts": counts, "test_split": "not read"},
        "model": {"features": FEATURES, "feature_parts": FEATURE_PARTS,
                  "embedding": "PANN MobileNetV2 (AudioSet pretrained, not fine-tuned), fc1 output, input RMS-normalized",
                  "classifier": stage2_cv.MODEL_TEXT["lr"], "threshold": 0.5,
                  "event_answer": "mean probability over the event's windows >= 0.5"},
        "selection": {"threshold": {o: 0.5 for o in OUTPUTS}, "chosen": "main (HearMyShip only), chosen before any "
                      "test look", "evidence": ["results/stage2_cv/hms__pann_frozen+demon+lofar.json",
                                                "results/stage2_cv/both__pann_frozen+demon+lofar.json",
                                                "results/stage2_cv/transfer__hms_to_qiandao__pann_frozen+demon+lofar.json"]},
        "classifier_file": "classifier.json",
        "reproduce": ".venv/Scripts/python.exe stage2_v11.py train",
        "finished_at": runs.now_iso(),
    })
    return runs.save_json(out_dir / "record.json", rec)


def test_look(stage1_run: Path, run_dir: Path) -> Path:
    """QiandaoEar22 test (second use, disclosed): per window and per pass (stage 1 events, mean over the
    event's windows), both weight sets. Writes the scores first, so a second run is refused."""
    import evaluate
    import runs
    import stage2
    stage1_run, run_dir = Path(stage1_run), Path(run_dir)
    done = [f for f in TEST_FILES if (run_dir / f).exists()]
    if done:
        raise RuntimeError(f"{run_dir.name} was already test-evaluated ({', '.join(done)})")
    clf = json.loads((run_dir / "classifier.json").read_text(encoding="utf-8"))
    t, views = stage2_cv.load_table(("test",))
    X, key = stage2_cv.features(FEATURES, t, views, ("test",))
    for set_name, fname in (("main", "test_scores.csv"), ("comparison", "test_scores_comparison.csv")):
        w = clf["weight_sets"][set_name]
        pd.DataFrame({"clip_id": t["clip_id"], "offset_s": t["offset_s"],
                      **{f"label_{o}": t[c] for o, c in OUTPUTS.items()},
                      **{f"score_{o}": predict(w[o], X) for o in OUTPUTS}}
                     ).to_csv(run_dir / fname, index=False, lineterminator="\n")
    results = {}
    for set_name, fname in (("main", "test_scores.csv"), ("comparison", "test_scores_comparison.csv")):
        s = pd.read_csv(run_dir / fname, dtype={"offset_s": str})
        per_window = {o: stage2_cv._window_metrics(s.loc[s[f"label_{o}"] >= 0, f"label_{o}"].to_numpy(),
                                                   s.loc[s[f"label_{o}"] >= 0, f"score_{o}"].to_numpy())
                      for o in OUTPUTS}
        all_passes = {o: stage2_cv.pass_metrics(t[t[c] >= 0].reset_index(drop=True),
                                                s.loc[s[f"label_{o}"] >= 0, f"score_{o}"].to_numpy(), c)
                      for o, c in OUTPUTS.items()}
        results[set_name] = {"scores": fname, "per_window": per_window, "per_pass_all_windows": all_passes}
    stage2.craft_breakdown(run_dir, "test", scores_name="test_scores.csv")
    evaluate._event_classification_record(stage1_run, run_dir, "test", "test_scores.csv", "test_scores.csv")
    out = {"run_id": json.loads((run_dir / "record.json").read_text(encoding="utf-8"))["run_id"], "split": "test",
           "use_of_test_split": "second (first: stage 2 run 2, 2026-11-17); disclosed and agreed in advance",
           "evaluated_at": runs.now_iso(), "env": runs.envinfo.collect_env(), "feature_key": key,
           "chosen_before_looking": "main", "results": results,
           "per_pass_with_stage1_events": "test_event_classification.json (main)",
           "breakdown": "test_craft_breakdown.json (main)",
           "reproduce": f".venv/Scripts/python.exe stage2_v11.py test {stage1_run.relative_to(HERE).as_posix()} "
                        f"{run_dir.relative_to(HERE).as_posix()}"}
    return runs.save_json(run_dir / "test_v11_evaluation.json", out)


def main() -> int:
    if sys.argv[1:2] == ["train"]:
        print(train())
        return 0
    if sys.argv[1:2] == ["test"] and len(sys.argv) == 4:
        print(test_look(Path(sys.argv[2]).resolve(), Path(sys.argv[3]).resolve()))
        return 0
    raise SystemExit("usage: stage2_v11.py train | test <stage1_run> <run_dir>")


if __name__ == "__main__":
    raise SystemExit(main())
