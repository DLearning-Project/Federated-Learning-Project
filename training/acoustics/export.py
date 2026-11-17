"""Phase 6: export a selected run as a versioned KRAKEN model package (stage 1 or stage 2).

  .venv/Scripts/python.exe export.py results/runs/<run_id> --version 1.0.0 [--k 4 --n 5]
  .venv/Scripts/python.exe export.py results/runs/<run_id> --version 1.1.0 --t-off 0.9387... --m 4  # + close rule
  .venv/Scripts/python.exe export.py results/runs/<stage 2 run_id> --version 1.0.0     # a --task craft run

A stage 2 package (kraken_package/stage2-v<version>/) holds classifier.onnx
(waveform -> two probabilities, small craft and large craft present), its
state_dict, contract.json (a threshold per output, the event classification
rule), golden input/output, infer.py and SHA256SUMS. Otherwise as below.

Writes kraken_package/stage1-v<version>/ (ignored by Git; ship it as a release):

  detector.onnx            waveform (batch, 96000) at 32 kHz -> probability a vessel is present (batch,)
  detector_state_dict.pt   the same weights for PyTorch (model.VesselDetector)
  contract.json            input format, resampler, windows, threshold, alert rule, source run, hashes
  golden_input.npy         synthetic test windows (no dataset audio)
  golden_output.npy        PyTorch probabilities for them; ONNX Runtime must match within the tolerance
  infer.py                 standalone offline scorer (numpy, soundfile, soxr, onnxruntime)
  SHA256SUMS               SHA-256 of every file above

and an export record (contract, parity, laptop CPU timing) into the run folder.
A package version is never overwritten: a new export needs a new version.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
PACKAGE_ROOT = HERE / "kraken_package"
MODEL_RATE = 32000
RECORDING_RATE = 48000
OPSET = 18
TOLERANCE = 1e-4


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class Probability(torch.nn.Module):
    """Wraps a logit model so the exported graph outputs probabilities."""

    def __init__(self, net: torch.nn.Module):
        super().__init__()
        self.net = net

    def forward(self, x):
        return torch.sigmoid(self.net(x))


def golden_input(window_samples: int = 96000, seed: int = 20261116) -> np.ndarray:
    """Deterministic synthetic windows: quiet noise, loud noise, tones in noise, a chirp, silence."""
    rng = np.random.default_rng(seed)
    t = np.arange(window_samples) / MODEL_RATE
    tones = sum(np.sin(2 * np.pi * f * t) for f in (120, 240, 360, 1500)) / 4
    chirp = np.sin(2 * np.pi * (50 * t + 2000 * t ** 2))
    rows = [0.001 * rng.standard_normal(window_samples), 0.3 * rng.standard_normal(window_samples),
            0.2 * tones + 0.02 * rng.standard_normal(window_samples), 0.5 * chirp, np.zeros(window_samples)]
    return np.stack(rows).astype(np.float32)


def export_onnx(net: torch.nn.Module, path: Path, window_samples: int, output_name: str = "probability") -> None:
    wrapped = Probability(net).eval()
    example = torch.zeros(2, window_samples)
    torch.onnx.export(wrapped, (example,), str(path), input_names=["waveform"], output_names=[output_name],
                      dynamic_axes={"waveform": {0: "batch"}, output_name: {0: "batch"}},
                      opset_version=OPSET, dynamo=False)


def _set_metadata(path: Path, meta: dict) -> None:
    import onnx
    m = onnx.load(str(path))
    del m.metadata_props[:]
    for k, v in meta.items():
        p = m.metadata_props.add()
        p.key, p.value = k, str(v)
    onnx.save(m, str(path))


def onnx_probabilities(path: Path, x: np.ndarray) -> np.ndarray:
    import onnxruntime as ort
    s = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return s.run(None, {"waveform": x})[0]


def cpu_timing(path: Path, window_samples: int, repeats: int = 20) -> dict:
    """Seconds per single window on this machine's CPU, 1 thread and default threads (not a Pi)."""
    import onnxruntime as ort
    x = golden_input(window_samples)[:1]
    out = {}
    for label, threads in (("1_thread", 1), ("default_threads", 0)):
        o = ort.SessionOptions()
        o.intra_op_num_threads = threads
        s = ort.InferenceSession(str(path), o, providers=["CPUExecutionProvider"])
        s.run(None, {"waveform": x})  # warm-up
        times = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            s.run(None, {"waveform": x})
            times.append(time.perf_counter() - t0)
        out[label] = {"median_s": float(np.median(times)), "max_s": float(np.max(times)), "repeats": repeats}
    return out


def _input_spec(window_samples: int) -> dict:
    return {
        "recording_sample_rate": RECORDING_RATE,
        "channel": 0,
        "model_sample_rate": MODEL_RATE,
        "resampler": "soxr, quality HQ (python-soxr 1.1.0), as in training; the node may stream with "
                     "soxr.ResampleStream",
        "window_samples": window_samples, "window_s": window_samples / MODEL_RATE,
        "hop_samples": window_samples, "hop_s": window_samples / MODEL_RATE,
        "dtype": "float32, full scale +-1.0",
        "loudness": "normalized inside the model (RMS to -25 dBFS per window); do not normalize before",
    }


LIMITATIONS = [
    "Trained on QiandaoEar22 (DigitalHyd SR-1 hydrophone, Qiandao Lake). KRAKEN uses an Aquarian AS-1; "
    "no performance on AS-1 audio is claimed until the lake recordings are evaluated.",
    "A tail shorter than one window at the end of a recording is not scored.",
]


def _start(out: Path, net: torch.nn.Module, model_file: str, output_name: str, window_samples: int,
           meta: dict) -> tuple[Path, torch.nn.Module, float]:
    """New package folder with the ONNX model (metadata set), its state_dict, golden input/output
    (ONNX checked against PyTorch) and infer.py. Returns (onnx path, net, max abs difference)."""
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} already exists; packages are never overwritten, use a new version")
    out.mkdir(parents=True, exist_ok=True)
    net = net.eval().cpu()
    onnx_path = out / model_file
    export_onnx(net, onnx_path, window_samples, output_name)
    _set_metadata(onnx_path, {**meta, "input_sample_rate": MODEL_RATE, "window_samples": window_samples,
                              "output": output_name})
    torch.save(net.state_dict(), out / model_file.replace(".onnx", "_state_dict.pt"))
    x = golden_input(window_samples)
    with torch.no_grad():
        expected = Probability(net)(torch.from_numpy(x)).numpy().astype(np.float32)
    got = onnx_probabilities(onnx_path, x)
    max_diff = float(np.max(np.abs(got - expected)))
    if max_diff > TOLERANCE:
        raise AssertionError(f"ONNX and PyTorch differ by {max_diff} > {TOLERANCE} on the golden input")
    np.save(out / "golden_input.npy", x)
    np.save(out / "golden_output.npy", expected)
    shutil.copy2(HERE / "infer.py", out / "infer.py")
    return onnx_path, net, max_diff


def _finish(out: Path, contract: dict) -> dict:
    out = Path(out)
    (out / "contract.json").write_text(json.dumps(contract, indent=2) + "\n", encoding="utf-8")
    files = sorted(p.name for p in out.iterdir() if p.name != "SHA256SUMS")
    (out / "SHA256SUMS").write_text("".join(f"{sha256_file(out / f)}  {f}\n" for f in files), encoding="utf-8")
    return contract


def _golden_and_parity(max_diff: float) -> dict:
    return {"golden": {"input": "golden_input.npy", "output": "golden_output.npy", "tolerance": TOLERANCE,
                       "note": "synthetic signals; ONNX Runtime output must match golden_output within tolerance"},
            "parity": {"max_abs_diff": max_diff, "checked_with": "onnxruntime CPUExecutionProvider"},
            "runtime": {"engine": "onnxruntime", "threads": 0}}


def write_package(net: torch.nn.Module, out: Path, run_id: str, checkpoint_sha256: str, threshold: float,
                  k: int, n: int, version: str, window_samples: int = 96000, extra: dict | None = None,
                  event_close: dict | None = None) -> dict:
    """Stage 1 package. event_close = {"t_off", "m", "max_event_s"} adds the SDD Table 2.5 close rule;
    without it, an event is a run of alerting windows (package 1.0.0)."""
    onnx_path, net, max_diff = _start(out, net, "detector.onnx", "probability", window_samples,
                                      {"version": version, "stage": 1, "task": "vessel present", "source_run": run_id})
    logit = float(np.log(threshold / (1 - threshold)))
    if event_close:
        window_s = window_samples / MODEL_RATE
        event = {"opens": "at the window where at least k of the last n windows, counted since the last close, "
                          "score >= t_on",
                 "t_on": threshold, "t_off": event_close["t_off"], "m": event_close["m"],
                 "max_event_s": event_close["max_event_s"],
                 "max_windows": int(event_close["max_event_s"] // window_s),
                 "closes": "at the window that makes m windows in a row score < t_off, or at the event's "
                           "max_windows-th window; the closing window is part of the event",
                 "implementation": "infer.track_events (SDD Table 2.5)"}
    else:
        event = {"opens": "first alerting window", "closes": "first window that no longer alerts",
                 "note": "a close rule with hysteresis (SDD Table 2.5: t_off for m windows) is not set yet"}
    contract = {
        "package": "kraken-stage1",
        "version": version,
        "stage": 1,
        "task": "vessel present in a 3 s window (stage 1 of 2; stage 2 classifies small or large craft)",
        "source_run": run_id,
        "checkpoint_sha256": checkpoint_sha256,
        "input": _input_spec(window_samples),
        "model": {"file": "detector.onnx", "sha256": sha256_file(onnx_path), "opset": OPSET,
                  "input_name": "waveform", "input_shape": ["batch", window_samples],
                  "output_name": "probability", "output_shape": ["batch"],
                  "pytorch_weights": "detector_state_dict.pt (model.VesselDetector)"},
        "decision": {"threshold": threshold, "threshold_logit": logit, "rule": "above = probability >= threshold",
                     "threshold_from": "maximum balanced accuracy on the validation split (float32 scoring)"},
        "alert_rule": {"k": k, "n": n,
                       "rule": "alert when at least k of the last n windows score at or above the threshold"},
        "event": event,
        **_golden_and_parity(max_diff),
        "limitations": list(LIMITATIONS),
        **(extra or {}),
    }
    return _finish(out, contract)


def write_stage2_package(net: torch.nn.Module, out: Path, run_id: str, checkpoint_sha256: str,
                         thresholds: dict, version: str, window_samples: int = 96000,
                         extra: dict | None = None) -> dict:
    """Stage 2 package: two independent outputs (small craft, large craft present), one threshold each."""
    names = list(thresholds)
    onnx_path, net, max_diff = _start(out, net, "classifier.onnx", "probabilities", window_samples,
                                      {"version": version, "stage": 2, "task": "small craft present, large craft "
                                       "present", "outputs": ",".join(names), "source_run": run_id})
    meaning = {"small_craft": "small craft present: powered watercraft roughly under 12 m (speedboats, fishing "
                              "boats, small patrol boats, ...)",
               "large_craft": "large craft present: ferries, tour and passenger boats, work boats, cargo ships"}
    contract = {
        "package": "kraken-stage2",
        "version": version,
        "stage": 2,
        "task": "two independent yes/no outputs per 3 s window, small craft present? and large craft present?; "
                "run only on windows inside an open stage 1 event; both can be yes",
        "source_run": run_id,
        "checkpoint_sha256": checkpoint_sha256,
        "input": _input_spec(window_samples),
        "model": {"file": "classifier.onnx", "sha256": sha256_file(onnx_path), "opset": OPSET,
                  "input_name": "waveform", "input_shape": ["batch", window_samples],
                  "output_name": "probabilities", "output_shape": ["batch", len(names)], "outputs": names,
                  "pytorch_weights": f"classifier_state_dict.pt (model.VesselDetector(outputs={len(names)}))"},
        "outputs": [{"name": nm, "index": i, "meaning": meaning.get(nm, nm), "threshold": float(t),
                     "threshold_logit": float(np.log(t / (1 - t))),
                     "threshold_from": "maximum balanced accuracy on the validation split, unmasked clips "
                                       "(float32 scoring)"} for i, (nm, t) in enumerate(thresholds.items())],
        "event_classification": {
            "rule": "for each output, the mean of its probabilities over the event's windows so far; yes when "
                    "that mean >= the output's threshold",
            "updates": "every window while the event is open; the last update is the event's classification",
            "requires": "a stage 1 package with the same input (rate, window, hop)"},
        **_golden_and_parity(max_diff),
        "limitations": list(LIMITATIONS) + [
            "Labels come from QiandaoEar22 vessel names, not measured lengths; named ships are taken as large "
            "craft. Counting vessels is out of scope (one hydrophone)."],
        **(extra or {}),
    }
    return _finish(out, contract)


class Embedding(torch.nn.Module):
    """The frozen PANN embedding the v1.1 classifiers were trained on: RMS-normalize, then backbone.embed
    (fc1 output, 1024 values). Same as stage2_cv.feat_pann_frozen."""

    def __init__(self, net: torch.nn.Module):
        super().__init__()
        self.net = net

    def forward(self, x):
        import model as model_mod
        return self.net.backbone.embed(model_mod.normalize_rms(x))


def write_stage2_linear_package(embedder: torch.nn.Module, out: Path, run_id: str, classifier: dict, version: str,
                                window_samples: int = 96000, extra: dict | None = None) -> dict:
    """Stage 2 v1.1 kind: embedding.onnx (waveform -> embedding) + craft_features.py (DEMON, LOFAR) +
    classifier.json (linear weight sets; "main" answers, the others are logged for comparison)."""
    import infer
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} already exists; packages are never overwritten, use a new version")
    out.mkdir(parents=True, exist_ok=True)
    embedder = embedder.eval().cpu()
    onnx_path = out / "embedding.onnx"
    torch.onnx.export(embedder, (torch.zeros(2, window_samples),), str(onnx_path), input_names=["waveform"],
                      output_names=["embedding"], dynamic_axes={"waveform": {0: "batch"}, "embedding": {0: "batch"}},
                      opset_version=OPSET, dynamo=False)
    _set_metadata(onnx_path, {"version": version, "stage": 2, "task": "embedding for small / large craft",
                              "input_sample_rate": MODEL_RATE, "window_samples": window_samples,
                              "output": "embedding", "source_run": run_id})
    x = golden_input(window_samples)
    with torch.no_grad():
        emb_torch = embedder(torch.from_numpy(x)).numpy()
    import onnxruntime as ort
    emb_onnx = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"]).run(None, {"waveform": x})[0]
    emb_diff = float(np.max(np.abs(emb_onnx - emb_torch)))
    shutil.copy2(HERE / "craft_features.py", out / "craft_features.py")
    shutil.copy2(HERE / "infer.py", out / "infer.py")
    (out / "classifier.json").write_text(json.dumps(classifier), encoding="utf-8")
    import craft_features
    X = np.concatenate([emb_torch, craft_features.physics_features(x)], axis=1)
    names = classifier["outputs"]
    main = classifier["weight_sets"][classifier["main"]]
    golden = np.stack([infer.linear_probability(main[n], X) for n in names], axis=1).astype(np.float32)
    np.save(out / "golden_input.npy", x)
    np.save(out / "golden_output.npy", golden)
    meaning = {"small_craft": "small craft present: powered craft under 12 m (motorboats)",
               "large_craft": "large craft present: any vessel 12 m or longer"}
    contract = {
        "package": "kraken-stage2", "version": version, "stage": 2, "kind": infer.LINEAR_KIND,
        "task": "two yes/no outputs per 3 s window, small craft present? and large craft present?; run only on "
                "windows inside an open stage 1 event",
        "source_run": run_id,
        "input": _input_spec(window_samples),
        "model": {"file": "embedding.onnx", "sha256": sha256_file(onnx_path), "opset": OPSET,
                  "input_name": "waveform", "input_shape": ["batch", window_samples],
                  "output_name": "embedding", "output_shape": ["batch", int(emb_torch.shape[1])],
                  "what": "PANN MobileNetV2, AudioSet-pretrained and not fine-tuned; fc1 output; RMS-normalized "
                          "inside, so do not normalize before"},
        "features": {"file": "craft_features.py", "sha256": sha256_file(out / "craft_features.py"),
                     "function": "physics_features (DEMON 99 values, then LOFAR 27)",
                     "order": "embedding, then physics_features", "requires": ["numpy", "scipy"]},
        "classifier": {"file": "classifier.json", "sha256": sha256_file(out / "classifier.json"),
                       "kind": "per output: standardize (mean, scale) then logistic regression (coef, intercept)",
                       "main": classifier["main"], "weight_sets": [classifier["main"]] +
                       [k for k in classifier["weight_sets"] if k != classifier["main"]]},
        "outputs": [{"name": n, "index": i, "meaning": meaning.get(n, n), "threshold": float(classifier["threshold"])}
                    for i, n in enumerate(names)],
        "event_classification": {
            "rule": "for each output, the mean of its probabilities over the event's windows so far; yes when that "
                    "mean >= the threshold",
            "updates": "every window while the event is open; the last update is the event's classification",
            "comparison": "weight sets other than main are scored the same way and logged with a suffix "
                          "(e.g. small_craft_comparison); only main is the answer",
            "requires": "a stage 1 package with the same input (rate, window, hop)"},
        "golden": {"input": "golden_input.npy", "output": "golden_output.npy (main weight set)", "tolerance": TOLERANCE,
                   "note": "synthetic signals; the packaged pipeline must reproduce golden_output within tolerance"},
        "parity": {"embedding_max_abs_diff": emb_diff, "checked_with": "onnxruntime CPUExecutionProvider"},
        "runtime": {"engine": "onnxruntime + numpy/scipy", "threads": 0},
        "limitations": list(LIMITATIONS),
        **(extra or {}),
    }
    _finish(out, contract)
    got = infer.stage2_probabilities(contract, infer.load(out)[1], out, x)["main"]
    if float(np.max(np.abs(got - golden))) > TOLERANCE:
        raise AssertionError("the packaged pipeline does not reproduce the golden output")
    return contract


def experimental_status(run_dir: Path) -> dict:
    """Contract fields for a stage 2 package that failed its test: the test result, copied from the
    run's test records (per window and per pass), and a warning."""
    run_dir = Path(run_dir)
    t = json.loads((run_dir / "test_craft_evaluation.json").read_text(encoding="utf-8"))
    e = json.loads((run_dir / "test_event_classification.json").read_text(encoding="utf-8"))
    w = t["window_metrics_at_thresholds"]
    names = [n for n in ("small_craft", "large_craft") if n in w]
    return {
        "status": "experimental",
        "warning": "Failed its one-time test evaluation on QiandaoEar22 test (both outputs at chance per window, "
                   "ROC-AUC about 0.5; SRD 4.1.3 not met). For data collection and pipeline testing only: do not "
                   "use for operator decisions.",
        "test_result": {
            "per_window": {n: {"roc_auc": w[n]["roc_auc"], "balanced_accuracy": w[n]["balanced_accuracy"]}
                           for n in names},
            "per_pass": {n: {k: {"correct": c["correct"], "passes": c["passes"]} for k, c in e[n]["all"].items()}
                         for n in names},
            "records": ["test_craft_evaluation.json", "test_event_classification.json"]},
    }


def _is_stage2(rec: dict) -> bool:
    return rec.get("data", {}).get("task") == "craft"


def linear_parity(run_dir: Path, version: str, per_dataset: int = 300, seed: int = 20261117) -> Path:
    """The packaged v1.1 pipeline (ONNX embedding, packaged features, classifier.json) against the
    training-time features and classifier, on real windows: random HearMyShip and QiandaoEar22 val windows."""
    import infer
    import runs
    import stage2_cv
    import stage2_v11
    run_dir = Path(run_dir)
    pkg = PACKAGE_ROOT / f"stage2-v{version}"
    contract, session = infer.load(pkg)
    clf = json.loads((run_dir / "classifier.json").read_text(encoding="utf-8"))
    rng = np.random.default_rng(seed)
    out = {"made_at": runs.now_iso(), "package": f"kraken_package/stage2-v{version}",
           "compared_with": "stage2_cv cached features (GPU PyTorch embedding) + stage2_v11.predict", "datasets": {}}
    for name, loader in (("hms", stage2_cv.load_table_hms), ("qiandao_val", lambda: stage2_cv.load_table(("val",)))):
        t, views = loader()
        splits = tuple(t["split"].unique())
        X, _ = stage2_cv.features(stage2_v11.FEATURES, t, views, splits)
        rows = np.sort(rng.choice(len(t), min(per_dataset, len(t)), replace=False))
        waves = np.concatenate(list(stage2_cv.iter_waves(t.iloc[rows], views, splits)))
        got = infer.stage2_probabilities(contract, session, pkg, waves)
        res = {}
        for set_name, probs in got.items():
            ref = np.stack([stage2_v11.predict(clf["weight_sets"][set_name][o], X[rows]) for o in clf["outputs"]], 1)
            res[set_name] = {"max_abs_diff": float(np.max(np.abs(probs - ref))),
                             "mean_abs_diff": float(np.mean(np.abs(probs - ref))),
                             "decisions_changed_at_0.5": int(np.sum((probs >= 0.5) != (ref >= 0.5))),
                             "windows": int(len(rows)) * len(clf["outputs"])}
        out["datasets"][name] = res
    out["reproduce"] = (f".venv/Scripts/python.exe export.py {run_dir.relative_to(HERE).as_posix()} "
                        f"--version {version} --check-val")
    return runs.save_json(run_dir / f"export_stage2_v{version}_parity.json", out)


def validation_parity(run_dir: Path, version: str) -> Path:
    """Score the cached validation windows with the package's ONNX model and compare with the run's
    float32 PyTorch validation scores (stage 1: val_scores_fp32.csv; stage 2: val_scores.csv).
    Validation only; test is not touched."""
    import pandas as pd
    import dataset
    import infer
    import runs
    run_dir = Path(run_dir)
    rec = json.loads((run_dir / "record.json").read_text(encoding="utf-8"))
    stage = 2 if _is_stage2(rec) else 1
    pkg = PACKAGE_ROOT / f"stage{stage}-v{version}"
    contract, session = infer.load(pkg)
    if stage == 2:
        import stage2
        cache = stage2.view("val", "craft")
        index = np.load(cache["index"])
    else:
        cache = dataset.build_cache(dataset.MANIFEST, dataset.DATA_ROOT, dataset.CACHE_DIR, "val")
        index = None
    waves = np.load(cache["waves"], mmap_mode="r")
    rows = np.arange(len(waves)) if index is None else index
    onnx_scores = np.concatenate([infer.score(session, contract, np.ascontiguousarray(waves[rows[i:i + 64]]))
                                  for i in range(0, len(rows), 64)])
    table = pd.read_csv(run_dir / ("val_scores.csv" if stage == 2 else "val_scores_fp32.csv"))
    if stage == 2:
        names = contract["model"]["outputs"]
        ref = table[[f"score_{n}" for n in names]].to_numpy(np.float32)
        labels = table[[f"label_{n}" for n in names]].to_numpy()
        thr = np.array([o["threshold"] for o in contract["outputs"]], np.float32)
        graded = labels >= 0
        flips = {n: int(np.sum(((onnx_scores[:, j] >= thr[j]) != (ref[:, j] >= thr[j])) & graded[:, j]))
                 for j, n in enumerate(names)}
    else:
        ref = table["score"].to_numpy(np.float32)
        thr = contract["decision"]["threshold"]
        flips = int(np.sum((onnx_scores >= thr) != (ref >= thr)))
    diff = np.abs(onnx_scores - ref)
    out = {"made_at": runs.now_iso(), "package": f"kraken_package/stage{stage}-v{version}",
           "model_sha256": contract["model"]["sha256"], "windows": int(len(ref)),
           "max_abs_diff": float(diff.max()), "mean_abs_diff": float(diff.mean()),
           "decisions_changed_at_threshold": flips,
           "compared_with": ("val_scores.csv" if stage == 2 else "val_scores_fp32.csv") + " (PyTorch, float32, GPU)",
           "reproduce": f".venv/Scripts/python.exe export.py {run_dir.relative_to(HERE).as_posix()} "
                        f"--version {version} --check-val"}
    return runs.save_json(run_dir / f"export_stage{stage}_v{version}_val_parity.json", out)


def main() -> int:
    import dataset
    import model as model_mod
    import runs
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--version", required=True)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--t-off", type=float, default=None, help="stage 1: event close threshold (SDD Table 2.5)")
    ap.add_argument("--m", type=int, default=None, help="stage 1: windows in a row below t_off that close an event")
    ap.add_argument("--max-event-s", type=float, default=600.0, help="stage 1: longest event before it closes")
    ap.add_argument("--check-val", action="store_true", help="compare the existing package with validation scores")
    ap.add_argument("--experimental", action="store_true",
                    help="stage 2: mark the package experimental and copy its (failed) test result into the contract")
    args = ap.parse_args()
    run_dir = Path(args.run_dir).resolve()
    if args.check_val:
        path = (linear_parity if (run_dir / "classifier.json").exists() else validation_parity)(run_dir, args.version)
        print(path.read_text(encoding="utf-8"))
        return 0
    rec = json.loads((run_dir / "record.json").read_text(encoding="utf-8"))
    rid = rec["run_id"]
    linear = (run_dir / "classifier.json").exists()  # stage 2 v1.1 kind: pretrained embedding, no fine-tuned checkpoint
    if not linear:
        ckpt = HERE / rec["selection"]["checkpoint"]
        sha = model_mod.sha256_file(ckpt)
        if sha != rec["selection"]["checkpoint_sha256"]:
            raise ValueError(f"{ckpt}: SHA-256 {sha} does not match the run record")
    if linear:
        import stage2_v11
        clf = json.loads((run_dir / "classifier.json").read_text(encoding="utf-8"))
        net = model_mod.VesselDetector.from_pretrained(spec_augment=False)
        out = PACKAGE_ROOT / f"stage2-v{args.version}"
        t = json.loads((run_dir / "test_v11_evaluation.json").read_text(encoding="utf-8"))
        extra = {
            "status": "experimental",
            "warning": "Does not reach 70% at a site it was not trained on (QiandaoEar22 test: small craft per pass "
                       "balanced accuracy below 0.6). Intended to be retrained from labelled passes at the KRAKEN "
                       "site (v1.2). Do not use for operator decisions.",
            "results": {
                "cross_validation_hearmyship_by_day": "results/stage2_cv/hms__pann_frozen+demon+lofar.json",
                "test_qiandaoear22_second_use": {s: {o: {"per_window_roc_auc": t["results"][s]["per_window"][o]["roc_auc"],
                                                         "per_pass_balanced_accuracy":
                                                             t["results"][s]["per_pass_all_windows"][o]["all"]["balanced_accuracy"]}
                                                     for o in ("small_craft", "large_craft")}
                                                 for s in ("main", "comparison")}},
            "evidence": {"run_record": f"results/runs/{rec['run_id']}/record.json",
                         "test_record": f"results/runs/{rec['run_id']}/test_v11_evaluation.json"}}
        contract = write_stage2_linear_package(Embedding(net), out, rec["run_id"], clf, args.version,
                                               window_samples=dataset.CLIP_SAMPLES, extra=extra)
        timing = cpu_timing(out / "embedding.onnx", dataset.CLIP_SAMPLES)
        record = {"made_at": runs.now_iso(), "env": runs.envinfo.collect_env(),
                  "package": str(out.relative_to(HERE)), "contract": contract,
                  "sha256sums": (out / "SHA256SUMS").read_text(encoding="utf-8").splitlines(),
                  "laptop_cpu_seconds_per_window_embedding": timing,
                  "note": "timing is the embedding only, on the training laptop's CPU, not a Raspberry Pi 4",
                  "reproduce": f".venv/Scripts/python.exe export.py {run_dir.relative_to(HERE).as_posix()} "
                               f"--version {args.version}"}
        print(runs.save_json(run_dir / f"export_stage2_v{args.version}.json", record))
        return 0
    if _is_stage2(rec):
        names = rec["data"]["outputs"]
        net = model_mod.VesselDetector(outputs=len(names))
        net.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
        out = PACKAGE_ROOT / f"stage2-v{args.version}"
        extra = {"evidence": {
            "run_record": f"results/runs/{rid}/record.json",
            "label_record": rec["data"]["stage2_labels"],
            "validation_breakdown": f"results/runs/{rid}/val_craft_breakdown.json",
            "test_record": f"results/runs/{rid}/test_craft_evaluation.json"}}
        if args.experimental:
            extra = {**experimental_status(run_dir), **extra}
        contract = write_stage2_package(net, out, rid, sha, {n: rec["selection"]["threshold"][n] for n in names},
                                        args.version, window_samples=dataset.CLIP_SAMPLES, extra=extra)
        model_file, cli = "classifier.onnx", " --experimental" if args.experimental else ""
    else:
        sel = json.loads((run_dir / "selection_fp32.json").read_text(encoding="utf-8"))
        net = model_mod.VesselDetector()
        net.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
        out = PACKAGE_ROOT / f"stage1-v{args.version}"
        extra = {"evidence": {
            "run_record": f"results/runs/{rid}/record.json",
            "threshold_record": f"results/runs/{rid}/selection_fp32.json",
            "test_record": f"results/runs/{rid}/test_evaluation.json",
            "alert_rule_record": f"results/runs/{rid}/val_alert_rules.json",
            **({"close_rule_record": f"results/runs/{rid}/val_close_rules.json"} if args.t_off is not None else {})}}
        close = ({"t_off": args.t_off, "m": args.m, "max_event_s": args.max_event_s}
                 if args.t_off is not None else None)
        if (args.t_off is None) != (args.m is None):
            raise SystemExit("--t-off and --m go together")
        contract = write_package(net, out, rid, sha, sel["threshold"], args.k, args.n, args.version,
                                 window_samples=dataset.CLIP_SAMPLES, extra=extra, event_close=close)
        model_file = "detector.onnx"
        cli = f" --k {args.k} --n {args.n}" + (f" --t-off {args.t_off!r} --m {args.m} --max-event-s {args.max_event_s}"
                                                if close else "")
    timing = cpu_timing(out / model_file, dataset.CLIP_SAMPLES)
    record = {"made_at": runs.now_iso(), "env": runs.envinfo.collect_env(), "package": str(out.relative_to(HERE)),
              "contract": contract, "sha256sums": (out / "SHA256SUMS").read_text(encoding="utf-8").splitlines(),
              "laptop_cpu_seconds_per_window": timing,
              "note": "timing is on the training laptop's CPU, not a Raspberry Pi 4",
              "reproduce": f".venv/Scripts/python.exe export.py {run_dir.relative_to(HERE).as_posix()} "
                           f"--version {args.version}{cli}"}
    path = runs.save_json(run_dir / f"export_stage{contract['stage']}_v{args.version}.json", record)
    print(json.dumps({"package": record["package"], "parity_max_abs_diff": contract["parity"]["max_abs_diff"],
                      "timing": timing}, indent=1))
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
