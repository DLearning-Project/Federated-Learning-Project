"""Phase 6: export a selected run as a versioned KRAKEN model package (stage 1).

  .venv/Scripts/python.exe export.py results/runs/<run_id> --version 1.0.0 [--k 4 --n 5]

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


def export_onnx(net: torch.nn.Module, path: Path, window_samples: int) -> None:
    wrapped = Probability(net).eval()
    example = torch.zeros(2, window_samples)
    torch.onnx.export(wrapped, (example,), str(path), input_names=["waveform"], output_names=["probability"],
                      dynamic_axes={"waveform": {0: "batch"}, "probability": {0: "batch"}},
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


def write_package(net: torch.nn.Module, out: Path, run_id: str, checkpoint_sha256: str, threshold: float,
                  k: int, n: int, version: str, window_samples: int = 96000, extra: dict | None = None) -> dict:
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} already exists; packages are never overwritten, use a new version")
    out.mkdir(parents=True, exist_ok=True)
    net = net.eval().cpu()

    onnx_path = out / "detector.onnx"
    export_onnx(net, onnx_path, window_samples)
    _set_metadata(onnx_path, {"version": version, "stage": 1, "task": "vessel present",
                              "input_sample_rate": MODEL_RATE, "window_samples": window_samples,
                              "output": "probability", "source_run": run_id})
    torch.save(net.state_dict(), out / "detector_state_dict.pt")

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

    logit = float(np.log(threshold / (1 - threshold)))
    contract = {
        "package": "kraken-stage1",
        "version": version,
        "stage": 1,
        "task": "vessel present in a 3 s window (stage 1 of 2; stage 2 classifies small or large craft)",
        "source_run": run_id,
        "checkpoint_sha256": checkpoint_sha256,
        "input": {
            "recording_sample_rate": RECORDING_RATE,
            "channel": 0,
            "model_sample_rate": MODEL_RATE,
            "resampler": "soxr, quality HQ (python-soxr 1.1.0), as in training; the node may stream with "
                         "soxr.ResampleStream",
            "window_samples": window_samples, "window_s": window_samples / MODEL_RATE,
            "hop_samples": window_samples, "hop_s": window_samples / MODEL_RATE,
            "dtype": "float32, full scale +-1.0",
            "loudness": "normalized inside the model (RMS to -25 dBFS per window); do not normalize before",
        },
        "model": {"file": "detector.onnx", "sha256": sha256_file(onnx_path), "opset": OPSET,
                  "input_name": "waveform", "input_shape": ["batch", window_samples],
                  "output_name": "probability", "output_shape": ["batch"],
                  "pytorch_weights": "detector_state_dict.pt (model.VesselDetector)"},
        "decision": {"threshold": threshold, "threshold_logit": logit, "rule": "above = probability >= threshold",
                     "threshold_from": "maximum balanced accuracy on the validation split (float32 scoring)"},
        "alert_rule": {"k": k, "n": n,
                       "rule": "alert when at least k of the last n windows score at or above the threshold"},
        "event": {"opens": "first alerting window", "closes": "first window that no longer alerts",
                  "note": "a close rule with hysteresis (SDD Table 2.5: t_off for m windows) is not set yet"},
        "golden": {"input": "golden_input.npy", "output": "golden_output.npy", "tolerance": TOLERANCE,
                   "note": "synthetic signals; ONNX Runtime output must match golden_output within tolerance"},
        "parity": {"max_abs_diff": max_diff, "checked_with": "onnxruntime CPUExecutionProvider"},
        "runtime": {"engine": "onnxruntime", "threads": 0},
        "limitations": [
            "Trained on QiandaoEar22 (DigitalHyd SR-1 hydrophone, Qiandao Lake). KRAKEN uses an Aquarian AS-1; "
            "no performance on AS-1 audio is claimed until the lake recordings are evaluated.",
            "A tail shorter than one window at the end of a recording is not scored.",
        ],
        **(extra or {}),
    }
    (out / "contract.json").write_text(json.dumps(contract, indent=2) + "\n", encoding="utf-8")
    files = sorted(p.name for p in out.iterdir() if p.name != "SHA256SUMS")
    (out / "SHA256SUMS").write_text("".join(f"{sha256_file(out / f)}  {f}\n" for f in files), encoding="utf-8")
    return contract


def validation_parity(run_dir: Path, version: str) -> Path:
    """Score the cached validation windows with the package's ONNX model and compare with the run's
    float32 PyTorch validation scores (val_scores_fp32.csv). Validation only; test is not touched."""
    import pandas as pd
    import dataset
    import infer
    import runs
    run_dir = Path(run_dir)
    pkg = PACKAGE_ROOT / f"stage1-v{version}"
    contract, session = infer.load(pkg)
    cache = dataset.build_cache(dataset.MANIFEST, dataset.DATA_ROOT, dataset.CACHE_DIR, "val")
    waves = np.load(cache["waves"], mmap_mode="r")
    onnx_scores = np.concatenate([infer.score(session, contract, np.ascontiguousarray(waves[i:i + 64]))
                                  for i in range(0, len(waves), 64)])
    ref = pd.read_csv(run_dir / "val_scores_fp32.csv")["score"].to_numpy(np.float32)
    diff = np.abs(onnx_scores - ref)
    thr = contract["decision"]["threshold"]
    flips = int(np.sum((onnx_scores >= thr) != (ref >= thr)))
    out = {"made_at": runs.now_iso(), "package": f"kraken_package/stage1-v{version}",
           "model_sha256": contract["model"]["sha256"], "windows": int(len(ref)),
           "max_abs_diff": float(diff.max()), "mean_abs_diff": float(diff.mean()),
           "decisions_changed_at_threshold": flips,
           "compared_with": "val_scores_fp32.csv (PyTorch, float32, GPU)",
           "reproduce": f".venv/Scripts/python.exe export.py {run_dir.relative_to(HERE).as_posix()} "
                        f"--version {version} --check-val"}
    return runs.save_json(run_dir / f"export_stage1_v{version}_val_parity.json", out)


def main() -> int:
    import dataset
    import model as model_mod
    import runs
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--version", required=True)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--check-val", action="store_true", help="compare the existing package with validation scores")
    args = ap.parse_args()
    run_dir = Path(args.run_dir).resolve()
    if args.check_val:
        path = validation_parity(run_dir, args.version)
        print(path.read_text(encoding="utf-8"))
        return 0
    rec = json.loads((run_dir / "record.json").read_text(encoding="utf-8"))
    sel = json.loads((run_dir / "selection_fp32.json").read_text(encoding="utf-8"))
    ckpt = HERE / rec["selection"]["checkpoint"]
    sha = model_mod.sha256_file(ckpt)
    if sha != rec["selection"]["checkpoint_sha256"]:
        raise ValueError(f"{ckpt}: SHA-256 {sha} does not match the run record")
    net = model_mod.VesselDetector()
    net.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    out = PACKAGE_ROOT / f"stage1-v{args.version}"
    extra = {"evidence": {
        "run_record": f"results/runs/{rec['run_id']}/record.json",
        "threshold_record": f"results/runs/{rec['run_id']}/selection_fp32.json",
        "test_record": f"results/runs/{rec['run_id']}/test_evaluation.json",
        "alert_rule_record": f"results/runs/{rec['run_id']}/val_alert_rules.json"}}
    contract = write_package(net, out, rec["run_id"], sha, sel["threshold"], args.k, args.n, args.version,
                             window_samples=dataset.CLIP_SAMPLES, extra=extra)
    timing = cpu_timing(out / "detector.onnx", dataset.CLIP_SAMPLES)
    record = {"made_at": runs.now_iso(), "env": runs.envinfo.collect_env(), "package": str(out.relative_to(HERE)),
              "contract": contract, "sha256sums": (out / "SHA256SUMS").read_text(encoding="utf-8").splitlines(),
              "laptop_cpu_seconds_per_window": timing,
              "note": "timing is on the training laptop's CPU, not a Raspberry Pi 4",
              "reproduce": f".venv/Scripts/python.exe export.py {run_dir.relative_to(HERE).as_posix()} "
                           f"--version {args.version} --k {args.k} --n {args.n}"}
    path = runs.save_json(run_dir / f"export_stage1_v{args.version}.json", record)
    print(json.dumps({"package": record["package"], "parity_max_abs_diff": contract["parity"]["max_abs_diff"],
                      "timing": timing}, indent=1))
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
