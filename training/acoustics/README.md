# Acoustics training (offline)

Offline PyTorch experiments for the underwater acoustics module: binary
vessel-present / no-vessel detection with an AudioSet-pretrained PANN
MobileNetV2, trained centralized and with FedAvg across 3 simulated stations
(IID and by recording day). Measured results are exported as JSON for
`backend/app/modules/acoustics/` (`export_web.py`). Nothing here runs inside
the API.

Owner: Bryn. Status: **Phases 0–5 done.** Results, decisions and the required
run-record fields are in [TRAINING.md](TRAINING.md).

## Layout

```text
training/acoustics/
  README.md               this file: setup and GPU verification
  TRAINING.md             results, decisions, run-record rules
  requirements*.txt       direct dependencies / full verified lockfile
  envinfo.py              environment provenance + GPU smoke test
  qiandao.py extract.py audit.py split.py   dataset parsing, audit, leakage-safe splits
  dataset.py              manifest -> cached 32 kHz 3 s windows
  model.py pretrained.json  PANN MobileNetV2 + new vessel head, checkpoint provenance
  train.py                centralized training (reusable train/predict/metrics)
  fedavg.py               partitions + FedAvg with 3 simulated stations
  evaluate.py breakdown.py  float32 re-scoring, the one-time test evaluation
  export_web.py           run records -> backend/app/data/acoustics_experiments.json
  curate_web_clips.py     45 test-split windows + model scores -> backend/app/data/acoustics_clips.json
  bundle_web_clips.py     their exact 3 s audio -> backend/app/data/acoustics_clips/ (committed, CC BY 4.0)
  runs.py                 run IDs and records
  splits/                 split manifest (committed)
  results/                audit, partitions, run records (committed, never hand-edited)
  tests/                  pytest suite (CPU, synthetic data)
  data/ checkpoints/ .venv/   audio, weights, environment (gitignored)
```

## 1. Set up the environment

Prerequisites: Windows 10/11 or Linux, **Python 3.12** and an NVIDIA GPU whose
driver supports **CUDA 13.0 or newer** (check the "CUDA Version" in the top
right of `nvidia-smi`). Python 3.14 is not used: several audio/ML packages lag
behind new Python releases.

From the repository root, in Git Bash:

```bash
cd training/acoustics
py -3.12 -m venv .venv                       # Linux/macOS: python3.12 -m venv .venv
.venv/Scripts/python.exe -m pip install --upgrade pip
.venv/Scripts/python.exe -m pip install -r requirements.lock.txt
```

In PowerShell, use `.venv\Scripts\python.exe` instead. On Linux the
interpreter is `.venv/bin/python`. To activate the environment instead of typing
the full path: `source .venv/Scripts/activate` (Git Bash) or
`.venv\Scripts\Activate.ps1` (PowerShell).

`requirements.lock.txt` reproduces the exact verified environment.
`requirements.txt` lists only the direct dependencies. Use it when upgrading
deliberately, then regenerate the lockfile and save a new environment report.

### Why these versions

| Choice | Reason |
| --- | --- |
| Python 3.12 | Stable wheels for every package below; 3.14 is too new |
| `torch==2.14.1+cu130` | Newest build on the CUDA 13.0 index (2026-10-28). The 2.15 builds target CUDA 13.2, newer than the 581.32 driver supports |
| No `torchaudio` | Its CUDA wheels stop at 2.11 and do not match torch 2.14. Audio I/O uses `soundfile` and resampling uses `soxr` instead |
| `torchlibrosa` | The STFT and log-Mel layers that the original PANN models compute **inside** the network. Using them avoids computing Mel features twice |
| `librosa` | Required by `torchlibrosa` for Mel filter banks. Also used for audio inspection |

The PANN front-end settings (32 kHz, 1024-sample window, hop 320, 64 Mel bins,
50 Hz to 14 kHz) come from the original `audioset_tagging_cnn` configuration.
Check them against the checkpoint in Phase 3 before training.

## 2. Verify the GPU

```bash
nvidia-smi
.venv/Scripts/python.exe envinfo.py --save results/env/<date>_<machine>.json
```

`envinfo.py` prints and saves OS, Python and package versions, the CUDA runtime,
the cuDNN version, the driver version, GPU name and VRAM, and the Git branch,
commit and dirty status. It then runs a smoke test on the GPU:

1. a 1024×1024 matrix multiply, and
2. the PANN STFT → log-Mel front end on two 1-second random waveforms, checking
   that the output shape is `(2, 1, 101, 64)` and that every value is finite.

It exits with code 0 only if the smoke test passes. Use `--skip-smoke` to collect
versions only.

### Reference machine (verified 2026-10-28)

| Item | Value |
| --- | --- |
| OS | Windows 11 (10.0.26200) |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU, 8 GB VRAM, compute 8.9 |
| Driver / max CUDA | 581.32 / 13.0 |
| PyTorch / CUDA runtime / cuDNN | 2.14.1+cu130 / 13.0 / 9.24 |
| Python | 3.12.10 |

Full report: `results/env/2026-10-28_rtx4060-laptop.json`. With 8 GB of VRAM,
start Phase 3 with a small batch size (for example 16) and increase it only
after measuring peak memory.

## 3. Run records (applies to every later phase)

Every training or evaluation run gets a unique run ID and a machine-readable
record. Start each record from `envinfo.collect_env()` and add the fields
listed in [TRAINING.md](TRAINING.md#run-records-required-for-every-training-run).
Measured results go in `results/` and must never be hand-edited. Raw audio, `.venv/` and weight files (`*.pt`, `*.pth`, `*.ckpt`)
are gitignored.
