# Acoustics CNN training: plan, results and run records

This is the single place that says what was done for the acoustics module's
machine learning, what the results are, and how every run is recorded so that
someone else can reproduce it. Setup commands live in [README.md](README.md).

**Goal.** Fine-tune an AudioSet-pretrained **PANN MobileNetV2** to detect
whether a vessel is present in a 3-second underwater recording (binary:
vessel / no vessel), then train it three ways on the same data and compare:

1. Centralized: one model sees all training data.
2. FedAvg with 3 simulated stations whose data is similar (IID).
3. FedAvg with 3 simulated stations whose data differs by recording day (non-IID).

The measured results are shown on the web app's acoustics page
(Intermediate and Advanced levels), served by `GET /api/v1/acoustics/experiments`.

## Status at a glance

| Phase | What | Status |
| --- | --- | --- |
| 0 | Inspect repository, GPU and model/dataset sources | Done (2026-10-28) |
| 1 | Reproducible Python environment with GPU PyTorch | Done (2026-10-28) |
| 2 | Dataset audit and leakage-safe splits | Done (2026-11-03; split balanced by distance 2026-11-09) |
| 3 | Centralized baseline | Done; test evaluated once (2026-11-13) |
| 4 | FedAvg, IID and by-day (non-IID), 1 and 3 local epochs | Done (2026-12-05) |
| 5 | Measured results on the web app | Done (2026-12-05) |

## Results

Selection on validation (highest validation ROC-AUC; threshold = maximum
validation balanced accuracy), then **one** evaluation on the test split
(2,145 windows: 1,445 vessel, 700 background). Test scores are float32.

| Experiment | Run | Test ROC-AUC | Test balanced acc. | Test F1 (vessel) | Vessel recall | Background recall | Val ROC-AUC (selected) | Selected after | Data sent |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Centralized | `20261113-005739_lr3e-5_ls0.1` | 0.939 | 85.6% | 0.871 | 80.8% | 90.4% | 0.943 | epoch 5 (5 passes) | – |
| FedAvg, IID, 1 local epoch | `20261205-174353_fedavg_iid_E1` | 0.944 | 85.2% | 0.859 | 78.1% | 92.3% | 0.943 | round 9 (9 passes) | 1811 MiB |
| FedAvg, by day, 1 local epoch | `20261205-180524_fedavg_day_E1` | 0.948 | 87.4% | 0.892 | 84.2% | 90.7% | 0.945 | round 9 (9 passes) | 1811 MiB |
| FedAvg, IID, 3 local epochs | `20261205-182312_fedavg_iid_E3` | 0.938 | 84.4% | 0.853 | 77.6% | 91.1% | 0.938 | round 3 (9 passes) | 639 MiB |
| FedAvg, by day, 3 local epochs | `20261205-183849_fedavg_day_E3` | 0.938 | 84.3% | 0.852 | 77.4% | 91.3% | 0.933 | round 3 (9 passes) | 639 MiB |

Generated from `backend/app/data/acoustics_experiments.json` (export of the run records above).

**How to read this.**

- One pass = one pass over all 10,808 training windows: one centralized
  epoch, or one FedAvg round with 1 local epoch (a 3-local-epoch round is 3
  passes). All FedAvg runs trained for about as many passes as the
  centralized run was allowed (2 head + 15 all-layer epochs), without early
  stopping; the best round was chosen on validation.
- Each configuration was trained **once** (one seed). Differences of about
  0.01 ROC-AUC or less may not repeat with another seed.
- Data sent counts the full float32 model state (about 18 MB) downloaded and
  uploaded by each of the 3 stations every round.
- The centralized run's total time includes hours the laptop spent asleep;
  compare the median time per epoch or round instead.

## Phase 2: audit and splits (2026-11-03)

Code: `qiandao.py` (what names and folders mean), `extract.py`, `audit.py`,
`split.py`, tests in `tests/test_phase2.py`. Reproduce from
`training/acoustics/`:

```bash
.venv/Scripts/python.exe extract.py   # hash zips, extract to data/qiandaoear22_full/
.venv/Scripts/python.exe audit.py     # results/audit/inventory.csv, summary.json
.venv/Scripts/python.exe split.py     # splits/split_manifest.csv (+ .sha256), split_summary.json
```

**Audit findings** (`results/audit/summary.json`):

- 26,338 files in 17 archives, all readable. Only **10,637 are distinct**
  (by SHA-256): 10,587 ship clips (8.8 h, all 52,734 Hz mono 32-bit 3.0 s)
  and 50 background files (4.2 h, 24-bit, 300.94 s each).
- Each folder is one "target vs. other" task built from the same pool, so
  the same clip is stored up to four times. All "… - 副本" ("copy") files are
  byte-identical to a clip with the original name.
- Recordings are 5 minutes long and form **28 continuous sessions**.

**Decisions:**

- Labels: vessel = any ship clip; no vessel = 3-second windows (offsets
  0, 3, … 297 s) of the background files. The 100 clips whose only source is
  `Car` are excluded.
- Grouping is by **session**: neighbouring recordings hear the same vessel
  pass, so a recording-level split would leak. Ship sessions longer than 6
  recordings are cut into 30-minute blocks with a 5-minute gap between
  blocks that land in different splits (4 recordings, 395 clips dropped).
- Blocks are assigned to minimize size mismatch and mismatch in closest-vessel
  distance (near/medium/far), best of 300 seeded restarts (seed `20261103`).
  `split.py` refuses any split where a group, recording or file hash appears
  in two splits.

| Split | Vessel | No vessel | Near / medium / far |
| --- | --- | --- | --- |
| train | 7,208 | 3,600 | 37 / 51 / 12% |
| val | 1,439 | 700 | 36 / 53 / 10% |
| test | 1,445 | 700 | 36 / 53 / 11% |

**Limitations:** background files are hand-picked clean recordings with no
date, so the model could partly learn "which recording session" instead of
"vessel or not"; validation background comes from a single session.

## Phase 3: centralized baseline

**Model** (`model.py`, provenance in [pretrained.json](pretrained.json)):
PANN MobileNetV2 code (MIT) with AudioSet weights (CC-BY-4.0, Zenodo
3987831). The network computes the log-Mel spectrogram itself (32 kHz, window
1024, hop 320, 64 Mel bands, 50–14,000 Hz). Each 3 s window is scaled to the
same loudness inside the model, so absolute recording level is not a cue. The
527-class AudioSet layer is replaced by dropout 0.5 + Linear(1024→1).

**Data** (`dataset.py`): channel 0, resampled once per file with `soxr` to
32 kHz, cut into 3 s windows, cached as float32 `.npy` in `data/cache/`
(gitignored). Training-only augmentation: circular time shift, and PANN
SpecAugment inside the model.

**Training** (`train.py train`): class-weighted binary cross-entropy (each
class contributes equally), AdamW, 2 epochs training only the head at
1e-3, then all layers at 3e-5 with cosine decay, label smoothing 0.1, batch
16, bfloat16 mixed precision for training steps (scoring in float32), early
stopping after 4 epochs without a better validation ROC-AUC.

**Selected run: `20261113-005739_lr3e-5_ls0.1`** (best epoch 5 of 9). An
earlier run at learning rate 1e-4 (`20261112-221835_baseline`) overfitted
strongly (validation loss rose past 2) and is not used. The overfit test
(`20261112-220702_overfit`) passed: the model memorized 20 clips.

The test split of run 2 was evaluated twice, both on record: first with
bfloat16 scoring (`test_bf16_*`), then in float32 (`test_*`) after ties at the
threshold were found. Nothing was chosen from test results; the float32
evaluation is the one reported.

## Phase 4: FedAvg (`fedavg.py`)

Three stations are simulated one after another on one GPU. Each round:

1. every station loads the global weights and trains locally with a **fresh
   AdamW** for E local epochs on its own windows only (its own class weights);
2. each station returns its full state dict;
3. the server averages every floating-point tensor (weights and BatchNorm
   running statistics) with weights **n_k / n** (FedAvg, McMahan et al.
   2017); `num_batches_tracked` takes the maximum;
4. the global model is scored on the validation split. Each station's own
   model is also scored before averaging, to show how far stations drift.

Everything else matches the centralized run: same starting weights, learning
rates, schedule values (cosine decay over local epochs, `t = r·E + e`), label
smoothing, batch size and augmentation. The first round(s) train only the
head, like the centralized head epochs.

**Partitions** (training split only; validation and test stay with the server):

- **IID:** every window goes to a random station, stratified by label
  (seed `20261205`): 3,603 / 3,603 / 3,602 windows.
- **By day (non-IID):** vessel windows by recording day: Station A 24–25 June,
  Station B 26 June, Station C 28 June. Background files have no date, so
  each station gets its own contiguous stretch of background files sized so
  every station is 66–68% vessel. The skew is in recording conditions and
  vessel types, not in labels: for example Station A never hears the QianDao
  ferry, and only Station C hears cargo ships. Sizes 2,166 / 5,133 / 3,509.

Manifests: `results/federated/partitions/{iid,day}.csv` and `summary.json`.

## Phase 5: web app

`export_web.py` reads the saved run records (it never trains or re-scores)
and writes `backend/app/data/acoustics_experiments.json`: per-epoch or
per-round curves, validation and test metrics, confusion matrices, test
recall by closest distance and by sound source, partitions, bytes sent and
the model's parameter counts. The backend serves it with `mode: "measured"`.

`curate_web_clips.py` picks 45 windows from the **test split** for the spectrogram cards (single vessels by type and distance, named vessels heard with others, far-and-weak, crowded scenes, background, and windows the centralized model got wrong) and stores each window's score from every run's one-time test evaluation in `backend/app/data/acoustics_clips.json`. The backend serves those windows from the full dataset folder when it is present (`ACOUSTICS_FULL_DATA_DIR`, default `training/acoustics/data/qiandaoear22_full`), otherwise the small sample folder.

## Reproduce

From `training/acoustics/` with the environment from [README.md](README.md)
and the dataset extracted (Phase 2):

```bash
.venv/Scripts/python.exe dataset.py                       # build audio caches
.venv/Scripts/python.exe train.py train --name lr3e-5_ls0.1 --lr 3e-5 --label-smoothing 0.1
.venv/Scripts/python.exe fedavg.py partitions
.venv/Scripts/python.exe fedavg.py train --scheme iid --eval-clients
.venv/Scripts/python.exe fedavg.py train --scheme day --eval-clients
.venv/Scripts/python.exe fedavg.py train --scheme iid --local-epochs 3 --head-rounds 1 --rounds 5 --eval-clients
.venv/Scripts/python.exe fedavg.py train --scheme day --local-epochs 3 --head-rounds 1 --rounds 5 --eval-clients
# for each selected run, once:
.venv/Scripts/python.exe evaluate.py rescore-val results/runs/<run_id>
.venv/Scripts/python.exe evaluate.py test results/runs/<run_id>
.venv/Scripts/python.exe export_web.py
.venv/Scripts/python.exe curate_web_clips.py
```

Each run's `record.json` has its exact command under `reproduce`.

## Data source

QiandaoEar22 (Du & Hong, 2024): hydrophone recordings from Qiandao Lake,
China, recorded with a DigitalHyd SR-1 at 52,734 Hz (specified band
1–25.8 kHz; levels below 1 kHz are not calibrated). The full set was
downloaded from an author-hosted OneDrive (Xiaoyang Du, Shanghai Acoustics
Laboratory, CAS); archive hashes are in `results/audit/archives.csv`. The
documentation does not state a license, so no audio is committed to this
repository.

## Run records (required for every training run)

Every run gets a unique run ID and a machine-readable record in
`results/runs/<run_id>/`. Start from `envinfo.collect_env()` and add:

- **Who/why:** date and time, operator, experiment name, goal.
- **Code:** Git branch, commit SHA, dirty or clean.
- **Machine:** OS, Python and package versions, PyTorch, CUDA runtime and
  driver, GPU name and VRAM.
- **Data:** dataset source, archive hashes; label rule; class counts; split
  manifest path and hash; grouping rule; seeds; IID/non-IID scheme and client
  counts.
- **Preprocessing:** decoding, channel handling, sample rates, resampler, clip
  length, normalization, augmentation (training only).
- **Model:** implementation source, checkpoint URL, license and hash, outputs,
  frozen layers, head definition.
- **Training:** loss, optimizer, learning rate and schedule, batch size,
  epochs, early stopping, class weights, mixed precision.
- **FL only:** rounds, local epochs, client participation, aggregation weights,
  optimizer resets, client sample counts, bytes transferred.
- **Results:** per-epoch or per-round metrics; confusion matrix; per-class
  precision, recall and F1; training time; peak VRAM.
- **Selection:** the rule for picking the best checkpoint, its path and hash,
  and the single test evaluation.
- **Reproduce:** the exact commands.

Never edit a result file by hand, and never report a number that is not in a
saved record. Raw audio, `.venv/` and weight files stay out of Git.
