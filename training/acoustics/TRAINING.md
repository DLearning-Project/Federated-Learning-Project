# Acoustics CNN training: plan, progress and run records

This is the single place that says what has been done for the acoustics
module, what comes next, and how every training run must be recorded so that
someone else can reproduce it. Setup commands live in [README.md](README.md).

**Goal.** Fine-tune an AudioSet-pretrained **PANN MobileNetV2** to detect
whether a vessel is present in a 3-second underwater recording (binary:
vessel / no vessel). Train it three ways on the same data and compare:

1. Centralized: one model sees all training data.
2. FedAvg with 3 simulated stations whose data is similar (IID).
3. FedAvg with 3 simulated stations whose data is skewed (non-IID).

The measured results will be shown on the acoustics page of the web app. The
trained model and preprocessing may later be reused by the KRAKEN buoy project,
which does not use federated learning.

**Models have been trained (Phase 3, 2026-11-12 to 11-13); see Phase 3 below.** Before that, nothing in this repository was a training
result. Every number on the web app's acoustics page is either a toy FedAvg
calculation or a spectrogram computed from audio (see "Done so far").

## Status at a glance

| Phase | What | Status |
| --- | --- | --- |
| 0 | Inspect repository, GPU and model/dataset sources | Done (2026-10-28) |
| 1 | Reproducible Python environment with GPU PyTorch | Done (2026-10-28, commit `b035139`) |
| — | Web app: spectrogram explorer (backend + frontend) | Done (backend `cda9c87`, frontend `cc50fc3`) |
| 2 | Dataset audit and leakage-safe splits | Done (2026-11-03; split balanced by distance 2026-11-09) |
| 3 | Centralized baseline | Test evaluated 2026-11-13 (run 2); alert rule 4 of 5 chosen 2026-11-16 |
| 6 | Package the model for KRAKEN (done before 4 and 5, see below) | Stage 1 package v1.0.0 exported 2026-11-16; stage 2 in progress |
| 4 | FedAvg, IID and non-IID | Not started |
| 5 | Show measured results on the web app | Not started |

### Order and deadlines (set 2026-11-12)

Phases run 1 → 2 → 3 → **6** → 4 → 5, because the KRAKEN deadline comes first:

- **KRAKEN: 2026-11-21.** The packaged model must be ready on the laptop.
  On 2026-11-22 we record at a lake (Aquarian AS-1, 48 kHz, 24-bit) and run
  the model **offline** on those recordings afterwards. Running live on the
  Raspberry Pi 4B is a stretch goal. Target: tested Phase 3 model by about
  2026-11-17, package by 2026-11-20.
- **ECE 525 (FedAvg, Phases 4–5): 2026-12-05.**

Phase 3 is therefore kept lean. Training stays in this repository. KRAKEN has
its own repository, which receives a **versioned model package** exported from
here (weights as PyTorch and ONNX, preprocessing settings, threshold, alert
rule, SHA-256 of every file). Changing the threshold or alert rule needs no
retraining: it is a new package version with the same weights.

The lake recordings are a **test set first**; their labels come from the
field log. If they are ever used to choose a threshold, that is done on one
part of the recordings and tested on the rest, and recorded.

## Done so far

### Phase 0: inspection (2026-10-28)

Read the existing web app, confirmed the team conventions (`CalcEnvelope`
responses with `mode`, `units` and `assumptions`; one folder per module) and
checked the machine:

- GPU: NVIDIA GeForce RTX 4060 Laptop GPU, 8 GB VRAM, driver 581.32
  (supports CUDA up to 13.0).
- Python 3.12 and 3.14 installed; 3.12 chosen.

### Phase 1: environment (2026-10-28, commit `b035139`)

Created `training/acoustics/.venv` (Python 3.12.10) with exact pins in
`requirements.txt` and a full freeze in `requirements.lock.txt`. Key choices:

- `torch==2.14.1+cu130`: newest build for CUDA 13.0, which the driver supports.
- No `torchaudio`: its CUDA builds stop at 2.11. Audio is read with
  `soundfile` and resampled with `soxr`.
- `torchlibrosa`: the STFT and log-Mel layers that PANN models run inside the
  network, so features are not computed twice.

`envinfo.py` records versions, GPU and Git state for run records, and smoke-tests
the GPU, including the PANN log-Mel front end. The verified report is
`results/env/2026-10-28_rtx4060-laptop.json`.

### Web app: spectrogram explorer (2026-10-29 to 2026-10-30)

Not training, but it uses the same preprocessing ideas, so it is listed here.

- **Backend** (`backend/app/modules/acoustics/`, commit `cda9c87`):
  `GET /api/v1/acoustics/clips` lists local QiandaoEar22 files.
  `POST /api/v1/acoustics/spectrogram` reads 3 s of audio, resamples it to
  32 kHz (or 16 kHz), and computes a log-Mel spectrogram with the PANN
  front-end settings, live on every request (about 30–40 ms). Real recordings
  are labeled `measured`; the built-in synthetic signal is labeled
  `illustrative`. 59 backend tests pass.
- **Frontend** (`frontend/src/modules/acoustics/`): the "What the model hears"
  card with a clip picker, six presets and Advanced controls.

The backend's resampler is a simple FFT method meant for display. Training
must use `soxr` (Phase 2/3) and record that choice.

### Phase 2: audit and splits (2026-11-03)

Code: `qiandao.py` (what names and folders mean), `extract.py`, `audit.py`,
`split.py`, tests in `tests/test_phase2.py` (21 pass). Reproduce from
`training/acoustics/`:

```bash
.venv/Scripts/python.exe extract.py   # hash zips, extract to data/qiandaoear22_full/
.venv/Scripts/python.exe audit.py     # results/audit/inventory.csv, summary.json
.venv/Scripts/python.exe split.py     # splits/split_manifest.csv (+ .sha256), split_summary.json
```

**Audit findings** (`results/audit/summary.json`):

- 26,338 files in 17 archives, all readable. Only **10,637 are distinct**
  (by SHA-256): 10,587 ship clips (8.8 h, all 52,734 Hz mono 32-bit 3.0 s)
  and 50 background files (4.2 h, 24-bit, 300.94 s each). The documentation
  says 10,611 ship records from 143 recordings; we find 130 recordings.
- Each folder is one "target vs. other" task built from the same pool, so
  the same clip is stored up to four times. UUV/* and noise_target/target add
  no new audio; SpeedBoat and KaiYuan hold every distinct ship clip.
- All 2,578 "… - 副本" files are byte-identical to a clip with the original
  name in another folder. They add nothing.
- DATA0145–0147 exist on both cards (DATA0001, DATA0002) with different
  content: card + number identifies a background file, not the number alone.
- Recordings are 5 minutes long and start 300–302 s apart, forming **28
  continuous sessions** (the largest holds 2,110 clips). The `label__k`
  field is just the single/multiple flag, not a class.
- Name quirks kept as they are, but counted: sources without distance or
  audibility (`ArtificialSignals` 972, `Unknown` 46, `No7` 28,
  `QianDao_M_MS` 10, `No7_Slow_Down` 8), 51 empty source names, and
  `KaiYan` (191 clips, probably a typo of `KaiYuan`).

**Decisions (2026-11-03):**

- Labels: vessel = any ship clip; no vessel = 3-second windows (offsets
  0, 3, … 297 s) of the background files.
- Clips where every vessel is far and weak (1,171) are **kept** as vessel,
  because a deployed buoy mostly hears distant vessels. They are flagged
  `all_far_weak`, and Phase 3 must report their recall separately.
- The 100 clips whose only source is `Car` (far, weak) are **excluded**:
  not a watercraft and not clean background. Clips that mix a vessel with
  `ArtificialSignals` or `Helicopter` stay.
- Grouping is by **session**, not single recording: neighbouring recordings
  hear the same vessel pass, so a recording-level split would still leak.
  Noise sessions are runs of consecutive file numbers on one card (6 runs).
- **Revised 2026-11-09: 30-minute blocks with gaps.** Splitting whole
  sessions left validation at 19% and test at 23% near-vessel clips against
  45% in train, because two sessions hold 71% of all near clips and each is
  larger than a whole 15% split. Ship sessions longer than 6 recordings are
  now cut into blocks of 6 (30 min); the 5-minute recording between two
  blocks is a gap that joins them if both land in the same split and is
  dropped otherwise. No two splits hold recordings less than 5 minutes apart
  (`split.py` checks this), at the cost of 4 recordings (395 clips, 3.8%).
- The assignment minimizes size mismatch plus the mismatch in
  closest-vessel distance mix (near/medium/far), best of 300 seeded restarts
  improved by moving or swapping blocks (seed `20261103`). `split.py`
  refuses any split where a group, recording or file hash appears in two
  splits.
- Why not a perfectly "real-world" split: a deployed buoy hears unseen time
  with whatever vessels pass, which whole sessions imitate best. But the
  project compares centralized and FedAvg training on one test set, so a
  test set skewed by chance would make that comparison noisy. Realism comes
  from the evaluation instead (see Phase 3).

**Result** (`splits/split_summary.json`, manifest SHA-256 `b6a43609…5c47`):

| Split | Vessel | No vessel | Ship blocks + noise sessions | Near / medium / far | All far-and-weak |
| --- | --- | --- | --- | --- | --- |
| train | 7,208 (71.4%) | 3,600 (72%) | 28 + 2 | 37 / 51 / 12% | 802 |
| val | 1,439 (14.3%) | 700 (14%) | 7 + 1 | 36 / 53 / 10% | 23 |
| test | 1,445 (14.3%) | 700 (14%) | 6 + 3 | 36 / 53 / 11% | 158 |

**Limitations to keep in mind:**

- Splits still differ in some content: test has no 2022-06-26 clips,
  validation has only 23 all-far-and-weak clips (report far-and-weak recall
  on test), and validation noise comes from one session.
- A vessel heard at the end of one block could in principle still be heard
  after the 5-minute gap; this is a much smaller risk than splitting by clip,
  but not zero.
- Background files have no date or link to the ship recordings, so the model
  could partly learn "which card or day" instead of "vessel or not". Look for
  this in Phase 3 errors.
- Vessel examples outnumber no-vessel windows about 2 : 1; Phase 3 must
  account for it (class weights or balanced sampling) and report per-class
  metrics.
- The background clips were hand-picked "without targets and other
  interference" (paper, §2.2), so they are cleaner than what a buoy hears;
  false-alarm rates measured on them are optimistic.
- The audit summary records `dirty: true` only because an unrelated,
  untracked report draft (`docs/`) was present; the code was commit
  `f09bab8` with no modified tracked files.

**Comparison with the authors' results.** The paper (Du & Hong,
arXiv:2406.04354, §3.1) reports 99.79% accuracy (CRNN, log-Mel) on the
same binary task, using "the first 5000 ship noise recordings" and the same
50 background files, split 70/15/15 with no mention of grouping by recording.
Neighbouring 3-second clips of one pass were then probably in both training
and test, so that figure is likely optimistic. Expect lower numbers from our
leakage-safe split; that difference is a finding, not a failure.

## The training pipeline, step by step

Each phase ends with files that the next phase depends on. Do not skip ahead:
for example, a model trained before the splits are fixed cannot be compared
with later runs.

### Phase 2: dataset audit and splits

**Why this matters.** If 3-second clips cut from the same original recording
land in both the training and test sets, the model can recognize the
recording instead of the vessel, and the test score will be misleadingly high
("leakage"). Splits must therefore be made **by original recording**, before
anything else.

Steps:

1. Get the full dataset from an official source (see "Data source" below) and
   record the source URL, license, download date and a SHA-256 hash of every
   archive.
2. Write `audit.py` to inventory every file: path, label folder, sample rate,
   channels, bit depth, duration, whether it can be read, and the fields
   parsed from the file name.
3. Decide the binary labels: ship clips (`speedboat_target`, `speedboat_other`)
   = vessel present; background noise (`DATA0XXX`) = no vessel. Decide how to
   handle clips where all vessels are far and weak (`F_W`), and record the rule.
4. Confirm what identifies an original recording. The documentation describes
   the 14-digit field as the segment's start/stop time; the local files
   suggest clips from one recording share it (two local clips share
   `20220628101217` with different clip numbers). The documentation says there
   are 143 original ship recordings, which is a useful check.
5. Split by recording into train / validation / test (for example 70/15/15)
   with a fixed seed, balancing vessel and no-vessel counts where possible.
   Save `splits/split_manifest.csv` (one row per clip: path, label, group,
   split) and its SHA-256 hash.
6. Write down any limitation, for example if noise files have no recording
   group.

Outputs: `results/audit/` (inventory and summary), `splits/split_manifest.csv`.

### Phase 3: centralized baseline

**What fine-tuning means here.** The pretrained network already knows general
sound features from AudioSet. We keep those layers, replace the final layer
(the "head", which originally scored 527 AudioSet classes) with a new one that
outputs vessel / no vessel, and train on our data. Training only the head
first, then unfreezing more layers with a small learning rate, is a common way
to avoid destroying the pretrained features.

Steps:

1. Confirm the PANN MobileNetV2 implementation, checkpoint URL, license and
   input format (32 kHz mono waveform; the model computes the log-Mel itself).
   Record the checkpoint's SHA-256. **Done 2026-11-12, see
   [pretrained.json](pretrained.json):** code MIT, weights CC-BY-4.0
   (Zenodo 3987831), MD5 matches Zenodo, front end 32 kHz / 1024 / 320 /
   64 mels / 50–14,000 Hz confirmed against the checkpoint's own mel matrix.
   The original head is two layers (1280→1024→527); we replace only the last.
2. Write `dataset.py` (reads the split manifest, loads audio with `soundfile`,
   resamples with `soxr` to 32 kHz, returns waveform + label) and `model.py`
   (loads the checkpoint, replaces the head). **`dataset.py` done
   2026-11-12:** it refuses a manifest whose SHA-256 is not `b6a43609…5c47`,
   keeps channel 0, resamples each whole file once with `soxr` HQ, then cuts
   the 3 s windows; no normalization. Caches are float32 `.npy` files in
   `data/cache/` (gitignored, 5.8 GB) named by a key of manifest hash, split
   and all preprocessing settings (`dataset.PREPROCESS`); rerunning reuses
   them. Training-only augmentation: random gain ±6 dB and circular time
   shift. Build: `.venv/Scripts/python.exe dataset.py`. Tests:
   `tests/test_dataset.py`.
3. Check tensor shapes on a tiny batch.
   **`model.py` done 2026-11-12:** PANN's MobileNetV2 code copied with its MIT
   notice; checkpoint loads with no missing or extra keys; head =
   dropout 0.5 + Linear(1024→1). The STFT / log-Mel front end runs in float32
   even under mixed precision, because squared amplitudes of quiet underwater
   audio underflow in float16 (test: `tests/test_model.py`).
3. **Shape check done 2026-11-12** (`python model.py`, 4 validation clips on
   the GPU): waveform (4, 96000) → log-Mel (4, 1, 301, 64) → embedding
   (4, 1024) → logits (4,).
4. **Overfit test:** train on about 20 clips until the model memorizes them. If
   it cannot, there is a bug; fix it before real training. **Passed
   2026-11-12**, record `results/runs/20261112-192704_overfit/` (commit
   `0d29169`, clean): 10 + 10 training clips, all layers trained, no
   augmentation or dropout, 40 epochs.

   **4b. Loudness check** (`level_check.py`, record
   `results/runs/20261112-192741_level_check/`): a one-number classifier on
   clip RMS level separates the classes on validation almost as well as any
   model could be expected to (ROC-AUC 0.990, balanced accuracy 0.884).
   Median level: background about −64 dBFS, vessel clips about −38 dBFS, in
   both train and validation. Part of this is real (vessels are loud), but the
   two classes were also recorded at different times and the background was
   hand-picked, so a model can score well by learning "loud recording". This
   matters most for KRAKEN: the AS-1 and its recorder will have a different
   gain, so absolute level will not mean the same thing at the lake. (The
   record shows `dirty: true` only because the untracked overfit record folder
   existed; no tracked file was modified.)

   **Decision (2026-11-12): normalize loudness inside the model.**
   `VesselDetector` scales every 3 s window to RMS −25 dBFS before the
   front end (`model.normalize_rms`), so it must recognize what a vessel
   sounds like, not how loud the recording is; because it is part of the
   model, the ONNX export for KRAKEN includes it. Gain augmentation was
   dropped (normalization undoes it); the circular time shift stays. Expect
   lower validation and test numbers than without normalization: that is the
   honest cost of removing the shortcut. Normalization cannot remove other
   recording differences (for example spectral tilt of the two recording
   setups); the lake recordings are the real check. Overfit test passed again
   with normalization: `results/runs/20261112-220702_overfit/` (commit
   `806ddec`, clean).

   **More background data (discussed 2026-11-12):** the 50 background files
   are one site and hand-picked quiet, so false alarms on rain, wind, fish or
   hull noise are likely. Background from another dataset added only as "no
   vessel" would create a new shortcut ("hydrophone B = no vessel"); extra
   data should contain both classes from the same equipment. Not for the
   KRAKEN v1 model. Candidates: mixing background into vessel clips during
   training (cheap), and after 2026-11-22 part of our own lake recordings,
   split by session, for a v2 model.
5. Train on the training split, checking the validation split after every
   epoch. Keep the checkpoint with the best validation ROC-AUC (how often a
   vessel window scores higher than a no-vessel window; it does not depend on
   a threshold). Then set the threshold on validation where the model is
   equally good at both classes (maximum balanced accuracy), and choose the
   alert rule there too. Save all validation and test scores so another
   threshold rule can be applied later without retraining. Start with batch
   size 16 (8 GB GPU) and measure peak memory before increasing it.
   **Run 1, `20261112-221835_baseline`** (commit `085bfa2`, clean; record,
   `val_scores.csv`, `val_breakdown.json` and `curves.png` in
   `results/runs/20261112-221835_baseline/`; weights
   `checkpoints/20261112-221835_baseline/best.pt`, SHA-256 in the record).
   Settings as in `train.py train` defaults: head 2 epochs at 1e-3, then all
   layers at 1e-4, batch 16, patience 4. Stopped early after 12 epochs; best
   epoch 8, validation ROC-AUC 0.934. Threshold (max balanced accuracy)
   0.99999; at it, validation vessel recall 0.962 and no-vessel recall 0.807
   (balanced accuracy 0.885). Peak VRAM 370 MB. What it shows:

   - **Overfitting from the start:** training loss falls to about 0.005 while
     validation loss rises from 0.77 (epoch 1) to 2.4 (epoch 12).
   - **Overconfident scores:** 99% of validation vessel windows score above
     0.99996, so the useful threshold sits at 0.99999. A threshold that close
     to 1 is fragile; the package should store it as a logit.
   - **False alarms concentrate in a few background files.** Validation
     background is one 35-minute session (`DATA0039`–`DATA0045`). At the
     threshold, `DATA0045` gives false alarms in 74% of its windows,
     `DATA0039` 24%, `DATA0040` 19%, `DATA0043` none. Either the model learned
     what the two training background sessions sound like, or some of these
     "background" files contain faint vessels. Listening to `DATA0045` would
     tell which.
   - Vessel recall at the threshold: near 0.975, medium 0.970, far 0.878.
   - Epoch 12 took 3,346 s instead of about 30 s; the laptop was in Modern
     Standby from about 14:20 to 15:00 local during the run (Windows power
     log). Keep the laptop awake during training.

   **Run 2, `20261113-005739_lr3e-5_ls0.1`** (commit `9fc5c9b`, clean):
   as run 1 but full fine-tuning at learning rate 3e-5 and label smoothing
   0.1. Stopped after 9 epochs; best epoch 5, validation ROC-AUC 0.943.
   Threshold 0.923; at it, vessel recall 0.966, no-vessel recall 0.783
   (balanced accuracy 0.874). Compared with run 1:

   - Validation loss stays between 0.54 and 0.71 instead of climbing past 2,
     and the threshold is no longer pinned at 1 (1% of vessel windows score
     below 0.888). Validation ROC-AUC still falls after epoch 5, so the model
     still starts to overfit; early stopping keeps epoch 5.
   - The false-alarm pattern is the same: `DATA0045` 83% of its windows,
     `DATA0040` 27%, `DATA0039` 23%, `DATA0043` none.
   - Vessel recall at the threshold: near 0.956, medium 0.961, far 0.993.
   - Epochs 5 and 7 took 12,231 s and 28,216 s (overnight) although the
     process asked Windows to stay awake, so the request does not cover this
     laptop's standby (probably the lid or a power-button sleep).

   **`DATA0045` looked at (2026-11-13):** a spectrogram shows steady
   horizontal lines near 720/780, 1,420, 2,130 and 2,840 Hz for all 5
   minutes, quieter than a close speedboat pass but clearly above the quiet
   file `DATA0043`; the operator hears a hum. Steady lines like these are
   machinery (an idling or distant engine, generator or pump). So at least
   part of the "false alarms" may be machinery noise inside a file labeled
   background, not a model error. Open question for KRAKEN: should a
   stationary engine count as "vessel"?

6. Evaluate the chosen checkpoint on the **test split once**. Never tune
   settings based on test results.

   **Selected model: run 2** (`20261113-005739_lr3e-5_ls0.1`, best epoch 5).

   **Scoring fix (2026-11-13).** Run 1 and 2 scored validation, and the first
   test evaluation scored test, under bfloat16 autocast. That leaves only a
   few hundred distinct scores (test: about 500 for 2,145 windows), 6 test
   windows tied exactly with the threshold, and the CSV's 6-decimal rounding
   moved some of them across it (window metrics and breakdown disagreed by 4
   vessel windows). The exported model runs in float32, so its threshold must
   come from float32 scores anyway. Fix (commit `14aed6d`): `predict` always
   scores in float32; scores are saved with 9 significant digits;
   `evaluate.py rescore-val` re-picks the threshold on float32 validation
   scores (same rule, same checkpoint, no retraining).

   **The test split was therefore evaluated twice**, both on record in the
   run folder: `test_bf16_*` (bfloat16 scoring, threshold 0.923) and `test_*`
   (float32, threshold 0.939). Nothing about the model, threshold rule or
   alert rule was chosen from test results; the second evaluation only fixes
   the scoring. The float32 one is the result.

   **Float32 validation** (`selection_fp32.json`): threshold 0.9387,
   ROC-AUC 0.945, vessel recall 0.926, no-vessel recall 0.829.

   **Test result** (`test_evaluation.json`, `test_breakdown.json`,
   `test_plots.png`):

   | Per 3 s window, at threshold 0.9387 | Test |
   | --- | --- |
   | ROC-AUC | 0.939 |
   | Vessel recall (all / near / medium / far) | 0.808 / 0.848 / 0.786 / 0.778 |
   | All-far-and-weak recall (158 clips) | 0.778 |
   | No-vessel recall | 0.904 |
   | Vessel precision | 0.946 |
   | Balanced accuracy / macro F1 | 0.856 / 0.829 |

   | Buoy-style, alert rule fixed in advance | 2 of 3 | 1 of 1 |
   | --- | --- | --- |
   | False alarms per hour of background (35 min of audio) | 22.3 (13 events) | 48.0 (28) |
   | Vessel passes detected | 44 / 45 | 45 / 45 |

   The one missed pass is a single clip, which can never satisfy 2 of 3.
   False alarms come from three of seven background files (`DATA0032` 29% of
   windows, `DATA0034` 21%, `DATA0033` 9%, `DATA0047` 8%; `DATA0048`,
   `DATA0125`, `DATA0126` none). The background is hand-picked clean audio, so
   a real buoy would see more false alarms: about 22 per hour is too many for
   KRAKEN, and the alert rule for KRAKEN is chosen next, on validation.

   **Alert rules compared on validation (2026-11-13, not test).**
   `evaluate.py rules <run>` scores seven k-of-n rules on run 2's float32
   validation scores at threshold 0.9387. The record is
   `val_alert_rules.json`.

   | Rule | Earliest alert | False alarms per hour (events) | Passes detected | Median / 90th pct. time to alert |
   | --- | --- | --- | --- | --- |
   | 1 of 1 | 3 s | 65.1 (38) | 61 / 61 | 3 s / 3 s |
   | 2 of 3 | 6 s | 27.4 (16) | 60 / 61 | 6 s / 9 s |
   | 3 of 4 | 9 s | 18.9 (11) | 59 / 61 | 9 s / 12 s |
   | 4 of 5 | 12 s | 10.3 (6) | 57 / 61 | 12 s / 15 s |

   Validation has only 35 minutes of background (0.58 h), so these false
   alarm rates rest on 6 to 38 events. The KRAKEN SDD requires a detection
   event within 6 s of the sound reaching the hydrophone (SW-N-01) and an
   operator alert within 10 s (SRD 4.1.5). With 3 s windows that don't
   overlap, 4 of 5 can't fire before 12 s. Overlapping windows (a shorter
   hop) would let a k-of-n rule fire sooner.

   **Decision (2026-11-16): 4 of 5 for KRAKEN.** The project lead reads the
   6 s and 10 s limits as counting from the moment the node decides, not from
   the first sound. The SDD's wording ("within 6 s of the vessel's sound
   reaching the hydrophone") reads the other way, so the team should confirm.
   The rule is a setting in the model package, so changing it needs no
   retraining.
7. Evaluate the way a buoy would run: slide the model over whole recordings
   (the 5-minute background files and each recording's clip sequence) in
   3-second windows, and raise an alert only when several windows in a row
   score above the threshold (for example 2 of 3). Report, besides
   per-window metrics: **false alarms per hour** on background audio,
   **share of vessel passes detected** (per pass, not per clip), and
   recall separately for **near / medium / far** and for all-far-and-weak
   clips.
8. Save the run record, metrics, confusion matrix, plots and checkpoint hash.

### Stage 2 for KRAKEN: motorboat or other (started 2026-11-16)

The KRAKEN SDD has two models: stage 1 (vessel present?, recall >= 70%, SRD
4.1.2) and stage 2 (motorboat or other?, run only while an event is open,
motorboat accuracy >= 70%, SRD 4.1.3). Phase 3 above is stage 1.

**Definition (decided 2026-11-16).** A motorboat is a powered watercraft
under 12 m (about 39 ft) long, driven by an outboard, inboard, sterndrive or
jet engine (gasoline, diesel or electric). Other is any vessel 12 m or longer.
The 12 m line follows COLREGS Rule 33. Boats without engine noise and
non-vessels are out of scope; stage 1 handles those. If an event holds both,
the node reports motorboat.

**Labels.** QiandaoEar22 gives names, not lengths, so `stage2.py` maps names
(`stage2.MAPPING`). It reuses the stage 1 audio caches through an index (no
new decoding). Record: `results/stage2_labels.json`.

- First mapping (version 1): left out every ship whose size the papers don't
  give. Validation and test then had no "other" clips at all, and train had
  189. Most large vessels carry undescribed names (`QianDao`, `GreenCity`,
  `TheEarl`, `TheKnight`, `No7`).
- Current mapping (version 2) follows the dataset's own Task 2 ("is the target
  present?"). A clip is **motorboat** if any named small craft is present
  (`SpeedBoat`, `MotorBoat`, `FishBoat`, `PoliceBoat`, `CivilianBoats`), even
  with large ships in it. It is **other** if all its vessels are large or named
  ships. Named ships count as large craft because the labelers gave small craft
  their own names; the papers don't state their sizes. Clips without small craft
  that contain the UUV or an unnamed source are left out. Every split now has
  both classes. Test has 124 "other" clips, 47 of them with a single vessel.
- Results are reported for all clips and separately for single-vessel clips
  (one vessel in the clip), which are closest to one boat passing a buoy.
- The split is our 30-minute-block split, not the paper's, which appears to be
  per clip and would put neighbouring clips of one pass in train and test.

**Stage 2 run 1 (2026-11-16, single output, validation only).** Run
`20261116-170126_stage2_lr3e-5_ls0.1`, run 2 settings, `--task motorboat`.
Validation balanced accuracy 0.682 overall, 0.878 on single-vessel clips; motorboat
clips with a closer large ship 0.492 (`val_stage2_breakdown.json`). Not test
evaluated: the "motorboat if present" label asks the model to hear a faint small
craft under a loud ship.

**Next (decided 2026-11-16): two outputs.** Stage 2 becomes two independent
yes/no outputs per window, "small craft present?" and "large craft present?",
each with its own threshold chosen on validation, so a clip with both gets
both. Small craft = roughly under 12 m (speedboats, ski/wake boats, fishing
boats, pontoons, jet skis, small patrol boats); large craft = ferries, tour and
passenger boats, work boats, cargo ships. 12 m is a guide for labelling field
recordings, not a hard line. Counting vessels is out of scope (one hydrophone;
C2 fuses the three nodes). Then: event close rule on validation, one test
evaluation (all clips and single-vessel clips), `stage2-v1.0.0` package,
`infer.py` running both stages, GitHub release for the KRAKEN repo.

**Two-output labels (2026-11-16, `stage2.py --task craft`).** Record:
`results/stage2_craft_labels.json` (`CRAFT_MAPPING` version 1, same name lists).
Each output is 1 if a name of its class is present, 0 if every vessel source
has a known name and none is of that class, and **masked** (not graded in the
loss or the metrics) if none is of that class but a `UUV` or `Unknown` source
is present, since that source could be either class. The model still hears
the clip and learns from the other output. Clips where both outputs would be
masked are left out (99 in train, none in validation or test).

| Split | Clips | Small craft yes / no / masked | Large craft yes / no / masked | Single-vessel clips (small / large) |
| --- | --- | --- | --- | --- |
| Train | 7,109 | 4,772 / 2,006 / 331 | 5,422 / 1,329 / 358 | 501 / 476 |
| Validation | 1,439 | 1,093 / 318 / 28 | 1,228 / 111 / 100 | 104 / 100 |
| Test | 1,445 | 1,221 / 124 / 100 | 700 / 406 / 339 | 268 / 47 |

Validation has only 111 "no large craft" clips, so the large-craft threshold
rests on few negatives. Test has only 124 "no small craft" clips (47 of them single-vessel).

**Event close rules compared on validation (2026-11-16, not test).** SDD
Table 2.5 closes an event when p < `t_off` for `m` windows in a row, or at
`max_event_s`. `infer.track_events` implements it (open at 4 of 5 >= `t_on`,
counted since the last close; the closing window is in the event);
`evaluate.py close-rules` scored `t_off` in {0.5, 0.7, 0.8, 0.9, `t_on`} and
`m` 1 to 6 on stage 1's float32 validation scores, `t_on` 0.9387,
`max_event_s` 600 (a cap, not tuned). Record:
`results/runs/20261113-005739_lr3e-5_ls0.1/val_close_rules.json`. All rules
detect 57 of 61 passes (the open rule is the same).

| `t_off` | `m` | Passes split (extra events) | Background false events (per hour) | Event open, min per hour of background | Synthetic close, median / max s | Joins still open after 5 min |
| --- | --- | --- | --- | --- | --- | --- |
| 0.9387 | 1 | 14 (30) | 11 (18.9) | 5.83 | 3 / 6 | 0 |
| 0.9387 | 2 | 3 (6) | 6 (10.3) | 7.63 | 6 / 72 | 0 |
| 0.9387 | 3 | 1 (3) | 5 (8.6) | 9.86 | 9 / 84 | 0 |
| 0.9387 | 4 | 0 (0) | 5 (8.6) | 10.11 | 12 / 87 | 0 |
| 0.9387 | 5 | 0 (0) | 5 (8.6) | 10.37 | 15 / 90 | 0 |
| 0.9 | 3 | 0 (0) | 5 (8.6) | 9.94 | 9 / 87 | 0 |
| 0.9 | 4 | 0 (0) | 5 (8.6) | 10.20 | 12 / 90 | 7 |
| 0.8 | 4 | 0 (0) | 5 (8.6) | 10.54 | 12 / 93 | 7 |
| 0.5 | 4 | 0 (0) | 5 (8.6) | 11.57 | 54 / 111 | 7 |

"Synthetic close" joins each validation pass to a validation background file
and measures from the end of the pass to the end of the closing window; no
recording in the dataset goes from a vessel to background, so this is only a
proxy. A `t_off` below `t_on` does not help here: some background files score
between 0.5 and `t_on`, so a lower `t_off` holds events open on noise (7 joins
never close within the 5-minute file). The long maxima (72 to 117 s) are joins
where the background file itself keeps scoring high.

**Decision (2026-11-16): `t_off` = `t_on` (0.9387), `m` = 4, `max_event_s` =
600.** It is the fastest rule that splits no validation pass and leaves no
synthetic join open. It goes into `stage1-v1.1.0` (same weights).

**Stage 2 run 2 (2026-11-16, two outputs, validation only).** Run
`20261116-182441_stage2_craft_lr3e-5_ls0.1`, code `b6a75e3` (clean), run 1's
settings with `--task craft`. Head `Linear(1024 -> 2)`; loss = mean over
outputs of the class-weighted BCE on unmasked labels; best epoch 11 of 15 by
mean validation ROC-AUC (0.759). Per-output thresholds at the maximum
validation balanced accuracy. Records: `record.json`,
`val_craft_breakdown.json` (95% Wilson intervals in brackets),
`val_event_classification.json`.

| Validation, per 3 s window | Small craft | Large craft |
| --- | --- | --- |
| Threshold | 0.5589 | 0.8102 |
| ROC-AUC | 0.697 | 0.821 |
| All clips: yes / no recall | 0.562 [0.53, 0.59] / 0.770 [0.72, 0.81] | 0.678 [0.65, 0.70] / 0.883 [0.81, 0.93] |
| All clips: balanced accuracy | 0.666 | 0.780 |
| Single-vessel: yes / no recall | 0.894 [0.82, 0.94] / 0.880 [0.80, 0.93] | 0.350 [0.26, 0.45] / 0.923 [0.86, 0.96] |
| Single-vessel: balanced accuracy | 0.887 | 0.637 |

- Small craft is heard well alone (0.882 recall on `small_only` clips) and
  poorly under a large ship (0.485 on `both` clips; 0.421 when a large ship
  is closer than the nearest small craft; 0.294 for far small craft).
  The same pattern as run 1.
- **Single-vessel validation clips come from very few passes**, so the
  Wilson intervals (which treat clips as independent) are too narrow. Per
  pass (`val_event_classification.json`: stage 1 events with the chosen rule,
  stage 2 running mean over each event), validation has 61 passes, 57 with
  an event, and only 4 single-vessel passes: 3 small craft (all 3 right, and
  1 of 1 "no small craft" right) and **1 large ship, missed** (its 100 clips
  are the single-vessel large-craft row above).
- Per pass, all passes: small craft yes 22 of 45, no 8 of 9; large craft yes
  30 of 52, no 4 of 4.

**Test evaluation postponed (decided 2026-11-16).** Run 2 is not final, so
the one-time test evaluation waits for the chosen model; the test split
must not influence the choice.

**PORTIA large craft (decided 2026-11-16).** To give the large-craft output
solo large ships, stage 2 run 3 adds PORTIA (Port of Valencia, Zenodo
21409381 v2, CC BY 4.0; 32 kHz, 3 s windows of 96,000 samples, our input as
is). Fetched with `fetch_portia.py` (MD5-checked; the audio is one 74.7 GB
split zip, so it cannot be fetched in part; Zenodo serves about 0.4 MB/s per
connection, so 7 parts download at once). Code: `portia.py`.

- **PORTIA's own split is not used** (`results/portia_survey.json`): train
  and test share 17 ships, and 17% of test windows start within 60 s of a
  training window. We split by ship instead: each ship is in one split,
  balanced per class.
- **Rule:** single-vessel windows (exactly one AIS vessel) of cargo,
  passenger, tanker or tug within 1 km; at most 200 windows per ship, spread
  evenly over its time on record. Pilot (fast launches of unknown length),
  support and other are left out. Labels: large craft yes, small craft
  masked (craft without AIS can be heard but are not labelled).
- **Selection** (`results/portia_selection.json`, `.csv`):

| Split | Windows | Ships | Cargo | Passenger | Tanker | Tug |
| --- | --- | --- | --- | --- | --- | --- |
| Train | 2,864 | 26 | 723 (12) | 1,134 (8) | 400 (2) | 607 (4) |
| Validation | 808 | 15 | 155 (8) | 253 (5) | 200 (1) | 200 (1) |
| Test | 603 | 16 | 155 (8) | 240 (6) | 8 (1) | 200 (1) |

  (windows, ships in brackets). Tanker and tug rest on one ship each in
  validation and test.
- PORTIA adds no "no large craft" examples; those still come only from
  QiandaoEar22's small-craft clips.
- **Fetch (2026-11-16/17):** Zenodo serves byte ranges, so `portia.py
  fetch-selected` reads the archive's central directory and fetches only the
  4,275 selected WAVs (3.4 GB compressed of 74.7 GB), each checked against its
  CRC-32; it resumes over finished files. All 4,275 verified. One validation
  cargo window is 2 s (64,000 samples), not 3 s, and is left out of the
  cache (listed in the cache meta), so validation has 807 windows.
- **Channel:** 4-channel WAVs, channel 1 silent. One window per ship (57):
  channel 0 clips least (median 0.018% of samples at full scale; 1 window of
  57 over 1%, against 4 on channels 2 and 3), so channel 0 is used
  (`results/portia_channels.json`).
- **Baseline:** run 2 (never trained on PORTIA) at its large-craft threshold
  0.8102 recalls 0.829 [0.80, 0.85] of PORTIA validation windows (807, 15
  ships; 14 ships at 50% or more): tug 0.910, tanker 0.870, cargo 0.786,
  passenger 0.759; within 0.5 km 0.750, 0.5 to 1 km 0.882
  (`val_portia_breakdown.json` in run 2's folder).
- Run 3 (`train.py --task craft_portia`) selects the epoch and thresholds on
  QiandaoEar22 + PORTIA validation together. Results are reported
  separately (`stage2.py craft-breakdown` for QiandaoEar22 rows,
  `portia.py breakdown` for PORTIA rows); `portia.py score-run` scores run 2
  on PORTIA validation for comparison.

**Stage 2 run 3 (2026-11-17, QiandaoEar22 + PORTIA, validation only).** Run
`20261117-021908_stage2_craft_portia_lr3e-5_ls0.1`, code `8aca0e8` (clean),
run 2's settings with `--task craft_portia`; best epoch 13 of 17 by mean
validation ROC-AUC; thresholds small 0.5180, large 0.8364, chosen on
QiandaoEar22 + PORTIA validation together. Records in the run folder:
`val_craft_breakdown.json` (QiandaoEar22 rows), `val_portia_breakdown.json`,
`val_event_classification.json`.

| Validation, each at its own thresholds | Run 2 | Run 3 |
| --- | --- | --- |
| QiandaoEar22 small craft, balanced accuracy (all / single-vessel) | 0.666 / 0.887 | 0.684 / 0.927 |
| Small craft yes, with a large ship in the clip | 0.485 | 0.684 |
| Small craft no (clips with only large craft) | 0.770 | 0.632 |
| QiandaoEar22 large craft, balanced accuracy (all / single-vessel) | 0.780 / 0.637 | 0.722 / 0.633 |
| QiandaoEar22 large craft yes, all clips | 0.678 | 0.606 |
| PORTIA large-craft recall (807 windows, 15 ships) | 0.829 | 0.976 |
| Per pass: small craft yes / no (of 45 / 9) | 22 / 8 | 35 / 4 |
| Per pass: large craft yes / no (of 52 / 4) | 30 / 4 | 26 / 4 |

- Small craft improves, most under a large ship, but more large-only clips
  are called small craft (no recall 0.770 to 0.632).
- Large craft gets worse on QiandaoEar22 and the single solo large-ship
  validation pass is still missed. The PORTIA gain is in-domain (same port
  and hydrophone, other ships) and every PORTIA window is "large craft yes",
  so part of it may be the model recognising PORTIA audio rather than large
  ships; it does not carry over to QiandaoEar22's large craft.
- Each run is one seed; differences of a few points may be run-to-run noise.

**Seed check (2026-11-17, validation only).** Runs 2 and 3 repeated with seed
20261117 (`20261117-024258_stage2_craft_seed2`,
`20261117-030045_stage2_craft_portia_seed2`; the second is marked dirty only
because the first one's results were not yet committed; code `fe1c23b`).
Record: `results/stage2_seed_check.json`.

| Validation (QiandaoEar22 unless PORTIA) | Craft seed 1 (run 2) | Craft seed 2 | + PORTIA seed 1 (run 3) | + PORTIA seed 2 |
| --- | --- | --- | --- | --- |
| Small craft balanced accuracy, all / single-vessel | 0.666 / 0.887 | 0.661 / 0.873 | 0.684 / 0.927 | 0.696 / 0.874 |
| Small craft yes with a large ship | 0.485 | 0.533 | 0.684 | 0.560 |
| Large craft balanced accuracy, all / single-vessel | 0.780 / 0.637 | 0.765 / 0.593 | 0.722 / 0.633 | 0.705 / 0.481 |
| PORTIA large-craft recall | 0.829 | 0.922 | 0.976 | 0.944 |
| Per pass: small yes (of 45) / large yes (of 52) | 22 / 30 | 26 / 37 | 35 / 26 | 28 / 20 |

- Seed-to-seed spread is large (small craft under a large ship 0.684 vs
  0.560 for the same PORTIA settings; PORTIA recall 0.829 vs 0.922 without
  PORTIA), so single-run differences of this size are not evidence.
- Consistent across both seeds: PORTIA raises small-craft balanced accuracy
  a little (+0.02 to +0.03) and lowers QiandaoEar22 large-craft balanced
  accuracy (by 0.06). Without PORTIA, PORTIA's unseen ships are already
  recalled at 0.83 to 0.92.

**Decision (2026-11-17):** run 2 (no PORTIA, seed 20261112) is the stage 2
model; PORTIA is kept for later (v1.1, with negatives from the same
hydrophone) and as a report-only test.

**Stage 2 test evaluation (2026-11-17, once, run 2).** `evaluate.py
craft-test` (code `f6f0e82`; the record is marked dirty because the score
files are written before the environment is recorded). Thresholds and event
rules all fixed on validation. Records in run 2's folder:
`test_craft_evaluation.json`, `test_craft_breakdown.json`,
`test_event_classification.json`, `test_portia_breakdown.json`.

| Test, QiandaoEar22 | Small craft | Large craft |
| --- | --- | --- |
| Per window ROC-AUC (validation) | **0.499** (0.697) | **0.528** (0.821) |
| Per window balanced accuracy, all clips | 0.526 | 0.540 |
| All clips: yes / no recall | 0.706 / 0.347 | 0.316 / 0.764 |
| Single-vessel: yes / no recall | 0.634 (268) / 0.787 (47) | 0.319 (47) / 0.731 (268) |
| Per pass (45 passes, 40 with an event): yes / no right | 26 of 33 / 4 of 6 | 5 of 27 / 7 of 8 |
| Single-vessel passes: yes / no right | 4 of 6 / 4 of 4 | 0 of 4 / 5 of 6 |

PORTIA test (report only, 603 windows, 16 unseen ships): large-craft recall
0.826; PORTIA has no "no large craft" windows, so this does not show the
output separates large from small.

**Result: stage 2 does not generalize to the test split.** Both outputs are
at chance per window (ROC-AUC about 0.50). The scoring path was checked: it
reproduces run 2's saved validation scores (largest difference 5e-10). The
test's large ships (QianDao, KaiYuan, No7) are all in training, so the
failure is across recording sessions, not unseen ships; test also holds two
small-craft names never trained on (MotorBoat, PoliceBoat, 100 clips each).
The model most likely learned session-specific cues (background,
conditions) rather than craft size, and validation, closer to the training
sessions, overstated it. SRD 4.1.3 (motorboat accuracy >= 70%) is not met on
test. No model is re-selected on these results.

**Stage 2 v1.1 search (from 2026-11-17).** Target, decided by the project
lead: SRD 4.1.3 as balanced accuracy of the small-craft (motorboat) answer
per vessel pass, >= 0.70. Candidates are compared by block-grouped
cross-validation (`stage2_cv.py`): QiandaoEar22 train + val clips (test
stays out), 5 folds stratified by small craft, no 30-minute block (`group`)
in two folds: 8,189 windows, 33 blocks, 287 passes (207 with small craft,
80 without; only 28 single-vessel passes). A pass's answer is its mean
probability >= 0.5. Then one disclosed second look at the test split for
the chosen candidate. Records: `results/stage2_cv/<candidate>.json`.

| Candidate | Small craft per pass, BA (single-vessel) | Folds |
| --- | --- | --- |
| `logmel_stats` (64 log-mel bands, mean and std), LR | 0.583 (0.564) | 0.48 to 0.73 |
| `pann_frozen` (pretrained PANN embedding, not fine-tuned), LR | 0.619 (0.727) | 0.59 to 0.69 |
| `demon` (envelope spectra, 3 bands, 0.5 to 400 Hz), LR | 0.633 (0.532) | 0.48 to 0.70 |
| `lofar` (20 Hz to 1 kHz shape and tonality), LR | 0.596 (0.564) | 0.45 to 0.75 |
| `demon+lofar`, LR | **0.662** (0.535) | 0.51 to 0.76 |
| `pann_frozen+demon+lofar`, LR | 0.601 (0.682) | 0.50 to 0.69 |
| `demon+lofar`, gradient boosting | 0.653 (0.682) | 0.54 to 0.79 |
| `demon+lofar`, LR on whole passes (mean features) | 0.591 (0.476) | 0.50 to 0.70 |
| `demon+lofar`, boosting on whole passes | 0.575 (0.591) | 0.49 to 0.66 |

- None reaches 0.70. The best (0.662) is the best of 9 tries, so it is an
  optimistic estimate; folds range widely.
- Errors are mostly on passes without small craft (large ships only):
  43 of 80 right for `demon+lofar` LR; small craft present: 163 of 207.
- Single-vessel results rest on 28 passes and are not reliable.

**More data: HearMyShip (decided 2026-11-17).** QiandaoEar22 alone does not
reach 0.70, so stage 2 adds HearMyShip (https://hearmyship.fer.hr; Shipton et
al., Scientific Data 2025, doi:10.1038/s41597-025-04584-x): single vessel
passes recorded in the Šibenik channel (Adriatic coast of Croatia, salt
water), 2023-08-02 to 2023-09-06 (23 days), 20 s around the closest approach
(29 m or more), 48 kHz mono 24-bit, each with a **measured length**, speed and
type. The hydrophone model was not found (a search snippet of the paper: flat
0.01 to 100 kHz, sensitivity -164.9 dB re 1 V/uPa). License: the project lead
confirmed our non-commercial use is fine. Code: `fetch_hearmyship.py`,
`hearmyship.py`; survey `results/hearmyship_survey.json`.

- Labels by the 12 m rule on measured length: small craft = under 12 m, large
  craft = 12 m or longer. **Sailboats are left out entirely** (192
  recordings; decided by the project lead), leaving 957 recordings: 665 small
  craft (663 motorboats), 292 large (124 yachts, 63 tour boats, 51 ferries,
  50 motorboats of 12 m or more, others).
- Windows: the middle 18 s as six 3 s windows, 48 to 32 kHz with soxr HQ.
  Cross-validation groups by recording day (`stage2_cv.py --data hms`).
- Lake Balaton: the repository is back but returns 503 on several files; 12
  of its 18 recordings are downloaded and verified so far.

**HearMyShip results (2026-11-17; records in `results/stage2_cv/`).** Small
craft balanced accuracy per pass (a pass = one recording):

| Features (LR) | HearMyShip, folds by day | HearMyShip -> QiandaoEar22 | QiandaoEar22 -> HearMyShip | Same, per-site normalised (H->Q / Q->H) |
| --- | --- | --- | --- | --- |
| `pann_frozen+demon+lofar` | **0.895** (folds 0.86 to 0.92) | 0.577 | 0.570 | 0.652 / 0.550 |
| `pann_frozen` | 0.886 | 0.603 | 0.530 | 0.663 / 0.622 |
| `demon+lofar` | 0.836 | 0.535 | 0.514 | 0.627 / 0.496 |
| `demon` | 0.817 | 0.628 | 0.469 | 0.629 / 0.456 |
| `logmel_stats` | 0.835 | 0.582 | 0.487 | 0.586 / 0.524 |

- **Within one site, 70% is reached** on days the classifier never saw (957
  single-vessel passes, 23 days). **Across sites it is not**: trained at one
  site and tested at the other, every candidate is near chance (0.47 to
  0.63); z-scoring each site's features by its own statistics (no labels)
  lifts the best to 0.663. A model trained elsewhere should not be expected
  to reach 70% at the KRAKEN lake.
- **Labelled passes from the same site** (HearMyShip, held-out days,
  per-site normalised, balanced draws, 5 folds x 5 draws):

| Labelled passes | `pann_frozen` | `pann_frozen+demon+lofar` | `pann_frozen` + all of QiandaoEar22 | `pann_frozen+demon+lofar` + QiandaoEar22 |
| --- | --- | --- | --- | --- |
| 10 | 0.757 (0.58 to 0.87) | 0.762 (0.58 to 0.86) | 0.604 | 0.619 |
| 20 | 0.772 | 0.782 (0.72 to 0.85) | 0.607 | 0.641 |
| 40 | 0.813 | 0.821 (0.73 to 0.91) | 0.648 | 0.679 |
| 80 | 0.846 | 0.855 | 0.719 | 0.738 |
| all | 0.886 | 0.894 | 0.876 | 0.873 |

- **One classifier on both datasets** (`stage2_cv.py combined`; folds hold
  out QiandaoEar22 blocks and HearMyShip days; per pass, per site):

| Features (LR) | Output | QiandaoEar22 alone -> combined | HearMyShip alone -> combined |
| --- | --- | --- | --- |
| `pann_frozen+demon+lofar` | small craft | 0.601 -> 0.643 | 0.895 -> 0.868 |
| | large craft | 0.749 -> 0.712 | 0.895 -> 0.854 |
| same, per-site normalised | small craft | 0.601 -> 0.619 | 0.895 -> 0.876 |
| `pann_frozen` | small craft | 0.619 -> 0.629 | 0.886 -> 0.866 |
| `demon+lofar` | small craft | 0.662 -> 0.677 | 0.836 -> 0.764 |

  Combining raises QiandaoEar22 a little and lowers HearMyShip a little;
  QiandaoEar22 stays under 0.70. Both sites are in training, so this does
  not measure a new site.

- **Stage 2 v1.1 (2026-11-17), run `20261117-183359_stage2_v11`** (code
  `b9f67cb`, `stage2_v11.py`): features `pann_frozen+demon+lofar`; per output
  a StandardScaler + LogisticRegression on every labelled window; two weight
  sets: **main** = HearMyShip only (957 passes), **comparison** = HearMyShip
  + QiandaoEar22 train/val (about 1,250 passes). Main chosen before testing.
- **Test look** (QiandaoEar22 test, its second use, disclosed and agreed in
  advance; `test_v11_evaluation.json`, `test_event_classification.json`):

| QiandaoEar22 test | Main | Comparison |
| --- | --- | --- |
| Small craft per window ROC-AUC / BA | 0.503 / 0.506 | 0.540 / 0.506 |
| Small craft per pass BA (yes / no right) | 0.557 (17 of 38 / 4 of 6) | 0.535 (28 of 38 / 2 of 6) |
| Large craft per pass BA | 0.617 | 0.633 |
| Small craft, single-vessel passes | 0.732 (5 of 7 / 3 of 4) | 0.536 |

  Not 0.70: as the cross-site results predicted, and even the comparison
  weights, trained on QiandaoEar22's own train/val sessions, are at chance
  per window on its test sessions. v1.1 ships as experimental; the lake
  passes are the route to 70% (v1.2).

- **Fine-tuning PANN on HearMyShip instead of freezing it** (`stage2_finetune.py`,
  `results/stage2_cv/finetune_hms.json`, run 2 settings, early stopping on
  20% of the training days): by day on HearMyShip, small craft 0.901 (folds
  0.85 to 0.93), large craft 0.894; trained on all of HearMyShip and scored on
  QiandaoEar22 train + val, small craft 0.603, large craft 0.761. About the
  same as the frozen network (0.895 by day; 0.577 to 0.663 cross-site), so
  v1.1 keeps the frozen network: retraining for a site stays a few seconds
  of classifier fitting.
- **Lake Balaton, both packaged stages on AS-1 recordings**
  (`balaton_check.py`, `results/balaton_stage_check.json`; descriptions only,
  no pass times): stage 1 opened no event on 21 minutes of background
  (Zamárdi, Hajógyár marina) but also none on a 9.5-minute catamaran file or
  the public-ship file, and 3 on the 14.4-minute ferry file: on the AS-1 the
  0.9387 threshold may be too strict. Stage 2 (main) called all 16 catamaran
  events small craft. `balaton_spectrograms.py` makes pages for labelling
  pass times by eye; labels go in `data/balaton/` (Audacity label export).
  `all_spectrograms.py` (2026-11-19) does the same for every other
  recording (HearMyShip, PORTIA, QiandaoEar22 subset and full): contact
  sheets of clips grouped by class, Balaton-style row pages for files over
  60 s, with a per-dataset `index.csv` mapping page and tile to file
  (output in `data/spectrograms/`, not committed).

- **Stage 1 cross-site check (2026-11-18; `stage1_cv.py`,
  `results/stage1_cross_site.json`):** detectors trained on QiandaoEar22,
  scored per window on PORTIA (1,600 windows: 800 with no AIS vessel nearby,
  800 with a vessel within 1 km; `results/portia_detection_selection.csv`).
  ROC-AUC: stage 1 network 0.387 (at 0.9387: vessel recall 0.009,
  background 0.998); frozen PANN + LR 0.470; DEMON + LOFAR + LR 0.529; all
  three 0.426; stage 1 score + DEMON + LOFAR (trained on QiandaoEar22 val)
  0.705, but at 0.5 it still finds 0.029 of vessels. The network scores
  0.945 on QiandaoEar22 val (sanity check). No detector transfers to the
  port as trained; adding DEMON/LOFAR to the network's score ranks windows
  better but its threshold does not carry over. PORTIA's labels are AIS-based
  (a busy port: "background" can hold craft without AIS and constant harbour
  noise), so this is a weak test; with Balaton it points the same way: stage
  1 needs its threshold (at least) set at the KRAKEN site.

  About 20 to 40 labelled passes from a site (half small, half large craft)
  reached 0.77 to 0.82 on that site's held-out days; adding other-site data
  made small local sets worse. This is one site and may not carry over
  exactly, but it sizes the lake labelling.

- **Single-vessel training check (2026-11-21; `stage2_cv.py single`,
  `results/stage2_cv/single__*.json`):** does training stage 2 only on
  clips with one vessel help it on one-vessel passes? QiandaoEar22 train +
  val, the same 5 block-grouped folds and held-out windows for both training
  sets; only the training rows differ (all clips, about 6,500 windows per
  fold, vs single-vessel clips, about 950 windows from 21 to 24 passes).
  Per pass balanced accuracy:

| Features (LR) | Output | Trained on | All passes | Single-vessel passes (28) | Multiple-vessel |
| --- | --- | --- | --- | --- | --- |
| `pann_frozen+demon+lofar` | small craft | all clips | 0.601 | 0.682 (17 of 17 / 4 of 11) | 0.594 |
| | | single only | 0.469 | 0.580 (12 of 17 / 5 of 11) | 0.450 |
| | large craft | all clips | 0.749 | 0.570 | 0.805 |
| | | single only | 0.502 | 0.596 | 0.517 |
| `demon+lofar` | small craft | all clips | 0.662 | 0.535 | 0.680 |
| | | single only | 0.436 | 0.505 | 0.420 |
| | large craft | all clips | 0.795 | 0.508 | 0.880 |
| | | single only | 0.440 | 0.521 | 0.442 |

  Single-vessel-only training is worse on every pass count and no better on
  single-vessel passes; per window it ranks single-vessel windows a little
  better (ROC-AUC 0.598 vs 0.529 small, 0.703 vs 0.605 large, frozen PANN
  set), but this does not reach the pass answers. Everything single-vessel
  here rests on 28 passes, so the differences are within noise; the clear
  result is that QiandaoEar22 has too few single-vessel passes to train on.
  Packaged v1.1 (main) is already single-vessel (HearMyShip). Mixed-vessel
  clips stay in training; field passes get a single/multiple tag so both
  can be reported.

- **Lake 11-22 labels and the first stage 1 measurement on AS-1 audio
  (2026-11-23; `field_labels.py`, `field_eval.py`, `results/field/lake11-22/`):**
  stretches reviewed by eye on 5-minute spectrogram pages against the
  Hydrophone Field Log (`segments.csv`; rules agreed with the user: quiet
  audio is no_vessel, a fresh log entry inside a quiet-looking stretch makes
  it uncertain), turned into 3 s windows on the package's grid: 655 vessel
  (32.8 min), 173 no_vessel (8.7 min), 189 uncertain, 286 excluded
  (handling 23:18-23:32 UTC). Vessel windows by closest logged distance:
  near 334, medium 181, far 18, no log entry 122. Every logged boat is small
  craft. Stage 1 v1.1.0 as packaged: per window recall 0.238, false alarm
  rate 0.035, BA 0.602, ROC-AUC 0.592, recall about the same near, medium
  and far; 6 of 11 vessel stretches opened an event; 0.6% of no_vessel
  windows fell in an event. SRD 4.1.2 (recall >= 70%) is not met on the
  KRAKEN hydrophone.

- **Low-frequency check (2026-11-24; `lowfreq_check.py`,
  `results/lowfreq_check.json`; no labels):** the model scales each window
  to -25 dBFS over all frequencies, but its front end keeps only 50 Hz to
  14 kHz, so energy below 50 Hz lowers the level of what the model sees.
  Share of window power below 50 Hz (median): QiandaoEar22 0.0% (clips and
  background), HearMyShip 1.8%, Balaton AS-1 90.8%, our lake 11-22 (AS-1,
  handling chunks 21-33 left out) 95.6%. Almost all of it is below 20 Hz
  (lake 95.3%; DC only 0.03%), so it is infrasound, not DC offset or
  20-50 Hz. In-band level drop at the model: lake median 13.5 dB (p90
  22.5 dB), Balaton 10.4 dB; training data about 0. The lake recordings
  also carry 60 Hz hum (peak 26 dB over 55-65 Hz, median) that training
  data does not (about 3 dB).

- **Stage 1 with a 20 Hz high-pass (2026-11-24; `stage1_hpf_check.py`,
  `results/stage1_hpf_check.json`):** stage1-v1.1.0 unchanged, 4th-order
  Butterworth 20 Hz high-pass, causal, before resampling. QiandaoEar22
  validation: ROC-AUC 0.9451 -> 0.9451, BA 0.877 -> 0.874, so no harm on
  training-like audio. Balaton (file descriptions only, no labels): windows
  above threshold rise on vessel files (catamaran 00002 15% -> 22%, electric
  00013 5% -> 11%), soundscape files stay at 0. Lake 11-22 against the
  reviewed labels (655 vessel / 173 no_vessel windows), unfiltered ->
  filtered: ROC-AUC 0.592 -> 0.807; at 0.9387 recall 0.238 -> 0.350 (near
  0.24 -> 0.38, medium 0.23 -> 0.34), false alarm rate 0.035 -> 0.064;
  events 11 -> 16. Threshold for 70% recall picked on one part of the run
  and tested on the other (before / after the handling break): filtered,
  picked before -> after: recall 0.79, false alarms 0.43; picked after ->
  before: recall 0.60, false alarms 0.00 (unfiltered 0.76 / 0.87 and
  0.59 / 0.15). The high-pass clearly helps and belongs in front of the
  model (and on any retraining audio), but no single threshold carries
  across the two parts of the run: 70% recall at a low false alarm rate is
  not reached on the lake as packaged. Baseline reproduces
  `stage1_scores.csv` (max diff 5e-10).
- **60 Hz hum and stage 1 (2026-11-24; notch check, not kept as a
  script):** on the high-passed lake run, the hum (60-300 Hz lines, +-1 Hz)
  is a median 0.4% of the 50 Hz-14 kHz band in vessel windows and 2.9% in
  no_vessel windows (p90 9.7%). Notching 60, 120, 180, 240, 300 Hz (Q 30)
  changes stage 1 little: ROC-AUC 0.807 -> 0.810, recall at 0.9387 0.350
  -> 0.369, false alarms 0.064 -> 0.058. The hum is not what limits stage 1;
  it is still worth fixing in hardware (stage 2's LOFAR looks for steady
  tones in 20-100 Hz and was not checked).
- **Stage 1 adapted to the lake (2026-11-24; `stage1_lake_adapt.py`,
  `results/stage1_lake_adapt.json`):** all methods high-passed; fitted on
  one part of the lake run, scored on the other (before the break: 295
  vessel / 53 no_vessel windows, 3 vessel stretches; after: 360 / 120, 8
  stretches); 70%-recall threshold picked on the fitting part (for methods
  trained on it, on every 4th 30 s block held out of training).

  | fitted on -> scored on | method | ROC-AUC | recall | false alarms | stretches | false events |
  |---|---|---|---|---|---|---|
  | before -> after | packaged | 0.765 | 0.79 | 0.43 | 8/8 | 4 |
  | | level + packaged | 0.927 | 0.86 | 0.19 | 8/8 | 2 |
  | | fine-tuned | 0.761 | 0.83 | 0.43 | 8/8 | 3 |
  | | fine-tuned + level | 0.896 | 0.86 | 0.27 | 8/8 | 2 |
  | after -> before | packaged | 0.963 | 0.60 | 0.00 | 3/3 | 0 |
  | | level + packaged | 0.972 | 0.44 | 0.00 | 3/3 | 0 |
  | | fine-tuned | 0.979 | 0.60 | 0.00 | 3/3 | 0 |
  | | fine-tuned + level | 0.902 | 0.44 | 0.00 | 3/3 | 0 |

  Level = band level 50 Hz-14 kHz and 1-8 kHz in dB over the 10th
  percentile of the previous 5 minutes (causal), with the packaged logit in
  a logistic regression. Fine-tuning (fixed recipe: all layers, lr 3e-5,
  300 steps of 16, balanced lake / QiandaoEar22 draws) did not help on the
  lake and cost QiandaoEar22 validation ROC-AUC (0.945 -> 0.80 / 0.81):
  about 300 lake windows from one day are too few. Level over background
  helped the harder direction (false alarms 0.43 -> 0.19 at higher recall)
  and kept the easy one's ranking, but its threshold, like the network's,
  does not carry between the parts; and it is partly circular (labels drawn
  from spectrograms, where loud = visible). Every vessel stretch was
  touched by an event in every method once the threshold was set at the
  lake (11/11; 6/11 as packaged without the filter). One recording: none of
  this is a test.
- **stage1-v1.2.0 (2026-11-24; `export_stage1_hp.py`,
  `results/kraken_release/stage1-v1.2.0.json`):** stage1-v1.1.0's network
  unchanged, `input.highpass` added to the contract (order 4, 20 Hz, causal,
  at the recording rate before resampling; `infer.highpass`, streaming with
  carried state, `tests/test_highpass.py`). Stage 1 is now judged **per
  boat pass** (decided 2026-11-25: recall = share of real passes the
  watchstander was alerted to; per-window recall rewards lighting up every 3
  s of a boat, which nobody needs), with false events per hour of quiet and
  alert delay alongside (`pass_metrics.py`; `field_eval.py --version`).
  Threshold t_on = t_off = 0.85 by the per-pass rule with margin: every
  reviewed pass caught, threshold at least 0.05 below the weakest pass's
  highest catching threshold (0.902; per pass 0.902 to 0.979). Two earlier
  builds were deleted unreleased: 0.8291 (70% of vessel windows, the
  per-window rule) and 0.90 (every pass, no margin). Lower thresholds catch
  no more passes but keep events open longer, so passes are increasingly
  "caught" by an event that was already open (at 0.70, 10 of 11) and false
  events rise (0.90: 1, 0.85: 2, 0.70-0.80: 4-5). On the lake run it was
  picked on (so not a test), 0.85: 11/11 passes (6 opened by the boat, 5
  already open), 2 false events in 8.6 minutes of quiet, 24 events, alert
  delay from the first visible sound median 17 s (10 to 21 s); 1.1.0 on the
  same run: 6/11, 0 false events, median 77 s. Checks:
  golden output matches (4.8e-7), the package reproduces the high-passed
  lake scores (5e-7). Needs scipy on the node. Level over background is not
  in the package: it waits for a second lake session to show it holds.
  Release check on QiandaoEar22 validation (`stage1_v12_val_check.py`,
  `results/kraken_release/stage1-v1.2.0_val_check.json`; validation, as
  the test split was used for 1.1.0; it cannot judge the lake threshold,
  only whether 1.2.0 misbehaves on clean audio): 1.1.0 57/61 passes, 5
  false events in 35 min of background (8.6/h), events open 10.1 min per
  hour of background; high-pass at 0.9387 the same (57/61, 5); 1.2.0
  (high-pass, 0.85) 58/61, 6 false events (10.3/h), open 16.8 min/h, median
  alert 12 s in all three. No breakage; the lower threshold costs one more
  false event and longer open events on clean audio.
- **Alert timing on the lake (2026-11-25; `field_eval.py` open-rule table,
  plus a one-off 1 s hop check):** 4 of 5 at hop 3 s needs at least 12 s of
  vessel sound before an event can open, so SRD 4.1.5 (alert <= 10 s)
  cannot hold if counted from first sound. At 0.90: 2 of 3 gives median 12
  s / max 18 s but 4 false events (vs 1); windows every 1 s (3 s long, 3x
  the inference) with 4 of 5 open and 12 s close give median 7 s / max 28 s,
  3 false events in ~9 quiet minutes; 8 of 10 at 1 s gives back 1 false
  event but median 19.5 s. No rule tried alerts within 10 s of first sound
  on every pass: boats are faint when they first show, so the delay is
  mostly the detector's sensitivity, not the rule. Counted from the node's
  decision, the delay is inference (0.02 s per window on a laptop; Pi not
  measured) plus the HaLow link. (Numbers in this entry are at 0.90; at
  0.85 with 4 of 5: median 17 s, max 21 s.) The project is changing SRD
  4.1.5 to "the system shall alert the operator within 15 seconds of a
  vessel being detected by any node", which counts from the node's
  decision.
- **Stage 2 answer from recent windows (2026-11-25; `infer.py --recent`,
  default 5; `tests/test_events.py`):** one stage 1 event can hold several
  boats (it stays open while any vessel is heard), and the old event answer
  (mean over all the event's windows) lets a long small-craft event hide a
  large ship that joins late. The answer is now the mean of the event's last
  5 windows (15 s), updated every window, and the event summary says yes for
  an output if it was yes at any window (plus the share of windows yes and
  the times the answer changed). `--recent 0` gives the old rule. Stage 2
  still cannot count boats (one hydrophone; counting is left to C2 across
  nodes). Shipped in stage1-v1.2.0's infer.py; the stage 2 package is
  unchanged (with 1.2.0 it now sees high-passed audio too).
  Balaton with stage1-v1.2.0 + stage2-v1.1.0 (`balaton_check.py --stage1
  1.2.0`, `results/balaton_stage_check_v1.2.0.json`; descriptions only, no
  labels): 30 events. The ferry file's two events were small craft by the
  whole-event mean and now also say large (large yes in 48% and 71% of
  their windows). But "yes at any window" is trigger-happy: large craft is
  flagged in 21 of the 30 events (whole-event mean: 3), including the 10 hp outboard (large
  yes in 10% of windows) and the electric motors (29-60%). Stage 2 is
  experimental (near chance across sites); the event summary will need a
  hold rule (e.g. yes for a minimum share of windows or several answers in a
  row), set once stage 2 is retrained and labelled lake passes exist.

### Phase 4: FedAvg (IID and non-IID)

Simulate 3 stations on one GPU, one after another; no separate machines.

1. Split the **same training split** from Phase 2 among 3 clients: once at
   random (IID) and once skewed, for example by recording time or vessel type
   (non-IID). Save both partition manifests.
2. Each round: every client starts from the same global weights, trains
   locally for a few epochs, and sends back its weights. The server averages
   them **weighted by each client's number of training clips** (FedAvg).
3. Evaluate the global model on the fixed validation set every round; test once
   at the end, like Phase 3.
4. Keep the starting weights, preprocessing, test set and total compute
   comparable with Phase 3. Record rounds, local epochs, optimizer, wall time
   and estimated bytes sent.

### Phase 5: web app integration

Export measured metrics as JSON following the `CalcEnvelope` conventions
(`mode: "measured"`), and show training curves and client data summaries on
the acoustics page. Only show results for experiments that were actually run.

### Phase 6: KRAKEN reuse (runs right after Phase 3)

Package the model and preprocessing with a documented input/output contract.
KRAKEN records with an Aquarian AS-1 at 48 kHz, 24-bit (channel layout to
confirm from a test recording); input is resampled to 32 kHz with `soxr` like
the training data. Steps:

**Done 2026-11-16: stage 1 package v1.0.0** (`kraken_package/stage1-v1.0.0/`,
ignored by Git; ship it as a release). Made by
`export.py results/runs/20261113-005739_lr3e-5_ls0.1 --version 1.0.0 --k 4 --n 5`,
record `export_stage1_v1.0.0.json` in the run folder.

- Holds `detector.onnx` (waveform at 32 kHz in, probability out; ONNX
  metadata holds version and input sample rate, as the SDD asks),
  `detector_state_dict.pt`, `contract.json` (threshold 0.9387, alert rule 4 of
  5), synthetic golden input/output, `infer.py` and `SHA256SUMS`.
- Parity: ONNX Runtime matches PyTorch within 4.8e-7 on the golden input. On
  all 2,139 validation windows, it differs from the GPU float32 scores by at
  most 0.0015, and 1 window changes side of the threshold
  (`export_stage1_v1.0.0_val_parity.json`). The CPU numbers are the deployed
  ones.
- Laptop CPU (not a Pi): median 0.020 s per 3 s window on 1 thread. The Pi 4
  benchmark is still to do; the SDD limit is 2 s per window (SW-N-02).
- `infer.py <wav> --start-utc <UTC>` scores a recording offline into a CSV
  (per window: time, score, above, alert, event). It needs only numpy,
  soundfile, soxr and onnxruntime.
- Exported with the TorchScript-based exporter (`dynamo=False`), which PyTorch
  marks deprecated; it is pinned in `requirements.txt` with this PyTorch.

**Done 2026-11-17: stage 1 v1.1.0 and stage 2 v1.0.0 (experimental).**

- `stage1-v1.1.0`: same weights, plus the close rule (`t_off` 0.9387,
  `m` 4, 600 s): `export.py results/runs/20261113-005739_lr3e-5_ls0.1
  --version 1.1.0 --k 4 --n 5 --t-off 0.938748836517334 --m 4 --max-event-s
  600`. Validation parity as v1.0.0 (max difference 0.0015, 1 window of 2,139
  changes side).
- `stage2-v1.0.0`: run 2, `--experimental`: the contract carries status
  "experimental", a do-not-use warning and the failed test result copied from
  the records. Validation parity: max difference 0.0041; 1 window of 1,439
  changes side per output.
- Laptop CPU, 1 thread, median per window: stage 1 0.035 s, stage 2 0.032 s
  (export records; not a Pi).
- Pipeline check (`results/kraken_two_stage_check.json`): the packaged
  `infer.py` runs both stages on a 48 kHz recording built from a validation
  background file and pass; plumbing only.
- Release bundle: `kraken_package/release/` (zips, ignored by Git), notes and
  SHA-256 in `results/kraken_release/`. Target: private repository
  `engr-team-kraken/kraken`, stage 2 as a pre-release.

**Done 2026-11-17: stage 2 v1.1.0 (experimental).** `export.py
results/runs/20261117-183359_stage2_v11 --version 1.1.0`: `embedding.onnx`
(frozen PANN, waveform -> 1,024 values), `craft_features.py` (DEMON + LOFAR,
the training code itself), `classifier.json` (main = HearMyShip, comparison
= HearMyShip + QiandaoEar22), contract with status experimental and the test
result. Checks: ONNX embedding within 0.00014 of PyTorch on the golden
input; packaged pipeline vs training on 600 real windows each of
HearMyShip and QiandaoEar22 val: within 0.023, main changes no decision at
0.5 (`export_stage2_v1.1.0_parity.json`). Laptop CPU, 1 thread: embedding
median 0.052 s per window. The `infer.py` in the stage 1 v1.1.0 package
predates this kind; use the one in the stage 2 v1.1.0 package
(`results/kraken_two_stage_check_v11.json`). Retraining for a site = a new
`classifier.json`.

Original plan:

1. `export.py` writes `kraken_package/v<N>/`: PyTorch state_dict and ONNX
   weights (outputs checked to match), `contract.json` (input format, channel
   used, resampler, window and hop, threshold, alert rule, source run ID),
   SHA-256 of every file, and a golden input/output test vector.
2. `infer.py <wav>` scores a recording offline and writes per-window scores
   and alerts to CSV (seconds from file start, optional UTC start time to line
   up with the field log).
3. Stretch: speed benchmark with ONNX Runtime on the Raspberry Pi 4B.

The AS-1 is a different hydrophone from the training data's DigitalHyd SR-1,
so no performance is claimed until the lake recordings are evaluated.

## Data source

**Source.** The OneDrive of Xiaoyang Du (UCAS account `duxiaoyang22`), first
author of the dataset paper (Shanghai Acoustics Laboratory, CAS): folder
`QiandaoEar22`, last modified 2024-03-20. The official repository,
https://github.com/xiaoyangdu22/QiandaoEar22, names this OneDrive as the
download, so it is the **official distribution** (checked 2026-11-04). Downloaded
2026-10-30 to 2026-11-03 as 17 zips into `data/archives/` (gitignored); names,
sizes and SHA-256 hashes are in `results/audit/archives.csv`. OneDrive could
not zip `SpeedBoat/other` in one piece, so it came in 9 parts
(`Speedboat_Other_1…9.zip`, overlapping by 177 identical files).

| OneDrive folder | Files | Distinct content not in an earlier folder |
| --- | --- | --- |
| `KaiYuan数据集/other`, `/target` | 4,000 + 1,947 | 3,988 + 1,947 |
| `SpeedBoat数据集/other`, `/target` | 6,262 + 6,927 | 2,126 + 2,526 |
| `UUV数据集/other`, `/target` | 2,000 + 902 | 0 + 0 |
| `noise_target数据集/noise/DATA0001`, `/DATA0002` | 30 + 20 | 50 |
| `noise_target数据集/target` | 4,250 | 0 |

**What the folders are** (from the paper: Du & Hong, "QiandaoEar22: A high
quality noise dataset for identifying specific ship from multiple underwater
acoustic targets using ship-radiated noise", arXiv:2406.04354, 2024). Each
folder is one of the authors' experiments. `noise_target` is Task 1 (ship vs.
background, our task): "the first 5000 ship noise recordings" plus "the
initial 30 recordings from DATA0001 and 20 recordings from DATA0002"; the
other ~18 h of background described in the paper were not published.
`SpeedBoat`, `KaiYuan` and `UUV` are Task 2 (one vessel vs. the rest); their
target counts match the paper's Table 5 exactly. The paper's SpeedBoat
training set has 2,578 "other" clips, exactly the number of "副本" copies, so
the copies are the authors' own duplication of that class. The paper counts
143 "recordings" by consistent labels, not by file timestamp, which explains
our 130. It does not define `ArtificialSignals`, `Unknown` or `KaiYan`.
Local copies of the paper and documentation are in `training/references/`
(gitignored).

**Development sample.** 27 WAV files (330 MB) from the same OneDrive in
`data/qiandaoear22/`, used by the spectrogram explorer and quick tests. All 27
are also in the full download. Inspected 2026-10-30:

| Folder | Files | Format | Notes |
| --- | --- | --- | --- |
| `speedboat_target` | 10 | 52,734 Hz, mono, 32-bit, 3.0 s | One clip each from 10 timestamps |
| `speedboat_other` | 10 | 52,734 Hz, mono, 32-bit, 3.0 s | 6 are named "… - 副本" ("copy"). Their originals are not in this sample, but the audit found them in other folders of the full download |
| `noise/data0001`, `noise/data0002` | 7 | 52,734 Hz, mono, 24-bit, 300.9 s | Full 5-minute recordings, not 3-second records |

**How this differs from the official documentation** (`QiandaoEar22_documentations.pdf`):

- The documentation says 16-bit samples; these files are 32-bit (ship clips)
  and 24-bit (noise).
- The documentation describes background noise as 25,900 three-second records
  (21 h 58 min); the OneDrive holds 50 five-minute files (4.2 h).
- The documentation's file-name example includes a `DATA0008` field that the
  ship clip names do not have.
- The documentation describes about 209 archives of roughly 100 MB; the
  OneDrive has folders of WAV files that overlap heavily (see the table).

**Open:** find the license. Neither the documentation, the paper nor the
GitHub repository states one. Until it is known, commit only metadata (names,
formats, hashes, splits), never audio, excerpts or the PDFs.

**Hydrophone facts that affect modeling** (from the documentation):
DigitalHyd SR-1, 52,734 Hz, usable band **1–25.8 kHz**. Below 1 kHz the
response is outside the specified band, so low-frequency levels are not
calibrated. Resampling to 32 kHz also discards 16–25.8 kHz.

## Known issues to fix

- Phase 3 (2026-11-12): the first overfit run took about 20 minutes although
  each epoch takes under a second; three reruns took 33 s or less. Cause not
  found (one-time GPU setup or antivirus scanning the 4 GB cache file are
  guesses). Watch epoch times in the first full training run. That first
  run's record and a 3-epoch timing probe were deleted by mistake before
  being committed; both runs were repeated on committed code.

- ~~`clips.py` skips every "副本" file as a duplicate.~~ Fixed 2026-11-03
  (commit `8ce184b`): a copy is skipped only when byte-identical to its
  original in the same folder, and keeps its recording timestamp. In the full
  dataset every copy is a duplicate of a clip in another folder; the audit
  removes those by hash across folders.
- `backend/tests/test_language_models_paper_facts.py` (not acoustics) fails on
  Windows: it reads a JSON file without `encoding="utf-8"`. Tell the owner of
  that module.

## Run records (required for every training run)

Every run gets a unique run ID and a machine-readable record (YAML or JSON) in
`results/runs/<run_id>/`. Start from `envinfo.collect_env()` and add:

- **Who/why:** date and time, operator, experiment name, goal.
- **Code:** Git branch, commit SHA, dirty or clean.
- **Machine:** OS, Python and package versions, PyTorch, CUDA runtime and
  driver, GPU name and VRAM.
- **Data:** dataset source URL, version, license, archive hashes; label rule;
  class counts; split manifest path and hash; grouping rule; split sizes; seeds;
  IID/non-IID scheme and client counts.
- **Preprocessing:** decoding, channel handling, original and target sample
  rate, resampler, clip length, normalization, augmentation (training only).
- **Model:** implementation source and version, checkpoint URL, license and
  hash, number of outputs, frozen layers, head definition.
- **Training:** loss, optimizer, learning rate and schedule, batch size,
  epochs, early stopping, class weights, mixed precision, gradient clipping.
- **FL only:** rounds, local epochs, client participation, aggregation weights,
  optimizer resets, client sample counts, estimated bytes transferred.
- **Results:** per-epoch or per-round training and validation metrics;
  confusion matrix; per-class precision, recall and F1; macro F1; accuracy;
  training time; peak VRAM.
- **Selection:** the rule for picking the best checkpoint, its path and hash,
  and the single test evaluation.
- **Problems:** errors, deviations, anything unexpected.
- **Reproduce:** the exact commands.

Never edit a result file by hand, and never report a number that is not in a
saved record. Raw audio, `.venv/` and weight files stay out of Git.
