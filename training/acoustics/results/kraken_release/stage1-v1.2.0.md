## KRAKEN stage 1 model v1.2.0: vessel present? (AS-1 high-pass, lake threshold)

**Use this version with the Aquarian AS-1.** Same network as v1.1.0, with two changes found on our
Saguaro Lake recording (2026-11-22):

1. **A 20 Hz high-pass in front of the model.** About 95% of the power in AS-1 audio is infrasound
   below 20 Hz (waves, flow, cable strum). The model scales each window by its total loudness but
   only listens from 50 Hz up, so the infrasound pushed the useful sound about 13 dB down. The
   training data has none of it.
2. **Threshold 0.85** (was 0.9387), set on the lake recording.

Pre-release: the threshold was picked on our only lake recording, so it is not yet tested on new
audio. The next lake session is the test.

**Asset:** `kraken-stage1-v1.2.0.zip` (SHA-256
`f7ade004701bc3a494e34727a520c7a3ee468ef2d9c3fe3e064f78de5568fcbc`; per-file hashes in
`SHA256SUMS` inside the zip).

### What changed for the node
- **High-pass filter:** `contract.json` → `input.highpass`: Butterworth, order 4, 20 Hz, causal.
  Run it on the raw stream **at the recording rate (48 kHz), before resampling**, keeping the filter
  state from block to block. `infer.highpass(x, sr, spec, zi=state, return_state=True)` does exactly
  this; block-by-block output equals filtering the whole recording at once.
- **New dependency: scipy** (for the filter). Otherwise numpy, soundfile, soxr, onnxruntime as before.
- **Threshold:** `t_on` = `t_off` = 0.85. The open rule (4 of last 5) and close rule (4 below, or
  600 s) are unchanged.
- **Stage 2 answer** (when `infer.py` runs with `--stage2`): small / large craft is now the mean of
  the event's **last 5 windows (15 s)**, updated every window, instead of the mean over the whole
  event. A large ship that joins a long small-craft event now shows up. The event summary says yes if
  the answer was yes at any window, with the times it changed. `--recent 0` gives the old rule.
  Stage 2 itself is still experimental (stage2-v1.1.0).
- `detector.onnx` is byte-identical to v1.1.0, so its internal metadata still says 1.1.0;
  `contract.json` says 1.2.0 and notes this.

### What is in the zip
`detector.onnx` (waveform at 32 kHz, (batch, 96000) in; vessel probability, (batch,) out),
`contract.json`, `infer.py` (offline scorer, also runs stage 2), `golden_input.npy` /
`golden_output.npy` (ONNX Runtime must match within 1e-4), `detector_state_dict.pt` (same weights
for PyTorch).

### Results
Stage 1 is now judged **per boat pass**: did the operator get an alert for each real pass, plus false
events per hour of quiet and the alert delay.

**Saguaro Lake, 2026-11-22, AS-1 (65 min, 11 reviewed boat passes, all small craft).** The threshold
was picked on this recording, so these are not test results:

| | Passes caught | False events (8.6 min of quiet) | Delay, first sound → node decision |
|---|---|---|---|
| v1.1.0 | 6/11 | 0 | median 77 s |
| **v1.2.0** | **11/11** | 2 | median 17 s (10–21 s) |

Every pass was still caught up to a threshold of 0.902, so 0.85 leaves 0.05 of margin.

**QiandaoEar22 validation (clean, training-like audio), to check nothing broke:** 58/61 passes
(v1.1.0: 57/61), 6 false events in 35 min of background (v1.1.0: 5), median alert 12 s. The filter
alone changes nothing there. The lower threshold costs about one more false event and longer-open
events on clean audio.

**Speed:** unchanged network; laptop CPU 0.02–0.035 s per 3 s window. Not yet measured on the
Raspberry Pi 4 (SDD limit 2 s).

### Limits
- **One lake recording.** The threshold and all lake numbers come from it. 8.6 minutes of quiet is
  too little to know the false-alarm rate. The next session should include controlled single-boat
  passes with gaps of 2+ minutes and 30–60 minutes with no boats.
- **Detection delay:** the 4-of-5 rule needs at least 12 s of boat sound; median 17 s on the lake.
  Alert timing (SRD 4.1.5, being reworded to "within 15 s of a vessel being detected by any node")
  counts from the node's decision and is easily met.
- **One event can hold several boats.** An event stays open while any vessel is heard, so a boat
  arriving during an open event extends it and does not raise a new alert. Counting boats is left
  to C2 across the nodes.
- 60 Hz mains hum is present in our AS-1 chain; it barely affects stage 1 (ROC-AUC 0.807 vs 0.810
  with it notched out) but should be fixed in hardware.
- Trained on QiandaoEar22, whose license is not stated; keep this release inside the team.

Training records: `training/acoustics` in the Federated-Learning-Project repository
(`export_stage1_hp.py`, `results/kraken_release/stage1-v1.2.0.json`, `stage1-v1.2.0_val_check.json`,
TRAINING.md "stage1-v1.2.0").
