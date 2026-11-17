## KRAKEN stage 1 model v1.1.0: vessel present?

Same weights as v1.0.0, plus the event close rule (SDD Table 2.5). Decides
whether a vessel is present in each 3 s window of hydrophone audio, and opens
and closes detection events.

**Asset:** `kraken-stage1-v1.1.0.zip` (SHA-256 in the asset list below and in
`SHA256SUMS` inside the zip).

### What is in the zip
- `detector.onnx`: waveform at 32 kHz, shape (batch, 96000), in;
  probability of a vessel, shape (batch,), out. The ONNX metadata holds the
  version and input sample rate.
- `contract.json`: input format, resampler, window, threshold, alert and
  close rules, evidence records.
- `infer.py`: offline scorer (numpy, soundfile, soxr, onnxruntime). It runs
  stage 2 too when given `--stage2 <folder>`.
- `golden_input.npy` / `golden_output.npy`: ONNX Runtime must match within
  1e-4. `detector_state_dict.pt` holds the same weights for PyTorch.

### Settings (in `contract.json`)
| Setting | Value |
| --- | --- |
| Input | channel 0, any rate, resampled to 32 kHz with soxr HQ; 3 s windows, hop 3 s |
| Threshold `t_on` | 0.9387 (maximum balanced accuracy on validation) |
| Open an event | at least 4 of the last 5 windows >= `t_on` |
| Close an event | 4 windows in a row < `t_off` = 0.9387, or after 600 s |

### Results (QiandaoEar22, DigitalHyd SR-1 hydrophone)
- **Test, per 3 s window:** ROC-AUC 0.939, vessel recall 0.808, no-vessel
  recall 0.904, vessel precision 0.946.
- **Validation, open rule 4 of 5:** 57 of 61 vessel passes detected; median
  time to alert 12 s from the first labelled clip; 10.3 false alarms per hour
  of clean background (6 events in 35 minutes).
- **Validation, close rule:** no pass split into two events; median close
  12 s after a pass ends (a synthetic join of pass and background).
- **Speed:** laptop CPU, 1 thread, median 0.035 s per window (not yet
  measured on the Raspberry Pi 4; the SDD limit is 2 s).
- ONNX and PyTorch agree within 0.0015 on all 2,139 validation windows.

### Limits
- **Not yet tested on the Aquarian AS-1.** All results are on a different
  hydrophone and lake; the 11/22 recordings are the first test.
- Background files are hand-picked clean audio, so false alarms per hour on a
  real buoy will be higher.
- With 3 s windows and 4 of 5, the earliest alert is 12 s after the sound
  starts. SW-N-01 (6 s) and SRD 4.1.5 (10 s) are read here as counting from
  the node's decision; please confirm that reading.
- Trained on QiandaoEar22, whose license is not stated; keep this release
  inside the team.

Training records: `training/acoustics` in the Federated-Learning-Project
repository, run `20261113-005739_lr3e-5_ls0.1`.
