## KRAKEN stage 2 model v1.0.0: EXPERIMENTAL, failed its test

> **Do not use for operator decisions.** This model failed its one-time test
> evaluation. It is released so the two-stage pipeline can be exercised and
> its outputs compared with field logs, which will be the evaluation for the
> next version.

Two independent yes/no outputs per 3 s window, run only while a stage 1
event is open: **small craft present?** (powered craft roughly under 12 m)
and **large craft present?** Both can be yes.

**Asset:** `kraken-stage2-v1.0.0.zip` (SHA-256 in the asset list below and in
`SHA256SUMS` inside the zip). Needs the stage 1 v1.1.0 package (same input).

### Use
```
python infer.py <recording.wav> --package <stage1-v1.1.0 folder> --stage2 <stage2-v1.0.0 folder> --start-utc <UTC>
```
For each event, each output's classification is the mean of its
probabilities over the event's windows so far, compared with that output's
threshold (small craft 0.5589, large craft 0.8102). The CSV has per-window
scores and running means; the printed summary lists each event's final
classification.

### Test result (QiandaoEar22 test; also in `contract.json`)
| | Small craft | Large craft |
| --- | --- | --- |
| Per window ROC-AUC (validation) | 0.499 (0.697) | 0.528 (0.821) |
| Per window balanced accuracy | 0.526 | 0.540 |
| Per pass: right when present / when absent | 26 of 33 / 4 of 6 | 5 of 27 / 7 of 8 |

Both outputs are at chance per window: the model does not generalize to new
recording sessions. **SRD 4.1.3 (motorboat accuracy >= 70%) is not met.** The
model calls most windows "small craft", so its per-pass small-craft hit rate
looks better than it is.

### Limits
- Labels come from QiandaoEar22 vessel names, not measured lengths.
- Not tested on the Aquarian AS-1.
- Trained on QiandaoEar22, whose license is not stated; keep this release
  inside the team.

### Next version
DEMON-based propeller and shaft-rate features (which should not depend on
the recording session) are to be checked first, then tested on the
lake recordings labelled from the field log.

Training records: `training/acoustics` in the Federated-Learning-Project
repository, run `20261116-182441_stage2_craft_lr3e-5_ls0.1`
(`test_craft_evaluation.json`).
