## KRAKEN stage 2 model v1.1.0: EXPERIMENTAL, does not reach 70% at a new site yet

> **Do not use for operator decisions.** This version is built to be
> **retrained from labelled passes at the KRAKEN site** (v1.2). At a site it
> was not trained on, it does not reach the SRD 4.1.3 target.

Replaces v1.0.0 (which was at chance on its test). Two yes/no outputs per
3 s window inside an open stage 1 event: **small craft present?**
(motorboats, under 12 m) and **large craft present?** (12 m or longer).

**Asset:** `kraken-stage2-v1.1.0.zip` (SHA-256 in the asset list and in
`SHA256SUMS` inside the zip). Needs the stage 1 v1.1.0 package.

### How it works
1. `embedding.onnx`: the AudioSet-pretrained PANN network, **not fine-tuned**,
   turns each window into 1,024 values.
2. `craft_features.py`: DEMON (propeller and shaft rates from the envelope
   spectrum) and LOFAR (low-frequency tonal shape): 126 more values. Needs
   numpy and scipy.
3. `classifier.json`: a standardized logistic regression per output. Two
   weight sets with the same features:
   - **main** (the answer): trained on HearMyShip, 957 single-vessel passes
     with measured lengths (Šibenik channel, Croatia; sailboats left out);
   - **comparison** (logged only): HearMyShip + QiandaoEar22.
4. An event's answer: the mean probability over its windows >= 0.5.

Retraining for a new site means replacing `classifier.json`; the rest stays.

### Use the infer.py in THIS package
```
python infer.py <recording.wav> --package <stage1-v1.1.0 folder> --stage2 . --start-utc <UTC>
```
The `infer.py` inside the stage 1 v1.1.0 package predates this stage 2 kind
and fails on it. The CSV and summary have `small_craft` / `large_craft`
(main) and `small_craft_comparison` / `large_craft_comparison`.

### Results (small craft = motorboat, balanced accuracy per vessel pass)
| Evaluation | Main | Comparison |
| --- | --- | --- |
| HearMyShip, days not trained on (cross-validation) | 0.895 | n/a |
| QiandaoEar22 test (another site; second, disclosed use of that split) | 0.557 | 0.535 |
| QiandaoEar22 test, per window ROC-AUC | 0.503 | 0.540 |

- **Works at a site it was trained on; not yet at a new one.** Trained at one
  site and tested at another, every candidate we tried was 0.47 to 0.66.
- At HearMyShip, **20 to 40 labelled passes from the site** (half small,
  half large craft) reached 0.77 to 0.82 on that site's other days. That is
  the plan for the lake recordings.
- Large craft trained on HearMyShip scored 0.735 per pass on QiandaoEar22
  (cross-site); on QiandaoEar22 test, 0.617 (main).

### Checks
- ONNX embedding vs PyTorch: within 0.00014 on the golden input.
- Packaged pipeline vs training, 600 real windows each from HearMyShip and
  QiandaoEar22 validation: probabilities within 0.023; main changes no
  decision at 0.5, comparison changes 1 window in each set.
- Laptop CPU, 1 thread: embedding median 0.052 s per window (not yet on the
  Pi; the DEMON/LOFAR step adds more; SDD limit 2 s per window).

### Limits
- Not tested on the Aquarian AS-1 or in fresh water.
- QiandaoEar22's license is not stated; HearMyShip is used with the project
  lead's approval for non-commercial work. Keep this release inside the team.

Training records: `training/acoustics` in the Federated-Learning-Project
repository, run `20261117-183359_stage2_v11` (`test_v11_evaluation.json`,
`results/stage2_cv/`).
