"""Tests for export.py and infer.py: windows, alert rule, ONNX parity, and an end-to-end package run."""
import csv
import json

import numpy as np
import pytest
import soundfile as sf
import torch

import evaluate
import export
import infer


# --- infer.py building blocks -------------------------------------------------------

def test_windows_are_full_non_overlapping_and_drop_the_tail():
    x = np.arange(10, dtype=np.float32)
    w = infer.windows(x, size=4, hop=4)
    assert w.tolist() == [[0, 1, 2, 3], [4, 5, 6, 7]]


def test_windows_with_a_shorter_hop_overlap():
    w = infer.windows(np.arange(8, dtype=np.float32), size=4, hop=2)
    assert w[:, 0].tolist() == [0, 2, 4]


def test_alert_rule_matches_the_one_used_in_evaluation():
    rng = np.random.default_rng(0)
    above = rng.random(200) > 0.4
    np.testing.assert_array_equal(infer.alerts_k_of_n(above, 4, 5), evaluate.alerts_k_of_n(above, 4, 5))


def test_events_number_each_run_of_alerts():
    alerts = np.array([0, 1, 1, 0, 0, 1, 0], bool)
    assert infer.event_ids(alerts).tolist() == [0, 1, 1, 0, 0, 2, 0]


# --- export.py -------------------------------------------------------------------------

def test_golden_input_is_deterministic_and_window_shaped():
    a, b = export.golden_input(), export.golden_input()
    np.testing.assert_array_equal(a, b)
    assert a.dtype == np.float32 and a.shape[1] == 96000 and a.shape[0] >= 3


def test_probability_wrapper_is_sigmoid_of_logits():
    class Tiny(torch.nn.Module):
        def forward(self, x):
            return x.mean(dim=1) * 100
    x = torch.randn(3, 16)
    torch.testing.assert_close(export.Probability(Tiny())(x), torch.sigmoid(Tiny()(x)))


class _Tiny(torch.nn.Module):
    """Stands in for VesselDetector: (batch, samples) -> logit (batch,)."""
    def forward(self, x):
        return x[:, :1000].mean(dim=1) * 50


def _package(tmp_path, k=2, n=3, threshold=0.5):
    out = tmp_path / "pkg"
    export.write_package(_Tiny(), out, run_id="unit", checkpoint_sha256="0" * 64, threshold=threshold,
                         k=k, n=n, window_samples=1000, version="0.0.1")
    return out


def test_package_has_contract_hashes_and_matching_golden_output(tmp_path):
    out = _package(tmp_path)
    contract = json.loads((out / "contract.json").read_text(encoding="utf-8"))
    assert contract["alert_rule"] == {"k": 2, "n": 3, "rule": "alert when at least k of the last n windows "
                                                               "score at or above the threshold"}
    assert contract["parity"]["max_abs_diff"] <= contract["golden"]["tolerance"]
    sums = dict(line.split()[::-1] for line in (out / "SHA256SUMS").read_text().splitlines())
    assert sums["detector.onnx"] == export.sha256_file(out / "detector.onnx")
    assert "contract.json" in sums and "infer.py" in sums
    import onnx
    meta = {p.key: p.value for p in onnx.load(str(out / "detector.onnx")).metadata_props}
    assert meta["input_sample_rate"] == "32000" and meta["version"] == "0.0.1"


def test_infer_scores_a_wav_end_to_end(tmp_path):
    out = _package(tmp_path, threshold=0.9)  # a silent window scores sigmoid(0) = 0.5
    sr = 48000
    loud = np.full(int(sr * 1000 / 32000), 0.5, np.float32)   # one model window at 48 kHz
    quiet = np.zeros_like(loud)
    audio = np.concatenate([quiet, loud, loud, quiet, loud, loud, loud])
    wav = tmp_path / "rec.wav"
    sf.write(wav, np.stack([audio, audio * 0], axis=1), sr, subtype="FLOAT")  # 2 channels, use 0
    csv_path = tmp_path / "scores.csv"
    summary = infer.run(out, wav, csv_path, start_utc="2026-11-22T17:00:00Z")
    rows = list(csv.DictReader(open(csv_path, encoding="utf-8")))
    assert len(rows) == 7
    assert [r["above"] for r in rows] == ["0", "1", "1", "0", "1", "1", "1"]
    assert [r["event"] for r in rows] == ["0", "0", "1", "1", "1", "1", "1"]  # 2 of 3
    assert rows[1]["start_utc"] == "2026-11-22T17:00:00.031Z"  # 1000 samples at 32 kHz = 31.25 ms
    assert summary["events"] == 1 and summary["windows"] == 7


def test_infer_refuses_a_tampered_model(tmp_path):
    out = _package(tmp_path)
    with open(out / "detector.onnx", "ab") as f:
        f.write(b"x")
    with pytest.raises(ValueError, match="SHA-256"):
        infer.load(out)


# --- stage 1 with the close rule, stage 2 package, and infer.py running both -----------------

CLOSE = {"t_off": 0.9, "m": 1, "max_event_s": 600.0}


def _stage1_with_close(tmp_path, close=CLOSE):
    out = tmp_path / "s1"
    export.write_package(_Tiny(), out, run_id="unit", checkpoint_sha256="0" * 64, threshold=0.9,
                         k=2, n=3, window_samples=1000, version="0.0.2", event_close=close)
    return out


class _Tiny2(torch.nn.Module):
    """Stands in for VesselDetector(outputs=2): loud windows -> small craft yes, large craft no."""
    def forward(self, x):
        z = x[:, :1000].mean(dim=1) * 50
        return torch.stack([z, -z], dim=1)


def _stage2(tmp_path):
    out = tmp_path / "s2"
    export.write_stage2_package(_Tiny2(), out, run_id="unit2", checkpoint_sha256="1" * 64,
                                thresholds={"small_craft": 0.5, "large_craft": 0.5}, version="0.0.1",
                                window_samples=1000)
    return out


def _wav(tmp_path, pattern):
    sr = 48000
    loud = np.full(int(sr * 1000 / 32000), 0.5, np.float32)
    audio = np.concatenate([loud if c == "L" else np.zeros_like(loud) for c in pattern])
    wav = tmp_path / "rec.wav"
    sf.write(wav, audio, sr, subtype="FLOAT")
    return wav


def test_stage1_contract_carries_the_close_rule(tmp_path):
    c = json.loads((_stage1_with_close(tmp_path) / "contract.json").read_text(encoding="utf-8"))
    assert c["event"]["t_on"] == 0.9 and c["event"]["t_off"] == 0.9 and c["event"]["m"] == 1
    assert c["event"]["max_event_s"] == 600.0 and c["event"]["max_windows"] == int(600 / (1000 / 32000))


def test_infer_uses_the_close_rule_when_the_contract_has_one(tmp_path):
    out = _stage1_with_close(tmp_path)
    csv_path = tmp_path / "s.csv"
    infer.run(out, _wav(tmp_path, "QLLQQL"), csv_path)
    rows = list(csv.DictReader(open(csv_path, encoding="utf-8")))
    assert [r["event"] for r in rows] == ["0", "0", "1", "1", "0", "0"]  # closes at the first window < t_off


def test_stage2_package_has_two_outputs_and_thresholds(tmp_path):
    out = _stage2(tmp_path)
    c = json.loads((out / "contract.json").read_text(encoding="utf-8"))
    assert c["stage"] == 2 and c["model"]["file"] == "classifier.onnx"
    assert [o["name"] for o in c["outputs"]] == ["small_craft", "large_craft"]
    assert c["outputs"][0]["threshold"] == 0.5 and c["model"]["output_shape"] == ["batch", 2]
    assert np.load(out / "golden_output.npy").shape == (len(export.golden_input(1000)), 2)
    assert c["parity"]["max_abs_diff"] <= c["golden"]["tolerance"]
    sums = dict(line.split()[::-1] for line in (out / "SHA256SUMS").read_text().splitlines())
    assert sums["classifier.onnx"] == export.sha256_file(out / "classifier.onnx") and "infer.py" in sums


def test_infer_runs_stage2_only_inside_events_with_a_running_mean(tmp_path):
    s1, s2 = _stage1_with_close(tmp_path), _stage2(tmp_path)
    csv_path = tmp_path / "s.csv"
    summary = infer.run(s1, _wav(tmp_path, "QLLQQL"), csv_path, stage2=s2)
    rows = list(csv.DictReader(open(csv_path, encoding="utf-8")))
    assert [r["score_small_craft"] == "" for r in rows] == [True, True, False, False, True, True]
    # window 2 (loud): small ~1, large ~0; window 3 (silent): 0.5 each -> running means 0.75 / 0.25
    assert float(rows[3]["mean_small_craft"]) == pytest.approx(0.75, abs=1e-3)
    assert [r["small_craft"] for r in rows] == ["", "", "1", "1", "", ""]
    assert [r["large_craft"] for r in rows] == ["", "", "0", "0", "", ""]
    ev = summary["event_list"]
    assert len(ev) == 1 and ev[0]["windows"] == 2 and ev[0]["small_craft"] == 1 and ev[0]["large_craft"] == 0
    assert summary["stage2_package_version"] == "0.0.1"


def test_infer_refuses_a_stage2_package_with_other_windows(tmp_path):
    s1 = _stage1_with_close(tmp_path)
    s2 = tmp_path / "s2"
    export.write_stage2_package(_Tiny2(), s2, run_id="u", checkpoint_sha256="1" * 64,
                                thresholds={"small_craft": 0.5, "large_craft": 0.5}, version="0.0.1",
                                window_samples=2000)
    with pytest.raises(ValueError, match="window"):
        infer.run(s1, _wav(tmp_path, "QLLQ"), tmp_path / "s.csv", stage2=s2)


def test_experimental_status_copies_the_test_result_from_the_records(tmp_path):
    w = {n: {"roc_auc": a, "balanced_accuracy": b} for n, a, b in
         (("small_craft", 0.499, 0.526), ("large_craft", 0.528, 0.54))}
    (tmp_path / "test_craft_evaluation.json").write_text(json.dumps({"window_metrics_at_thresholds": w}))
    cell = {"all": {"yes": {"passes": 33, "correct": 26}, "no": {"passes": 6, "correct": 4}}}
    (tmp_path / "test_event_classification.json").write_text(json.dumps({"small_craft": cell, "large_craft": cell}))
    s = export.experimental_status(tmp_path)
    assert s["status"] == "experimental"
    assert "do not use" in s["warning"] and "SRD 4.1.3" in s["warning"]
    assert s["test_result"]["per_window"]["small_craft"] == {"roc_auc": 0.499, "balanced_accuracy": 0.526}
    assert s["test_result"]["per_pass"]["large_craft"]["yes"] == {"correct": 26, "passes": 33}


# --- stage 2 v1.1: frozen embedding (ONNX) + physics features + linear classifiers ---------------

W = 96000


class _Emb(torch.nn.Module):
    """Stands in for the PANN embedding: (batch, samples) -> (batch, 4)."""
    def forward(self, x):
        a = x[:, :1000].mean(dim=1)
        return torch.stack([a * 10, x.abs().mean(dim=1), x.std(dim=1), a * -3], dim=1)


def _linear_classifier(dims, seed=0):
    rng = np.random.default_rng(seed)
    def one():
        return {"mean": rng.standard_normal(dims).tolist(), "scale": (1 + rng.random(dims)).tolist(),
                "coef": (0.1 * rng.standard_normal(dims)).tolist(), "intercept": 0.0}
    sets = {s: {"small_craft": one(), "large_craft": one()} for s in ("main", "comparison")}
    return {"features": "test", "outputs": ["small_craft", "large_craft"], "threshold": 0.5, "weight_sets": sets,
            "main": "main"}


def _stage2_linear(tmp_path):
    out = tmp_path / "s2lin"
    export.write_stage2_linear_package(_Emb(), out, run_id="unit-v11", classifier=_linear_classifier(4 + 126),
                                       version="0.1.0", window_samples=W)
    return out


def _stage1_full(tmp_path):
    out = tmp_path / "s1full"
    export.write_package(_Tiny(), out, run_id="unit", checkpoint_sha256="0" * 64, threshold=0.9, k=2, n=3,
                         window_samples=W, version="0.0.3", event_close={"t_off": 0.9, "m": 1, "max_event_s": 600.0})
    return out


def test_linear_stage2_package_holds_embedding_features_and_classifier(tmp_path):
    out = _stage2_linear(tmp_path)
    c = json.loads((out / "contract.json").read_text(encoding="utf-8"))
    assert c["kind"] == "embedding+physics+linear" and c["model"]["file"] == "embedding.onnx"
    assert c["model"]["output_shape"] == ["batch", 4] and c["features"]["file"] == "craft_features.py"
    assert c["classifier"]["weight_sets"] == ["main", "comparison"]
    sums = dict(line.split()[::-1] for line in (out / "SHA256SUMS").read_text().splitlines())
    for f in ("embedding.onnx", "craft_features.py", "classifier.json", "infer.py", "contract.json"):
        assert f in sums
    golden = np.load(out / "golden_output.npy")
    assert golden.shape == (len(export.golden_input(W)), 2)
    contract, session = infer.load(out)
    got = infer.stage2_probabilities(contract, session, out, export.golden_input(W))["main"]
    np.testing.assert_allclose(got, golden, atol=1e-4)


def test_infer_runs_the_linear_stage2_and_logs_the_comparison_weights(tmp_path):
    s1, s2 = _stage1_full(tmp_path), _stage2_linear(tmp_path)
    sr = 48000
    loud = np.full(int(sr * 3), 0.5, np.float32) + 0.01 * np.random.default_rng(0).standard_normal(int(sr * 3)).astype(np.float32)
    quiet = np.zeros_like(loud)
    wav = tmp_path / "rec.wav"
    sf.write(wav, np.concatenate([quiet, loud, loud, quiet, quiet]), sr, subtype="FLOAT")
    csv_path = tmp_path / "s.csv"
    summary = infer.run(s1, wav, csv_path, stage2=s2)
    rows = list(csv.DictReader(open(csv_path, encoding="utf-8")))
    assert {"score_small_craft", "small_craft", "score_small_craft_comparison", "small_craft_comparison"} <= set(rows[0])
    assert [r["event"] for r in rows] == ["0", "0", "1", "1", "0"]
    assert rows[0]["score_small_craft"] == "" and rows[2]["score_small_craft"] != ""
    ev = summary["event_list"][0]
    assert {"small_craft", "large_craft", "small_craft_comparison", "large_craft_comparison"} <= set(ev)


def test_linear_stage2_refuses_a_changed_classifier_file(tmp_path):
    s1, s2 = _stage1_full(tmp_path), _stage2_linear(tmp_path)
    with open(s2 / "classifier.json", "a", encoding="utf-8") as f:
        f.write(" ")
    contract, session = infer.load(s2)
    with pytest.raises(ValueError, match="SHA-256"):
        infer.stage2_probabilities(contract, session, s2, export.golden_input(W)[:1])
