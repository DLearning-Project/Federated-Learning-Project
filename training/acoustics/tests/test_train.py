"""Tests for train.py and runs.py on tiny synthetic problems (CPU, seconds)."""
import json

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

import runs
import train


def toy_loaders(n=64, seed=0):
    g = torch.Generator().manual_seed(seed)
    y = torch.tensor([0.0, 1.0]).repeat(n // 2)
    x = torch.randn(n, 8, generator=g) + y[:, None] * 2.0
    ds = TensorDataset(x, y)
    return DataLoader(ds, batch_size=16, shuffle=True, generator=g), DataLoader(ds, batch_size=16)


class Lin(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = torch.nn.Linear(8, 1)

    def forward(self, x):
        return self.fc(x).squeeze(-1)


# --- loss and weights -----------------------------------------------------------

def test_class_weights_balance_the_classes():
    w = train.class_weights(np.array([0, 0, 0, 1]))
    torch.testing.assert_close(w, torch.tensor([4 / 6, 4 / 2]))


def test_weighted_bce_uses_the_weight_of_each_label():
    logits = torch.tensor([0.3, -1.2])
    y = torch.tensor([1.0, 0.0])
    w = torch.tensor([0.5, 3.0])
    per = torch.nn.functional.binary_cross_entropy_with_logits(logits, y, reduction="none")
    expected = (per * torch.tensor([3.0, 0.5])).sum() / torch.tensor([3.0, 0.5]).sum()
    torch.testing.assert_close(train.weighted_bce(logits, y, w), expected)


def test_label_smoothing_moves_targets_toward_one_half():
    logits = torch.tensor([2.0, -2.0])
    y = torch.tensor([1.0, 0.0])
    w = torch.tensor([1.0, 1.0])
    soft = torch.tensor([0.95, 0.05])  # smoothing 0.1: y * 0.9 + 0.05
    expected = torch.nn.functional.binary_cross_entropy_with_logits(logits, soft)
    torch.testing.assert_close(train.weighted_bce(logits, y, w, smoothing=0.1), expected)


def test_label_smoothing_zero_is_plain_bce():
    logits, y, w = torch.tensor([0.7]), torch.tensor([1.0]), torch.tensor([1.0, 1.0])
    torch.testing.assert_close(train.weighted_bce(logits, y, w, smoothing=0.0),
                               torch.nn.functional.binary_cross_entropy_with_logits(logits, y))


# --- metrics ---------------------------------------------------------------------

def test_window_metrics_on_known_confusion():
    scores = np.array([0.1, 0.9, 0.2, 0.8, 0.7, 0.4])
    labels = np.array([0, 0, 0, 1, 1, 1])
    m = train.window_metrics(scores, labels, threshold=0.5)
    assert m["confusion"] == {"tn": 2, "fp": 1, "fn": 1, "tp": 2}
    assert m["recall_vessel"] == pytest.approx(2 / 3)
    assert m["recall_no_vessel"] == pytest.approx(2 / 3)
    assert m["balanced_accuracy"] == pytest.approx(2 / 3)
    assert m["accuracy"] == pytest.approx(4 / 6)
    assert m["roc_auc"] == pytest.approx(6 / 9)
    assert set(m) >= {"precision_vessel", "f1_vessel", "f1_no_vessel", "macro_f1", "n"}


def test_choose_threshold_maximizes_balanced_accuracy():
    scores = np.array([0.1, 0.2, 0.3, 0.6, 0.7, 0.25])
    labels = np.array([0, 0, 0, 1, 1, 1])
    t = train.choose_threshold(scores, labels)
    m = train.window_metrics(scores, labels, t)
    assert m["balanced_accuracy"] == pytest.approx(1 - 1 / 6)  # best achievable here
    assert 0.0 < t < 1.0


# --- training loop ---------------------------------------------------------------

def test_predict_returns_scores_and_labels_in_order():
    _, ordered = toy_loaders()
    model = Lin()
    scores, labels = train.predict(model, ordered, device="cpu")
    expected = torch.sigmoid(model(ordered.dataset.tensors[0])).detach().numpy()
    np.testing.assert_allclose(scores, expected, rtol=1e-5)
    np.testing.assert_array_equal(labels, ordered.dataset.tensors[1].numpy())


def test_train_one_epoch_lowers_loss():
    torch.manual_seed(0)
    loader, _ = toy_loaders()
    model = Lin()
    opt = torch.optim.SGD(model.parameters(), lr=0.5)
    w = torch.tensor([1.0, 1.0])
    first = train.train_one_epoch(model, loader, opt, device="cpu", weights=w)["loss"]
    for _ in range(10):
        last = train.train_one_epoch(model, loader, opt, device="cpu", weights=w)["loss"]
    assert last < first


def test_fit_keeps_the_best_validation_auc_epoch(tmp_path):
    torch.manual_seed(0)
    loader, val = toy_loaders()
    model = Lin()
    out = train.fit(model, loader, val, stages=[{"name": "all", "epochs": 4, "lr": 0.05}],
                    device="cpu", weights=torch.tensor([1.0, 1.0]), patience=10, out_dir=tmp_path)
    aucs = [h["val_roc_auc"] for h in out["history"]]
    assert len(out["history"]) == 4
    assert out["best_epoch"] == int(np.argmax(aucs)) + 1
    saved = torch.load(out["best_path"], weights_only=True)
    model.load_state_dict(saved)
    s, _ = train.predict(model, val, device="cpu")
    assert train.window_metrics(s, val.dataset.tensors[1].numpy(), 0.5)["roc_auc"] == pytest.approx(max(aucs))


def test_fit_stops_early_without_improvement(tmp_path):
    loader, val = toy_loaders()
    model = Lin()
    out = train.fit(model, loader, val, stages=[{"name": "all", "epochs": 20, "lr": 0.0}],
                    device="cpu", weights=torch.tensor([1.0, 1.0]), patience=2, out_dir=tmp_path)
    assert len(out["history"]) == 3  # epoch 1 sets the best, 2 and 3 do not improve


# --- run records -----------------------------------------------------------------

def test_run_record_has_env_and_git(tmp_path):
    rec = runs.start_record("unit", goal="test", operator="tester")
    assert rec["run_id"].endswith("_unit")
    assert {"env", "who", "started_at"} <= set(rec)
    path = runs.save_json(tmp_path / "r.json", rec)
    raw = path.read_bytes()
    assert b"\r\n" not in raw
    assert json.loads(raw)["run_id"] == rec["run_id"]


def test_keep_awake_is_a_reentrant_safe_context_manager():
    with runs.keep_awake() as active:
        assert active in (True, False)  # True on Windows, False elsewhere
    with runs.keep_awake():
        pass


def test_predict_never_uses_autocast():
    """Scores must be float32: bfloat16 logits leave only a few hundred distinct scores."""
    seen = []

    class Probe(Lin):
        def forward(self, x):
            seen.append(torch.is_autocast_enabled("cuda") or torch.is_autocast_enabled("cpu"))
            return super().forward(x)

    _, ordered = toy_loaders()
    with torch.autocast("cpu", dtype=torch.bfloat16):  # even when the caller has autocast on
        train.predict(Probe(), ordered, device="cpu")
    assert seen and not any(seen)


def test_scores_csv_round_trips_float32_exactly(tmp_path):
    import json
    import pandas as pd
    scores = np.array([0.9230391979217529, 1e-7, 0.5000001], np.float32)
    meta = tmp_path / "m.json"
    meta.write_text(json.dumps({"rows": [{"clip_id": f"c{i}", "offset_s": "0.0"} for i in range(3)]}))
    train.save_scores_csv(tmp_path / "s.csv", {"meta": meta}, scores, np.array([1, 0, 1]))
    back = pd.read_csv(tmp_path / "s.csv")["score"].to_numpy().astype(np.float32)
    np.testing.assert_array_equal(back, scores)
