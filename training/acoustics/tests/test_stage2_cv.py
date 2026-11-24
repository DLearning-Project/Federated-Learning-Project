"""Tests for stage2_cv.py: block-grouped folds, per-pass metrics, and that a block shortcut scores at chance."""
import numpy as np
import pandas as pd
import pytest

import stage2_cv


def table(n_groups=20, clips=12, seed=0):
    """Each group (block) has 2 passes of `clips` windows; within a group, labels are mixed by pass."""
    rng = np.random.default_rng(seed)
    rows = []
    for g in range(n_groups):
        for p in range(2):
            y = (g + p) % 2
            for i in range(clips):
                rows.append({"group": f"g{g}", "pass_id": f"g{g}p{p}", "small": y, "large": 1 - y,
                             "single": p == 0, "noise": rng.standard_normal()})
    return pd.DataFrame(rows)


def test_folds_keep_each_group_in_one_fold_and_both_classes_in_each():
    t = table()
    folds = stage2_cv.make_folds(t, n_folds=5, seed=0)
    assert len(folds) == 5
    seen = []
    for train_idx, test_idx in folds:
        assert not set(t.loc[train_idx, "group"]) & set(t.loc[test_idx, "group"])
        assert set(t.loc[test_idx, "small"]) == {0, 1}
        seen += list(test_idx)
    assert sorted(seen) == list(range(len(t)))


def test_pass_metrics_average_probabilities_per_pass():
    t = pd.DataFrame({"pass_id": ["a", "a", "b", "b", "c"], "small": [1, 1, 0, 0, 1],
                      "single": [True, True, False, False, True]})
    p = np.array([0.9, 0.3, 0.2, 0.7, 0.4])   # pass a mean 0.6 -> yes (right), b 0.45 -> no (right), c 0.4 -> no (wrong)
    m = stage2_cv.pass_metrics(t, p, "small", threshold=0.5)
    assert m["all"]["yes"] == {"passes": 2, "correct": 1} and m["all"]["no"] == {"passes": 1, "correct": 1}
    assert m["all"]["balanced_accuracy"] == pytest.approx(0.75)
    assert m["single_vessel"]["yes"] == {"passes": 2, "correct": 1}


def test_masked_labels_are_left_out():
    t = table()
    t.loc[:5, "small"] = -1
    X = np.c_[t["small"].clip(lower=0) + 0.1 * t["noise"]]
    out = stage2_cv.cross_validate(X, t, "small", n_folds=5, seed=0)
    assert out["windows"] == len(t) - 6


def test_a_block_shortcut_scores_at_chance_and_a_real_signal_does_not():
    t = table(n_groups=40)
    rng = np.random.default_rng(1)
    # shortcut: a random code per group, plus the group's majority label is only learnable within groups
    group_code = {g: rng.standard_normal(8) for g in t["group"].unique()}
    shortcut = np.stack([group_code[g] for g in t["group"]]) + 0.01 * rng.standard_normal((len(t), 8))
    real = np.c_[t["small"] + 0.8 * rng.standard_normal(len(t))]
    chance = stage2_cv.cross_validate(shortcut, t, "small", n_folds=5, seed=0)
    good = stage2_cv.cross_validate(real, t, "small", n_folds=5, seed=0)
    assert abs(chance["per_window"]["roc_auc"] - 0.5) < 0.15
    assert good["per_window"]["roc_auc"] > 0.75 and good["per_pass"]["all"]["balanced_accuracy"] > 0.9
    assert len(good["per_fold"]) == 5 and "balanced_accuracy_per_pass" in good["per_fold"][0]


def test_demon_finds_the_modulation_rate_of_amplitude_modulated_noise():
    rng = np.random.default_rng(0)
    t = np.arange(96000) / 32000
    for rate in (6.0, 80.0):
        x = (1 + 0.8 * np.sin(2 * np.pi * rate * t)) * rng.standard_normal(96000)
        spec, freqs = stage2_cv.demon_spectrum(x[None].astype(np.float32), band=(2000, 8000))
        peak = freqs[np.argmax(spec[0][freqs > 1.0]) + np.sum(freqs <= 1.0)]
        assert abs(peak - rate) < 1.0, (rate, peak)


def test_demon_and_lofar_features_have_fixed_size_and_are_finite():
    x = np.random.default_rng(1).standard_normal((3, 96000)).astype(np.float32) * 0.01
    d, l = stage2_cv.demon_features(x), stage2_cv.lofar_features(x)
    assert d.shape[0] == 3 and l.shape[0] == 3 and np.isfinite(d).all() and np.isfinite(l).all()
    assert np.allclose(stage2_cv.demon_features(x * 100), d, atol=1e-4)   # level-independent


def test_pass_level_cv_averages_features_per_pass_and_keeps_groups_apart():
    t = table(n_groups=40)
    rng = np.random.default_rng(2)
    X = np.c_[t["small"] + 1.5 * rng.standard_normal(len(t))]      # noisy per window, clean per pass mean
    win = stage2_cv.cross_validate(X, t, "small", n_folds=5, seed=0)
    per_pass = stage2_cv.cross_validate_passes(X, t, "small", n_folds=5, seed=0)
    assert per_pass["passes"] == t["pass_id"].nunique()
    assert per_pass["per_pass"]["all"]["balanced_accuracy"] >= win["per_pass"]["all"]["balanced_accuracy"]
    assert per_pass["per_pass"]["all"]["balanced_accuracy"] > 0.8   # pass-mean noise sd 1.5 / sqrt(12)


def test_gradient_boosting_model_runs():
    t = table(n_groups=20)
    X = np.c_[t["small"] + 0.5 * np.random.default_rng(3).standard_normal(len(t))]
    out = stage2_cv.cross_validate(X, t, "small", n_folds=5, seed=0, make_model=stage2_cv.MODELS["hgb"])
    assert out["per_window"]["roc_auc"] > 0.7


def test_transfer_trains_on_one_table_and_scores_passes_of_the_other():
    a, b = table(n_groups=20, seed=0), table(n_groups=10, seed=1)
    rng = np.random.default_rng(4)
    Xa = np.c_[a["small"] + 0.5 * rng.standard_normal(len(a))]
    Xb = np.c_[b["small"] + 0.5 * rng.standard_normal(len(b))]
    out = stage2_cv.transfer(Xa, a, Xb, b, "small")
    assert out["train_windows"] == len(a) and out["test_passes"] == b["pass_id"].nunique()
    assert out["per_pass"]["all"]["balanced_accuracy"] > 0.9
    flipped = stage2_cv.transfer(Xa, a, 1 - Xb, b, "small")       # a feature that means the opposite elsewhere
    assert flipped["per_pass"]["all"]["balanced_accuracy"] < 0.2


def test_per_site_normalisation_removes_a_site_offset_without_test_labels():
    a, b = table(n_groups=20, seed=0), table(n_groups=10, seed=1)
    rng = np.random.default_rng(5)
    Xa = np.c_[a["small"] + 0.5 * rng.standard_normal(len(a))]
    Xb = np.c_[3.0 * (b["small"] + 0.5 * rng.standard_normal(len(b))) + 10.0]   # other gain and offset
    plain = stage2_cv.transfer(Xa, a, Xb, b, "small")
    normed = stage2_cv.transfer(Xa, a, Xb, b, "small", per_site_norm=True)
    assert plain["per_pass"]["all"]["balanced_accuracy"] <= 0.6
    assert normed["per_pass"]["all"]["balanced_accuracy"] > 0.9


def test_learning_curve_uses_n_training_passes_and_scores_held_out_groups():
    t = table(n_groups=30, seed=0)
    rng = np.random.default_rng(6)
    X = np.c_[t["small"] + 1.0 * rng.standard_normal(len(t))]
    out = stage2_cv.learning_curve(X, t, "small", sizes=[4, 16, None], repeats=2, n_folds=3, seed=0)
    assert [r["train_passes"] for r in out] == [4, 16, "all"]
    assert all(0 <= r["balanced_accuracy_mean"] <= 1 for r in out)
    assert out[-1]["balanced_accuracy_mean"] >= out[0]["balanced_accuracy_mean"] - 0.05
    assert out[0]["runs"] == 3 * 2


def test_combined_cv_reports_each_site_and_keeps_groups_apart():
    a, b = table(n_groups=20, seed=0), table(n_groups=20, seed=1)
    rng = np.random.default_rng(7)
    Xa = np.c_[a["small"] + 0.5 * rng.standard_normal(len(a))]
    Xb = np.c_[3.0 * (b["small"] + 0.5 * rng.standard_normal(len(b))) + 10.0]
    out = stage2_cv.cross_validate_sites({"a": (Xa, a), "b": (Xb, b)}, "small", per_site_norm=True)
    assert set(out["per_site"]) == {"a", "b"}
    assert out["per_site"]["a"]["per_pass"]["all"]["balanced_accuracy"] > 0.9
    assert out["per_site"]["b"]["per_pass"]["all"]["balanced_accuracy"] > 0.9
    assert out["passes"] == a["pass_id"].nunique() + b["pass_id"].nunique()


def test_train_subsets_share_held_out_windows_and_only_train_rows_differ():
    t = table()
    t["all_clips"] = True
    X = np.c_[t["small"] + 0.3 * t["noise"]]
    out = stage2_cv.cross_validate_train_subsets(X, t, "small", {"all": "all_clips", "single": "single"},
                                                 n_folds=5, seed=0)
    a, s = out["train_sets"]["all"], out["train_sets"]["single"]
    assert a["scored_windows"] == s["scored_windows"] == len(t)
    for fa, fs in zip(a["per_fold"], s["per_fold"]):
        assert fs["train_windows"] < fa["train_windows"]
        assert fs["train_passes"] * 2 == fa["train_passes"]   # one of each group's two passes is single
    assert s["per_pass"]["single_vessel"]["balanced_accuracy"] == pytest.approx(1.0)


def test_train_subset_with_one_class_skips_the_fold():
    t = table()
    t["only_yes"] = t["small"] == 1
    out = stage2_cv.cross_validate_train_subsets(np.c_[t["noise"]], t, "small", {"yes": "only_yes"}, n_folds=5, seed=0)
    r = out["train_sets"]["yes"]
    assert r["scored_windows"] == 0 and all("skipped" in f for f in r["per_fold"])
