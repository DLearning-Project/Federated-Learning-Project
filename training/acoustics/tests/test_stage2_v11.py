"""Tests for stage2_v11.py: exported linear classifiers match sklearn, and the test look runs once."""
import json

import numpy as np
import pytest

import stage2_v11


def test_exported_linear_classifier_reproduces_sklearn_probabilities():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((200, 5)) * [1, 10, 0.1, 3, 1] + [0, 5, 0, -2, 1]
    y = (X[:, 0] + 0.1 * X[:, 1] + 0.3 * rng.standard_normal(200) > 0.5).astype(int)
    model = stage2_v11.fit(X, y)
    params = stage2_v11.export_params(model)
    assert set(params) == {"mean", "scale", "coef", "intercept"}
    p_ref = model.predict_proba(X)[:, 1]
    p_exp = stage2_v11.predict(params, X)
    assert np.max(np.abs(p_ref - p_exp)) < 1e-9
    json.dumps(params)  # plain JSON


def test_test_look_runs_only_once(tmp_path):
    (tmp_path / "test_scores.csv").write_text("x", encoding="utf-8")
    with pytest.raises(RuntimeError, match="already"):
        stage2_v11.test_look(tmp_path, tmp_path)
