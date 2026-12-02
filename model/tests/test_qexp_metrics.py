import numpy as np
import pytest
import torch

from qcnn.train import macro_f1
from qexp.metrics import bootstrap, cross_fit, pick_thresholds, score, threshold_grid


def test_score_matches_qcnn_macro_f1():
    rng = np.random.default_rng(0); p = rng.random((50, 7)); y = rng.random((50, 7)) > 0.7
    assert score(y, p >= 0.5)["macro_f1"] == pytest.approx(macro_f1(torch.tensor(p), torch.tensor(y.astype(float))))

def test_score_counts():
    y = np.array([[1,0,0,0,0,0,0],[0,1,0,0,0,0,0]], bool); pr = np.array([[1,0,0,0,0,0,0],[1,1,0,0,0,0,0]], bool)
    s = score(y, pr)
    assert s["exact_match"] == 0.5 and s["mean_labels_per_row"] == 1.5
    assert s["per_label"]["anger"] == pytest.approx({"precision": 0.5, "recall": 1.0, "f1": 2/3, "support": 1, "fp": 1, "fn": 0})

def test_grid_inclusive():
    g = threshold_grid([0.05, 0.95, 0.05]); assert len(g) == 19 and g[0] == 0.05 and g[-1] == 0.95

def test_rare_label_falls_back_to_global():
    rng = np.random.default_rng(1); p = rng.random((60, 7)); y = p > 0.6; y[:, 6] = False; y[:2, 6] = True
    t = pick_thresholds(p, y, mode="per_label", fixed=0.5, grid=threshold_grid([0.05, 0.95, 0.05]), min_pos=5)
    g = pick_thresholds(p, y, mode="global", fixed=0.5, grid=threshold_grid([0.05, 0.95, 0.05]), min_pos=5)
    assert t[6] == g[6]

def test_cross_fit_uses_only_other_folds():
    rng = np.random.default_rng(2); p = rng.random((30, 7)); y = p > 0.5; folds = np.repeat([0, 1, 2], 10)
    kw = dict(mode="global", fixed=0.5, grid=threshold_grid([0.05, 0.95, 0.05]), min_pos=1)
    _, per_fold = cross_fit(p, y, folds, **kw)
    assert per_fold[0] == list(pick_thresholds(p[folds != 0], y[folds != 0], **kw))

def test_bootstrap_deterministic_and_paired_zero():
    rng = np.random.default_rng(3); y = rng.random((40, 7)) > 0.6; pr = rng.random((40, 7)) > 0.6; g = [str(i // 2) for i in range(40)]
    a = bootstrap(y, pr, g, n=300, seed=13, ci=0.95, pred_b=pr)
    assert a == bootstrap(y, pr, g, n=300, seed=13, ci=0.95, pred_b=pr)
    assert a["ci"][0] <= a["macro_f1"] <= a["ci"][1] and a["diff"] == 0 and a["diff_ci"] == [0.0, 0.0]


def test_bootstrap_point_equals_sklearn_score():
    rng = np.random.default_rng(4); y = rng.random((40, 7)) > 0.6; pr = rng.random((40, 7)) > 0.5
    assert bootstrap(y, pr, [str(i) for i in range(40)], n=10, seed=13, ci=0.95)["macro_f1"] == pytest.approx(score(y, pr)["macro_f1"])
