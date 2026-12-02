"""Scores, threshold selection, cross-fitted thresholds, grouped (paired) bootstrap.

Macro-F1 matches qcnn.train.macro_f1: sklearn F1 per label with zero_division=0, averaged over all labels.
"""
from typing import Literal

import numpy as np
from sklearn.metrics import precision_recall_fscore_support

from qcnn.data import LABELS

Mode = Literal["fixed", "global", "per_label"]


def _f1(y: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """Per-label F1 (zero_division=0), the same formula sklearn uses, vectorized for the search loops."""
    tp = (y & pred).sum(0)
    den = 2 * tp + (pred & ~y).sum(0) + (~pred & y).sum(0)
    return np.divide(2 * tp, den, out=np.zeros(y.shape[1]), where=den > 0)


def score(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    y, pr = np.asarray(y_true, bool), np.asarray(y_pred, bool)
    p, r, f, sup = precision_recall_fscore_support(y, pr, average=None, zero_division=0)
    fp, fn = (pr & ~y).sum(0), (~pr & y).sum(0)
    return {
        "macro_f1": float(f.mean()),
        "exact_match": float((y == pr).all(1).mean()),
        "mean_labels_per_row": float(pr.sum(1).mean()),
        "n": int(len(y)),
        "per_label": {l: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]),
                          "support": int(sup[i]), "fp": int(fp[i]), "fn": int(fn[i])} for i, l in enumerate(LABELS)},
    }


def threshold_grid(spec: list[float]) -> np.ndarray:
    start, stop, step = spec
    return np.round(np.linspace(start, stop, round((stop - start) / step) + 1), 10)  # arange gives 0.15000000000000002


def _best(grid: np.ndarray, scores: np.ndarray) -> float:
    # ties go to the grid value closest to 0.5, then the lower one
    return float(min(zip(grid, scores), key=lambda ts: (-ts[1], abs(ts[0] - 0.5), ts[0]))[0])


def pick_thresholds(probs, y, *, mode: Mode, fixed: float, grid, min_pos: int) -> np.ndarray:
    probs, y, grid = np.asarray(probs), np.asarray(y, bool), np.asarray(grid)
    k = y.shape[1]
    if mode == "fixed":
        return np.full(k, float(fixed))
    if mode not in ("global", "per_label"):
        raise ValueError(f"unknown threshold mode {mode!r}")
    per_t = np.array([_f1(y, probs >= t) for t in grid])  # [len(grid), k]
    glob = _best(grid, per_t.mean(1))
    if mode == "global":
        return np.full(k, glob)
    pos = y.sum(0)
    return np.array([_best(grid, per_t[:, j]) if pos[j] >= min_pos else glob for j in range(k)])


def cross_fit(probs, y, folds, **pick_kwargs) -> tuple[np.ndarray, dict[int, list[float]]]:
    """Each fold's predictions use thresholds picked only on the other folds. Rows with fold -1 are ignored."""
    probs, y, folds = np.asarray(probs), np.asarray(y, bool), np.asarray(folds)
    pred = np.zeros(probs.shape, bool)
    per_fold = {}
    scored = folds >= 0
    for f in sorted(set(folds[scored].tolist())):
        th = pick_thresholds(probs[scored & (folds != f)], y[scored & (folds != f)], **pick_kwargs)
        pred[folds == f] = probs[folds == f] >= th
        per_fold[int(f)] = th.tolist()
    return pred, per_fold


def bootstrap(y, pred, groups: list[str], *, n: int, seed: int, ci: float, pred_b=None) -> dict:
    """Percentile CI from resampling whole groups with replacement; paired when pred_b is given."""
    y, pred = np.asarray(y, bool), np.asarray(pred, bool)
    pb = None if pred_b is None else np.asarray(pred_b, bool)
    members: dict[str, list[int]] = {}
    for i, g in enumerate(groups):
        members.setdefault(g, []).append(i)
    idx_by_group = [np.array(v) for v in members.values()]
    rng = np.random.default_rng(seed)
    a_stats, d_stats = np.empty(n), np.empty(n)
    for b in range(n):
        idx = np.concatenate([idx_by_group[j] for j in rng.integers(0, len(idx_by_group), len(idx_by_group))])
        a_stats[b] = _f1(y[idx], pred[idx]).mean()
        if pb is not None:
            d_stats[b] = a_stats[b] - _f1(y[idx], pb[idx]).mean()
    q = [100 * (1 - ci) / 2, 100 * (1 + ci) / 2]
    point = float(_f1(y, pred).mean())
    out = {"macro_f1": point, "ci": [float(v) for v in np.percentile(a_stats, q)]}
    if pb is not None:
        out["diff"] = point - float(_f1(y, pb).mean())
        out["diff_ci"] = [float(v) for v in np.percentile(d_stats, q)]
    return out
