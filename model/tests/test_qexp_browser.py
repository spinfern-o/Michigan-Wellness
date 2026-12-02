import numpy as np
import pytest

from qcnn.data import LABELS
from qcnn.export import PARITY_TEXTS
from qexp.browser import ANALYZER_CASES, analyzer_cases, export_tfidf, score_exported
from qexp.models import build
from test_qexp_models import TF, seed_xy

SK = {**TF, "tokenizer": "sklearn", "features": "word+char"}


@pytest.fixture(scope="module")
def tfidf_model():
    return build(SK).fit(*seed_xy())


def test_reference_scorer_matches_model(tfidf_model):
    texts = PARITY_TEXTS + ANALYZER_CASES
    doc = export_tfidf(tfidf_model, decimals=7)
    assert np.abs(score_exported(doc, texts) - tfidf_model.predict_proba(texts)).max() < 1e-6


def test_export_layout(tfidf_model):
    doc = export_tfidf(tfidf_model, decimals=7)
    assert doc["format"] == "tfidf_lr/1" and doc["labels"] == LABELS and [b["name"] for b in doc["blocks"]] == ["word", "char"]
    assert all(len(r) == sum(len(b["terms"]) for b in doc["blocks"]) for r in doc["coef"]) and len(doc["intercept"]) == 7
    assert "\x1c" in doc["space"] and "﻿" not in doc["space"]


def test_unknown_ngrams_score_sigmoid_intercept(tfidf_model):
    doc = export_tfidf(tfidf_model, decimals=7)
    assert np.allclose(score_exported(doc, ["xq 0v xj"])[0], 1 / (1 + np.exp(-np.array(doc["intercept"]))))


def test_no_token_text_scores_zero(tfidf_model):
    assert (score_exported(export_tfidf(tfidf_model, decimals=7), ["", "   ", "🙂🙂"]) == 0).all()


@pytest.mark.parametrize("bad", [{"tokenizer": "qcnn"}, {"estimator": "linear_svc"}])
def test_export_rejects_unsupported(bad):
    m = build({**SK, **bad})  # rejected from the config alone; a tiny fixture can't fit linear_svc's calibration folds
    with pytest.raises(ValueError, match=next(iter(bad))):
        export_tfidf(m, decimals=7)


def test_analyzer_cases_match_sklearn(tfidf_model):
    rows = analyzer_cases(tfidf_model, ["DON'T   stop", "🙂 a"])
    assert rows[0]["word"] == ["don", "stop", "don stop"] and rows[1]["word"] == []
    assert rows[1]["char"][:4] == [" 🙂", "🙂 ", " 🙂 ", " a"]   # a padded word shorter than n counts once
