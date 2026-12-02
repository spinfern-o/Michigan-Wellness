import hashlib
import sys

import numpy as np
import pytest

import qexp.models as models
from conftest import FIX, git
from qcnn.data import load_emotion_seed
from qexp.models import ConfigError, build, load_model
from qexp.protocol import resolve
from qexp.trials import load_trials, merge_config, resolved

TF = {"family": "tfidf_lr", "tokenizer": "qcnn", "features": "word", "word_ngram": [1, 2], "char_ngram": [2, 5],
      "sublinear_tf": True, "min_df": 1, "C": 10.0, "class_weight": "none", "estimator": "logreg", "max_iter": 2000, "seed": 13}


def seed_xy():
    rows = load_emotion_seed(FIX / "umich_emotion_seed.csv", "train")
    return [t for t, _ in rows], np.array([y for _, y in rows]) > 0.5


@pytest.fixture
def enc(tmp_path, monkeypatch):
    calls = []

    def fake_embed(texts, model, revision):
        calls.extend(texts)
        return np.array([[b / 255 for b in hashlib.sha256(t.encode()).digest()[:8]] for t in texts])

    monkeypatch.setattr(models, "_embed", fake_embed)
    cfg = {"family": "encoder_lr", "model": "m", "revision": "r1", "C": 1.0, "class_weight": "none",
           "max_iter": 500, "seed": 13, "cache_dir": str(tmp_path / "cache")}
    return cfg, calls


def test_encoder_uses_cache(enc):
    cfg, calls = enc
    x, y = seed_xy()
    m = build(cfg).fit(x, y)
    assert len(calls) == len(set(x))
    m.predict_proba(x)
    build(cfg).fit(x, y)  # a new model instance reads the on-disk cache
    assert len(calls) == len(set(x))
    m.predict_proba(["a sentence nobody embedded yet"])
    assert len(calls) == len(set(x)) + 1


def test_encoder_empty_rows_zero(enc):
    cfg, _ = enc
    p = build(cfg).fit(*seed_xy()).predict_proba(["", "   ", "🙂🙂", "so tired"])
    assert (p[:3] == 0).all() and p[3].sum() > 0


def test_encoder_roundtrip(enc, tmp_path):
    cfg, _ = enc
    x, y = seed_xy()
    m = build(cfg).fit(x, y)
    m.save(tmp_path / "b")
    assert np.array_equal(m.predict_proba(x), load_model(tmp_path / "b").predict_proba(x))


def test_encoder_missing_dependency_message(monkeypatch):
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    with pytest.raises(ImportError, match="requirements.lock"):
        models._embed(["x"], "m", "r")


def test_encoder_rejects_empty_revision(enc):
    cfg, _ = enc
    with pytest.raises(ConfigError, match="revision"):
        build({**cfg, "revision": ""})


def _ens(weights):
    return {"family": "ensemble", "members": ["a", "b"], "weights": weights,
            "member_configs": [TF, {**TF, "features": "char"}], "seed": 13}


def test_ensemble_is_weighted_mean_of_members():
    x, y = seed_xy()
    p1 = build(TF).fit(x, y).predict_proba(x)
    p2 = build({**TF, "features": "char"}).fit(x, y).predict_proba(x)
    assert np.allclose(build(_ens([0.25, 0.75])).fit(x, y).predict_proba(x), 0.25 * p1 + 0.75 * p2)


def test_ensemble_roundtrip(tmp_path):
    x, y = seed_xy()
    m = build(_ens([0.5, 0.5])).fit(x, y)
    m.save(tmp_path / "e")
    assert np.array_equal(m.predict_proba(x), load_model(tmp_path / "e").predict_proba(x))


@pytest.mark.parametrize("w", [[0.5, 0.6], [1.0], [0.0, 1.0]])
def test_ensemble_rejects_bad_weights(w):
    with pytest.raises(ConfigError, match="weights"):
        build(_ens(w))


def test_ensemble_member_ids_resolve_and_unknown_rejected(fixture_protocol):
    (fixture_protocol["_root"] / "experiments").mkdir(exist_ok=True)
    (resolve(fixture_protocol, fixture_protocol["trials"])).write_text(
        '[[batch]]\nid = 1\ncategory = "linear"\nhypothesis = "h"\n'
        '[[batch.trial]]\nid = "a"\nfamily = "tfidf_lr"\n'
        '[[batch]]\nid = 2\ncategory = "ensemble"\nhypothesis = "h"\n'
        '[[batch.trial]]\nid = "e1"\nfamily = "ensemble"\nmembers = ["a"]\nweights = [1.0]\n'
        '[[batch.trial]]\nid = "e2"\nfamily = "ensemble"\nmembers = ["nope"]\nweights = [1.0]\n')
    ts = {t["id"]: t for t in load_trials(resolve(fixture_protocol, fixture_protocol["trials"]))}
    r = resolved(merge_config(ts["e1"], fixture_protocol), fixture_protocol)
    assert r["member_configs"][0]["family"] == "tfidf_lr" and r["member_configs"][0]["seed"] == fixture_protocol["seed"]
    with pytest.raises(ConfigError, match="nope"):
        resolved(merge_config(ts["e2"], fixture_protocol), fixture_protocol)
