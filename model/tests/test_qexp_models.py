from pathlib import Path

import numpy as np
import pytest

from qcnn.data import load_emotion_seed
from qcnn.export import predict
from qcnn.model import load_ckpt
from qcnn.tokenize import Vocab
from qexp.models import ConfigError, build, load_model
from qexp.protocol import sha256_file

FIX = Path(__file__).parent / "fixtures"


def seed_xy():
    rows = load_emotion_seed(FIX / "umich_emotion_seed.csv", "train")
    return [t for t, _ in rows], np.array([y for _, y in rows]) > 0.5


EMPTY = ["", "   ", "🙂🙂"]
TF = {"family": "tfidf_lr", "tokenizer": "qcnn", "features": "word+char", "word_ngram": [1, 2], "char_ngram": [2, 5],
      "sublinear_tf": True, "min_df": 1, "C": 10.0, "class_weight": "none", "estimator": "logreg", "max_iter": 2000, "seed": 13}

@pytest.mark.parametrize("features", ["word", "char", "word+char"])
def test_tfidf_shape_and_empty_rows(features):
    m = build({**TF, "features": features}).fit(*seed_xy())
    p = m.predict_proba(seed_xy()[0][:5] + EMPTY)
    assert p.shape == (8, 7) and ((0 <= p) & (p <= 1)).all() and (p[5:] == 0).all()

def test_qcnn_tokenizer_folds_curly_apostrophe():
    m = build(TF).fit(*seed_xy()); a, b = m.predict_proba(["I’m fine", "I'm fine"]); assert np.array_equal(a, b)

def test_tfidf_deterministic_and_roundtrip(tmp_path):
    x, y = seed_xy(); p1 = build(TF).fit(x, y).predict_proba(x); m = build(TF).fit(x, y); m.save(tmp_path)
    assert np.array_equal(p1, m.predict_proba(x)) and np.array_equal(p1, load_model(tmp_path).predict_proba(x))

def test_cnn_ckpt_matches_qcnn_predict_and_zeros(cnn_ckpt):
    m = build({"family": "cnn_ckpt", "checkpoint": str(cnn_ckpt), "checkpoint_sha256": sha256_file(cnn_ckpt)}).fit([], np.zeros((0, 7)))
    net, ck = load_ckpt(cnn_ckpt); v = ck["vocab"]
    assert np.allclose(m.predict_proba(["so tired"])[0], predict(net, v, "so tired")) and (m.predict_proba(EMPTY) == 0).all()

def test_cnn_ckpt_rejects_wrong_sha(cnn_ckpt):
    with pytest.raises(ConfigError, match="sha256"):
        build({"family": "cnn_ckpt", "checkpoint": str(cnn_ckpt), "checkpoint_sha256": "0" * 64})

@pytest.mark.parametrize("bad", [{"family": "nope"}, {**TF, "features": "both"}, {**TF, "C": -1.0}, {k: v for k, v in TF.items() if k != "C"}])
def test_bad_config_rejected(bad):
    with pytest.raises(ConfigError):
        build(bad)


def test_cnn_ckpt_rejects_explicit_vocab_that_differs(cnn_ckpt, tmp_path):
    from qexp.models import CnnCheckpoint
    cfg = {"family": "cnn_ckpt", "checkpoint": str(cnn_ckpt), "checkpoint_sha256": sha256_file(cnn_ckpt)}
    Vocab(["<pad>", "<unk>", "x"]).save(tmp_path / "other.json")
    with pytest.raises(ConfigError, match="vocab"):
        CnnCheckpoint(cfg, cnn_ckpt, tmp_path / "other.json")


def test_cnn_ckpt_save_writes_the_embedded_vocab(cnn_ckpt, tmp_path):
    from qexp.models import CnnCheckpoint
    cfg = {"family": "cnn_ckpt", "checkpoint": str(cnn_ckpt), "checkpoint_sha256": sha256_file(cnn_ckpt)}
    m = CnnCheckpoint(cfg)
    (cnn_ckpt.parent / "vocab.json").unlink()
    m.save(tmp_path / "out")
    assert Vocab.load(tmp_path / "out" / "vocab.json").tokens == load_ckpt(cnn_ckpt)[1]["vocab"].tokens


def _encoder(tmp_path):
    from qexp.models import EncoderLinear
    return EncoderLinear({"family": "encoder_lr", "model": "m", "revision": "r1", "C": 1.0, "class_weight": "none",
                          "max_iter": 500, "seed": 13, "cache_dir": str(tmp_path)})


def test_encoder_cache_keys_on_raw_text(tmp_path, monkeypatch):
    import qexp.models
    monkeypatch.setattr(qexp.models, "_embed", lambda texts, m, r: np.array([[float(sum(map(ord, t)))] for t in texts]))
    enc = _encoder(tmp_path)
    assert enc.write_cache
    both = enc._vectors(["don't", "don\u2019t"])
    assert np.array_equal(both, np.vstack([enc._vectors(["don't"]), enc._vectors(["don\u2019t"])]))
    assert not np.array_equal(both[0], both[1])


def test_encoder_ignores_pre_raw_cache(tmp_path, monkeypatch):
    import hashlib
    import qexp.models
    from qexp.audit import row_id
    monkeypatch.setattr(qexp.models, "_embed", lambda texts, m, r: np.array([[float(sum(map(ord, t)))] for t in texts]))
    old = tmp_path / f"emb-{hashlib.sha256(b'm@r1').hexdigest()[:12]}.npz"
    np.savez(old, ids=np.array([row_id("don't")]), vecs=np.array([[-1.0]]))
    assert _encoder(tmp_path)._vectors(["don't"])[0, 0] != -1.0
