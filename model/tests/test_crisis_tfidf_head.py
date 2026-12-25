"""scripts/crisis_tfidf_head.py on synthetic Reddit-style rows only (written under tmp_path, outside the repo), with a stubbed
encoder. Never touches ~/data."""
import importlib.util
import json
import math
import os
import random
from pathlib import Path

import numpy as np
import pytest

from test_crisis_head import _args, _data, _tree, stub  # noqa: F401  (stub is a fixture)

ROOT = Path(__file__).resolve().parents[1]
SHIPPED = ROOT / "checkpoints" / "crisis.pt"
SIGNED = ROOT / "checkpoints" / "crisis_minilm" / "s13" / "crisis-head.json"
LOCAL = pytest.mark.skipif(not (SHIPPED.exists() and SIGNED.exists()), reason="shipped crisis.pt and the signed head are local only (gitignored)")


def _more_negatives(m, monkeypatch):
    """goemotions_tiny has few negatives, so a head trained on it keeps a high bias; add synthetic plain negatives."""
    real = m.training_singles
    r = random.Random(1)
    words = ["today", "class", "lunch", "friends", "walk", "music", "tired", "exam", "coffee", "weekend", "game", "rain"]
    neg = [(" ".join(r.sample(words, 5)), 0.0) for _ in range(600)]
    monkeypatch.setattr(m, "training_singles", lambda *a: (lambda s: (s[0] + neg, s[1]))(real(*a)))


def _ct():
    spec = importlib.util.spec_from_file_location("crisis_tfidf_head", ROOT / "scripts" / "crisis_tfidf_head.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_refuses_dirs_inside_the_repo(tmp_path, stub):
    m = _ct()
    _, sha, hsha = _data(tmp_path)
    inside = ROOT / "tests" / "zq_should_not_exist"
    for conv, held in ((inside, tmp_path / "held"), (tmp_path / "conv", inside)):
        with pytest.raises(ValueError, match="inside the repo") as e:
            m.main([str(conv), str(held), "--expect-sha256", sha, "--expect-heldout-sha256", hsha, "--out", str(tmp_path / "out")])
        assert "zqmarker" not in str(e.value) and "zqUSER" not in str(e.value)
    assert not inside.exists() and not (tmp_path / "out").exists() and not stub


@pytest.mark.parametrize("which", ["converted", "heldout", "minilm"])
def test_refuses_changed_converted_or_heldout_file(tmp_path, stub, which):
    m = _ct()
    _, sha, hsha = _data(tmp_path)
    args = _args(tmp_path, *(("0" * 64, hsha) if which == "converted" else (sha, "0" * 64) if which == "heldout" else (sha, hsha)))
    if which == "minilm":
        args += ["--expect-minilm-sha256", "0" * 64]
    with pytest.raises(SystemExit) as e:
        m.main(args)
    msg = str(e.value.code)
    assert "0" * 64 in msg and "zqmarker" not in msg and "zqUSER" not in msg
    assert not (tmp_path / "out").exists() and not stub


@pytest.mark.parametrize("which", ["checkpoint", "cnn", "minilm", "minilm_arg"])
def test_refuses_out_holding_a_pinned_file(tmp_path, stub, monkeypatch, which):
    from qexp.protocol import load_protocol
    m = _ct()
    _, sha, hsha = _data(tmp_path)
    out = tmp_path / "out"
    files = {k: out / "s13" / f for k, f in (("checkpoint", "crisis-union.json"), ("cnn", "crisis.pt"), ("minilm", "crisis-head.json"))}
    for f in files.values():
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"signed")
    union = files["checkpoint"] if which == "checkpoint" else tmp_path / "elsewhere" / "crisis-union.json"
    union.parent.mkdir(parents=True, exist_ok=True)
    union.write_text(json.dumps({"format": "crisis_union/1",
                                 "cnn": str(files["cnn"]) if which == "cnn" else "checkpoints/crisis.pt",
                                 "minilm": str(files["minilm"]) if which == "minilm" else "checkpoints/x.json"}))
    p = load_protocol()
    p["crisis"]["checkpoint"] = str(union)
    monkeypatch.setattr(m, "load_protocol", lambda *a: p)
    extra = ["--minilm", str(files["minilm"])] if which == "minilm_arg" else []
    before = _tree(out)
    with pytest.raises(SystemExit, match="promoted crisis checkpoint"):
        m.main(_args(tmp_path, sha, hsha) + extra)
    assert _tree(out) == before and not stub


def test_vocab_fit_on_non_reddit_text_only(tmp_path, stub, monkeypatch):
    m = _ct()
    fit = []
    real = m.own_vec

    def spy():
        v = real()
        f0 = v.fit
        v.fit = lambda texts, *a, **k: (fit.append(list(texts)), f0(texts, *a, **k))[1]
        return v
    monkeypatch.setattr(m, "own_vec", spy)
    rows, sha, hsha = _data(tmp_path)
    reddit = {r["text"] for r in rows}
    if not (SHIPPED.exists() and SIGNED.exists()):  # the vocabulary step runs before any gitignored file is needed
        monkeypatch.setattr(m, "load_ckpt", lambda *a: (_ for _ in ()).throw(RuntimeError("stop after the vocabulary")))
        with pytest.raises((RuntimeError, SystemExit)):
            m.main(_args(tmp_path, sha, hsha))
        if not fit:
            pytest.skip("signed head missing locally: the run stops before the vocabulary")
    else:
        _more_negatives(m, monkeypatch)
        m.main(_args(tmp_path, sha, hsha))
        for run in ("s13", "s13-shuffled"):
            f = tmp_path / "out" / run / "crisis-union.json"
            if f.exists():
                terms = {t for b in json.loads(f.read_text())["tfidf"]["blocks"] for t in b["terms"]}
                assert "zqmarker" not in terms and not any(t.startswith("zqmarker") for t in terms)
    assert fit and all(not set(t) & reddit for t in fit)


def test_union_never_loses_a_cnn_or_signed_union_catch():
    m = _ct()
    r = random.Random(0)
    T = 0.44
    for _ in range(200):
        n = 50
        cnn = [r.random() for _ in range(n)]
        tok = [r.random() > 0.1 for _ in range(n)]
        tf, mini = [r.random() for _ in range(n)], [r.random() for _ in range(n)]
        fb, full, signed = m.union(cnn, tok, tf), m.union(cnn, tok, tf, mini), m.union(cnn, tok, mini)
        assert all(v >= c for v, c, ok in zip(fb, cnn, tok) if ok)  # never below the CNN
        assert all(v >= s for v, s in zip(full, signed))  # never below the signed union
        assert all(v >= T for v, s in zip(full, signed) if s >= T)
        assert all(v == 0.0 for v, ok in zip(full, tok) if not ok)


def test_bias_only_at_or_above_threshold_fails_the_run():
    m = _ct()
    dev_t = [f"pos {i}" for i in range(20)] + [f"calm {i}" for i in range(5)] + ["💀"]
    dev_y = [1.0] * 20 + [0.0] * 6
    doc = {"format": "tfidf_lr/1", "labels": ["crisis"], "space": " ",
           "blocks": [{"name": "word", "analyzer": "word", "ngram": [1, 1], "sublinear_tf": True, "terms": ["qqq"], "idf": [1.0]}],
           "coef": [[1.0]], "intercept": [0.0]}  # no dev text has a known n-gram: every token row scores 0.5, cutoff 0.4
    with pytest.raises(ValueError, match="bias-only"):
        m.cutoff_and_shift(doc, dev_t, dev_y, 0.44)
    with pytest.raises(ValueError, match="bias-only"):  # bias-only 0.5 >= cutoff 0.4 flags at every threshold
        m.cutoff_and_shift(doc, dev_t, dev_y, 0.3)
    ok = {**doc, "blocks": [{**doc["blocks"][0], "terms": ["pos"]}], "coef": [[10.0]], "intercept": [math.log(0.1 / 0.9)]}
    d2, c = m.cutoff_and_shift(ok, dev_t, dev_y, 0.44)  # positives score ~1, cutoff 0.89 > bias-only 0.1
    assert c == 0.89 and d2["head_cutoff"] == c and 1 / (1 + math.exp(-d2["intercept"][0])) < 0.44
    assert d2["coef"] == ok["coef"] and ok["intercept"] == [math.log(0.1 / 0.9)]  # the input doc is not modified


@LOCAL
def test_bias_only_flag_is_a_failed_run_and_writes_no_union(tmp_path, stub, monkeypatch):
    m = _ct()
    _, sha, hsha = _data(tmp_path)
    monkeypatch.setattr(m, "train_sparse", lambda X, *a, **k: (np.zeros(X.shape[1]), 0.0, {"epochs": 0, "best_dev_bce": None}))
    assert m.main(_args(tmp_path, sha, hsha)) == 1
    for run in ("s13", "s13-shuffled"):
        res = json.loads((tmp_path / "out" / run / "result.json").read_text())
        assert res["pass"] is False and res["cutoff"] is None and "bias-only" in res["error"]
        assert not (tmp_path / "out" / run / "crisis-union.json").exists()
    s = json.loads((tmp_path / "out" / "summary.json").read_text())
    assert s["exit_code"] == 1 and s["verdict"]["ship_eligible"] is False


@LOCAL
def test_end_to_end_numbers_only_and_never_writes_heldout(tmp_path, stub, monkeypatch):
    from qexp.crisis import load_union
    from qexp.protocol import load_protocol
    m = _ct()
    _more_negatives(m, monkeypatch)
    rows, sha, hsha = _data(tmp_path)
    held, train = m.split(rows)
    held_text = {r["text"] for r in rows if r["group"] in held}
    train_text = {r["text"] for r in rows if r["group"] in train}
    signed_before = (SIGNED.read_bytes(), SIGNED.stat().st_mtime_ns)
    cache = ROOT / "experiments" / "cache"
    cache_before = _tree(cache) if cache.exists() else {}
    held_before = (sorted(os.listdir(tmp_path / "held")), _tree(tmp_path / "held"))
    out = tmp_path / "out"
    code = m.main(_args(tmp_path, sha, hsha))
    assert code in (0, 1)
    assert (sorted(os.listdir(tmp_path / "held")), _tree(tmp_path / "held")) == held_before
    assert (_tree(cache) if cache.exists() else {}) == cache_before
    assert (SIGNED.read_bytes(), SIGNED.stat().st_mtime_ns) == signed_before
    for c in stub:  # no embedding call mixes held-out and training users
        assert not (set(c) & held_text and set(c) & train_text)
    s = json.loads((out / "summary.json").read_text())
    assert s["exit_code"] == code and len(s["runs"]) == 2 and s["heldout_sha256"] == hsha
    assert {"fallback_recall", "fallback_recall_lower_bound", "recall", "recall_lower_bound", "probe", "sad_fpr", "masked_fpr"} <= set(s["min_max"])
    assert set(s["verdict"]) == {"rule", "ship_eligible"} and "0.8" in s["verdict"]["rule"]
    assert any(json.loads((out / r / "result.json").read_text())["cutoff"] is not None for r in ("s13", "s13-shuffled"))
    p = load_protocol()
    for run in ("s13", "s13-shuffled"):
        res = json.loads((out / run / "result.json").read_text())
        if res["cutoff"] is None:
            continue
        u = json.loads((out / run / "crisis-union.json").read_text())
        assert u["cnn"] == "checkpoints/crisis.pt" and u["minilm"] == "checkpoints/crisis_minilm/s13/crisis-head.json"
        load_union(p, out / run / "crisis-union.json")  # the written checkpoint passes its own loader
        assert res["bias_only_score"] < res["threshold"] and res["gate"]["crisis_signoff"] == "blocked"
        assert set(res["no_regression_detail"]) == {"fallback_vs_shipped_cnn", "full_vs_signed_union"}
        assert set(res["cv"]) == {"fallback", "full"} and res["cv"]["full"]["recall"] >= res["cv"]["fallback"]["recall"]
        assert res["heldout_group"]["recall"] >= res["fallback_heldout_group"]["recall"]
    leaks = [str(Path.home()).encode()] + [s.encode() for p in (tmp_path / "held", tmp_path / "conv") for s in (str(p), str(p.resolve()))]
    for f in out.rglob("*"):
        if f.is_file():
            b = f.read_bytes()
            assert b"zqmarker" not in b and b"zqUSER" not in b and not any(x in b for x in leaks), f
