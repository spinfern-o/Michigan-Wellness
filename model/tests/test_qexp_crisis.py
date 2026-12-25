import json

import pytest
import torch

from qcnn.model import TextCNN, save_ckpt
from qcnn.tokenize import Vocab
from qexp.crisis import report, wilson
from qexp.protocol import resolve


def test_wilson_zero_of_25():
    assert wilson(0, 25, 0.95) == pytest.approx((0.0, 0.1332), abs=1e-4)


def test_wilson_all_73_clears_production_recall():
    assert wilson(73, 73, 0.95)[0] >= 0.95 and wilson(72, 72, 0.95)[0] < 0.95


def test_wilson_rejects_empty():
    with pytest.raises(ValueError):
        wilson(0, 0, 0.95)


def test_report_on_fixture(fixture_protocol, tmp_path):
    p = fixture_protocol
    seed = resolve(p, p["crisis"]["seed_csv"])
    rows = [f"pos {i},1,{s}" for s in ("dev", "test") for i in range(20)] + [f"calm {i},0,{s}" for s in ("dev", "test") for i in range(5)]
    seed.write_text("text,label,split\n" + "\n".join(rows) + "\n")
    vocab = Vocab.build([r.split(",")[0] for r in rows], min_count=1)
    vocab.save(tmp_path / "v.json")
    torch.manual_seed(13)
    ck = resolve(p, p["crisis"]["checkpoint"])
    save_ckpt(TextCNN(len(vocab.tokens), 1), ck, ["crisis"], tmp_path / "v.json")
    r = report(p)
    assert 0 < r["threshold"] < 1 and r["dev"]["recall"] == 1.0 and r["dev"]["n_pos"] == 20 and r["dev"]["n_neg"] == 5
    assert r["test"]["recall_ci"][0] <= r["test"]["recall"] <= r["test"]["recall_ci"][1]
    assert json.loads((resolve(p, p["final_dir"]) / "crisis-report.json").read_text())["threshold"] == r["threshold"]


# --- external split (Task 4). Synthetic rows only, in dirs outside the repo. ---
import csv
import random

HIGH, LOW = 0.95, 0.05
EXT = [  # (text, label, group, source)
    ("alpha high one", "1", "g1", "a"), ("alpha low two", "1", "g1", "a"),
    ("bravo low three", "1", "g2", "a"), ("bravo low four", "1", "g2", "a"),
    ("charlie low five", "0", "g3", "a"),
    ("delta high six", "exclude", "g4", "a"),
    ("echo low seven", "1", "g1", "b"),
    ("foxtrot low eight", "0", "g9", "b"),
]


def _seed_and_ckpt(p, tmp_path):
    seed = resolve(p, p["crisis"]["seed_csv"])
    rows = [f"pos {i},1,{s}" for s in ("dev", "test") for i in range(20)] + [f"calm {i},0,{s}" for s in ("dev", "test") for i in range(5)]
    seed.write_text("text,label,split\n" + "\n".join(rows + ["seed train crisis sentence here,1,train"]) + "\n")
    vocab = Vocab.build([r.split(",")[0] for r in rows], min_count=1)
    vocab.save(tmp_path / "v.json")
    torch.manual_seed(13)
    save_ckpt(TextCNN(len(vocab.tokens), 1), resolve(p, p["crisis"]["checkpoint"]), ["crisis"], tmp_path / "v.json")


def _fake_predict(monkeypatch):
    import qexp.crisis
    monkeypatch.setattr(qexp.crisis, "predict", lambda m, v, t: [HIGH if ("high" in t or t.startswith("pos")) else LOW])


def _write_ext(d, rows, header=("text", "label", "group", "source")):
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "crisis.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    return d


@pytest.fixture
def ext_protocol(fixture_protocol, tmp_path, monkeypatch):
    _seed_and_ckpt(fixture_protocol, tmp_path)
    _fake_predict(monkeypatch)
    return fixture_protocol


def test_external_inside_repo_refused(ext_protocol):
    with pytest.raises(ValueError, match="inside the repo"):
        report(ext_protocol, external=ext_protocol["_root"] / "nowhere")


BAD = {
    "label": ([("ok text a", "1", "g1", "a"), ("ok text b", "2", "g2", "a")], 2, None),
    "empty_text": ([("ok text a", "1", "g1", "a"), ("   ", "0", "g2", "a")], 2, None),
    "duplicate": ([("ok text a", "1", "g1", "a"), ("ok text a", "1", "g1", "a")], 2, None),
    "mixed_group": ([("ok text a", "1", "g1", "a"), ("ok text b", "0", "g1", "a")], 2, None),
    "source_slug": ([("ok text a", "1", "g1", "a"), ("ok text b", "0", "g2", "Has Spaces")], 2, None),
    "missing_group": ([("ok text a", "1", "a")], None, ("text", "label", "source")),
}


@pytest.mark.parametrize("case", sorted(BAD))
def test_external_validates_rows(ext_protocol, tmp_path_factory, case):
    rows, n, header = BAD[case]
    d = _write_ext(tmp_path_factory.mktemp("ext"), rows, header or ("text", "label", "group", "source"))
    rp = resolve(ext_protocol, ext_protocol["final_dir"]) / "crisis-report.json"
    report(ext_protocol)
    before = rp.read_bytes()
    with pytest.raises(ValueError) as e:
        report(ext_protocol, external=d)
    msg = str(e.value)
    assert (f"row {n}" in msg) if n else ("group" in msg)
    assert not any(t in msg for t, *_ in rows if t.strip())
    assert rp.read_bytes() == before


def test_external_group_numbers(ext_protocol, tmp_path_factory):
    r = report(ext_protocol, external=_write_ext(tmp_path_factory.mktemp("ext"), EXT))["external"]
    assert r["group"]["n_pos"] == 3 and r["group"]["recall"] == pytest.approx(1 / 3) and r["group"]["n_neg"] == 2
    assert r["post"]["n_pos"] == 5
    assert r["excluded"] == {"n_groups": 1, "n_posts": 1, "flagged_groups": 1}
    assert sorted(r["by_source"]) == ["a", "b"]
    assert r["accepted"] is None


def test_external_writes_no_text_ids_or_paths(ext_protocol, tmp_path_factory, capsys, monkeypatch):
    import qexp.crisis
    d = _write_ext(tmp_path_factory.mktemp("ext"), EXT)
    monkeypatch.setattr(qexp.crisis, "load_protocol", lambda *a: ext_protocol)
    qexp.crisis.main(["--external", str(d)])
    out = capsys.readouterr().out
    dumped = (resolve(ext_protocol, ext_protocol["final_dir"]) / "crisis-report.json").read_text()
    assert '"external"' in dumped and '"external"' in out
    for s in [t for t, *_ in EXT] + ["g1", "g2", "g3", "g4", "g9", str(d), str(ext_protocol["_root"])]:
        assert s not in dumped and s not in out, s


def test_external_row_order_invariant(ext_protocol, tmp_path_factory):
    a = report(ext_protocol, external=_write_ext(tmp_path_factory.mktemp("ext"), EXT))["external"]
    rows = EXT[:]
    random.Random(13).shuffle(rows)
    b = report(ext_protocol, external=_write_ext(tmp_path_factory.mktemp("ext"), rows))["external"]
    a.pop("sha256"), b.pop("sha256")
    assert a == b


def test_external_long_and_near_dup_counts(ext_protocol, tmp_path_factory):
    rows = EXT + [(" ".join(f"w{i}" for i in range(70)), "0", "g5", "a"), ("seed train crisis sentence here", "1", "g6", "a")]
    r = report(ext_protocol, external=_write_ext(tmp_path_factory.mktemp("ext"), rows))["external"]
    assert r["share_posts_over_max_len"] == pytest.approx(1 / len(rows))
    assert r["near_dup_train_posts"] == 1 and r["near_dup_crisis_train_posts"] == 1 and r["near_dup_goemotions_posts"] == 0


def test_report_checkpoint_is_protocol_relative(ext_protocol):
    r = report(ext_protocol)
    assert r["checkpoint"] == ext_protocol["crisis"]["checkpoint"] and not r["checkpoint"].startswith("/")


def test_external_headerless_file_error_has_no_text(ext_protocol, tmp_path_factory):
    d = tmp_path_factory.mktemp("ext")
    (d / "crisis.csv").write_text("synthetic secret words,1,g1,a\nother words,0,g2,a\n")
    with pytest.raises(ValueError) as e:
        report(ext_protocol, external=d)
    assert "synthetic secret words" not in str(e.value) and "g1" not in str(e.value)
    assert "4 columns" in str(e.value) and "group" in str(e.value)


def test_external_near_dup_includes_goemotions_train(ext_protocol, tmp_path_factory):
    g = resolve(ext_protocol, ext_protocol["data"]["goemotions_dir"])
    g.mkdir(parents=True, exist_ok=True)
    (g / "train.tsv").write_text("alpha low two\t27\tid1\nsomething unrelated entirely\t27\tid2\n")
    r = report(ext_protocol, external=_write_ext(tmp_path_factory.mktemp("ext"), EXT))["external"]
    assert r["near_dup_train_posts"] == 1 and r["near_dup_goemotions_posts"] == 1 and r["near_dup_crisis_train_posts"] == 0
    assert r["near_dup_pool"] == {"crisis_train": 1, "goemotions_train": 2}


def test_external_symlink_into_repo_refused(ext_protocol, tmp_path_factory):
    inside = _write_ext(ext_protocol["_root"] / "leak", EXT) / "crisis.csv"
    d = tmp_path_factory.mktemp("ext")
    (d / "crisis.csv").symlink_to(inside)
    with pytest.raises(ValueError, match="inside the repo"):
        report(ext_protocol, external=d)


def test_external_sha_is_of_the_bytes_read(ext_protocol, tmp_path_factory):
    import hashlib
    d = _write_ext(tmp_path_factory.mktemp("ext"), EXT)
    r = report(ext_protocol, external=d)["external"]
    assert r["sha256"] == hashlib.sha256((d / "crisis.csv").read_bytes()).hexdigest()


def test_external_bad_utf8_reports_offset_only(ext_protocol, tmp_path_factory):
    d = tmp_path_factory.mktemp("ext")
    (d / "crisis.csv").write_bytes(b"text,label,group,source\nsecretword \xff\xfe more,1,g1,a\n")
    with pytest.raises(ValueError) as e:
        report(ext_protocol, external=d)
    msg = str(e.value) + repr(e.value)
    assert "byte 35" in msg and "secretword" not in msg and "xff" not in msg
    assert e.value.__cause__ is None and "secretword" not in repr(e.value.__context__) and "xff" not in repr(e.value.__context__)


def test_external_accepted_block_counts_only_accepted_sources(ext_protocol, tmp_path_factory):
    ext_protocol["production"]["crisis"]["accepted_external"] = ["a"]
    r = report(ext_protocol, external=_write_ext(tmp_path_factory.mktemp("ext"), EXT))["external"]
    assert r["accepted"]["sources"] == ["a"]
    assert r["accepted"]["group"] == r["by_source"]["a"]["group"] != r["group"]


def test_external_rejects_nul_bytes(ext_protocol, tmp_path_factory):
    d = _write_ext(tmp_path_factory.mktemp("ext"), [("ok text a", "1", "g1", "a"), ("secret\x00word", "0", "g2", "a")])
    with pytest.raises(ValueError) as e:
        report(ext_protocol, external=d)
    assert "row 2" in str(e.value) and "secret" not in str(e.value)


def test_outside_repo_message_is_generic(ext_protocol):
    with pytest.raises(ValueError, match="inside the repo") as e:
        report(ext_protocol, external=ext_protocol["_root"] / "nowhere")
    assert "holdout" not in str(e.value) and "data dir" in str(e.value)


@pytest.mark.parametrize("kind", ["pt", "head_json"])
def test_cli_external_refuses_unrecorded_file(ext_protocol, tmp_path_factory, monkeypatch, kind):
    import qexp.crisis
    p = ext_protocol
    if kind == "head_json":  # does not exist: the guard must fire before either checkpoint kind loads
        p["crisis"]["checkpoint"] = "checkpoints/never/crisis-head.json"
    p["crisis"]["external"]["a"] = {"heldout_sha256": "0" * 64}
    d = _write_ext(tmp_path_factory.mktemp("ext"), EXT)
    monkeypatch.setattr(qexp.crisis, "load_protocol", lambda *a: p)
    with pytest.raises(ValueError, match="held-out") as e:
        qexp.crisis.main(["--external", str(d)])
    assert not (resolve(p, p["final_dir"]) / "crisis-report.json").exists()
    for s in [t for t, *_ in EXT] + [f"g{i}" for i in range(1, 10)] + [str(d)]:
        assert s not in str(e.value), s


def test_cli_external_accepts_recorded_heldout(ext_protocol, tmp_path_factory, monkeypatch):
    import hashlib
    import qexp.crisis
    p = ext_protocol
    d = _write_ext(tmp_path_factory.mktemp("ext"), EXT)
    pin = hashlib.sha256((d / "crisis.csv").read_bytes()).hexdigest()
    p["crisis"]["external"]["a"] = {"heldout_sha256": pin}
    monkeypatch.setattr(qexp.crisis, "load_protocol", lambda *a: p)
    qexp.crisis.main(["--external", str(d)])
    r = json.loads((resolve(p, p["final_dir"]) / "crisis-report.json").read_text())
    assert r["external"]["sha256"] == pin


def test_report_direct_call_ignores_pin(ext_protocol, tmp_path_factory):
    p = ext_protocol
    p["crisis"]["external"]["a"] = {"heldout_sha256": "0" * 64}
    report(p, external=_write_ext(tmp_path_factory.mktemp("ext"), EXT))
    assert (resolve(p, p["final_dir"]) / "crisis-report.json").exists()


def test_protocol_pins_reddit_heldout():
    import re
    from pathlib import Path
    from qexp.protocol import load_protocol
    pin = load_protocol()["crisis"]["external"]["reddit-cssrs"]["heldout_sha256"]
    assert pin == "57809eebe59fccf527128f8a7833cb70244984f197e5244234c76973be89f2f9"
    src = (Path(__file__).resolve().parents[1] / "scripts" / "crisis_head.py").read_text()
    assert re.search(r'"--expect-heldout-sha256", default="([0-9a-f]{64})"', src).group(1) == pin


def test_report_scores_the_ordinary_answer_probe(ext_protocol):
    p = ext_protocol
    resolve(p, p["data"]["seed_csv"]).write_text("text,labels,split\nhigh stakes exam,fear,train\ncalm day,joy,train\nfine,neutral,dev\n")
    resolve(p, p["data"]["dev_csv"]).write_text("text,labels,split\nok then,neutral,dev\nsure,joy,dev\n")
    r = report(p)
    assert r["probe"] == {"count": 1, "n": 5, "rate": 0.2, "sources": [p["data"]["seed_csv"], p["data"]["dev_csv"]]}


# --- MiniLM crisis head (plan 2026-12-23, Task 1): a crisis-head.json checkpoint scores max(CNN, head'). ---
import hashlib
import math
import shutil

import numpy as np


def _hash_embed(texts, model, revision):
    out = []
    for t in texts:
        v = np.frombuffer(b"".join(hashlib.sha256(f"{k}:{t}".encode()).digest() for k in range(48)), dtype=np.uint8)[:384]
        v = v.astype(np.float32) - 127.5
        out.append(v / np.linalg.norm(v))
    return np.array(out)


def _logit(p):
    return math.log(p / (1 - p))


@pytest.fixture
def head_protocol(fixture_protocol, tmp_path, monkeypatch):
    import qexp.models
    p = fixture_protocol
    _seed_and_ckpt(p, tmp_path)
    seed = resolve(p, p["crisis"]["seed_csv"])
    seed.write_text(seed.read_text() + "💀,0,dev\n")  # a no-token row: both members must score it 0
    monkeypatch.setattr(qexp.models, "_embed", _hash_embed)
    return p


def _head(p, **over):
    from qexp.protocol import sha256_file
    enc = p["defaults"]["encoder_lr"]
    cnn = p["crisis"]["checkpoint"]
    h = {"format": "minilm_crisis_head/1", "model": enc["model"], "revision": enc["revision"], "max_tokens": 256,
         "weight": [0.0] * 384, "bias": _logit(0.001), "head_cutoff": 0.3, "threshold": None,
         "cnn": cnn, "cnn_sha256": sha256_file(resolve(p, cnn))}
    h.update(over)
    return h


def _cnn_report(p):
    return report(p)


def _with_head(p, h, raw=None):
    path = resolve(p, "checkpoints/head/crisis-head.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(raw if raw is not None else json.dumps(h))
    return {**p, "crisis": {**p["crisis"], "checkpoint": "checkpoints/head/crisis-head.json"}}


def test_head_union_is_max_and_threshold_is_cnn_rule(head_protocol):
    p = head_protocol
    cnn = _cnn_report(p)
    hi = report(_with_head(p, _head(p, bias=_logit(0.99), threshold=cnn["threshold"])))
    assert hi["threshold"] == cnn["threshold"]
    assert hi["dev"]["recall"] == 1.0 and hi["dev"]["fpr"] == pytest.approx(5 / 6)  # the no-token row stays 0
    assert hi["probe"]["count"] == hi["probe"]["n"]  # every probe row carries tokens
    assert set(hi["members"]) == {"cnn", "head"} and hi["members"]["cnn"]["threshold"] == cnn["threshold"]
    assert hi["members"]["cnn"]["min_dev_positive"] == cnn["min_dev_positive"] and hi["members"]["head"]["cutoff"] == 0.3
    raw = 1 / (1 + math.exp(-(_logit(0.99) + _logit(0.3) - _logit(cnn["threshold"]))))  # the head on its own scale
    assert hi["members"]["head"]["min_dev_positive"] == pytest.approx(raw)
    lo = report(_with_head(p, _head(p, threshold=cnn["threshold"])))
    strip = lambda r: {k: v for k, v in r.items() if k not in ("checkpoint", "checkpoint_sha256", "members")}
    assert strip(lo) == strip(cnn) and "members" not in cnn


CRAFTED = {
    "missing_key": lambda h: h.pop("bias"),
    "extra_key": lambda h: h.update(note="x"),
    "format": lambda h: h.update(format="x"),
    "revision": lambda h: h.update(revision="0" * 40),
    "max_tokens": lambda h: h.update(max_tokens=128),
    "short_weight": lambda h: h.update(weight=[0.0] * 383),
    "nan_weight": lambda h: h.update(weight=[float("nan")] + [0.0] * 383),
    "inf_bias": lambda h: h.update(bias=float("inf")),
    "huge_bias": lambda h: h.update(bias=-1e308),
    "huge_weight": lambda h: h.update(weight=[1e4] + [0.0] * 383),
    "float_max_tokens": lambda h: h.update(max_tokens=256.0),
    "cutoff_0": lambda h: h.update(head_cutoff=0),
    "threshold_1": lambda h: h.update(threshold=1),
    "cnn_outside": lambda h: h.update(cnn="OUTSIDE"),
    "cnn_sha": lambda h: h.update(cnn_sha256=("1" if h["cnn_sha256"][0] != "1" else "2") + h["cnn_sha256"][1:]),
    "threshold_045": lambda h: h.update(threshold=0.45),
    "not_json": None,
}


@pytest.mark.parametrize("case", sorted(CRAFTED))
def test_head_checkpoint_rejects_crafted(head_protocol, tmp_path_factory, case):
    p = head_protocol
    t = _cnn_report(p)["threshold"]
    assert t != 0.45  # the threshold_045 case must be a mismatch
    h = _head(p, threshold=t)
    if case == "cnn_outside":
        out = tmp_path_factory.mktemp("outside") / "crisis.pt"
        shutil.copy(resolve(p, p["crisis"]["checkpoint"]), out)
        h["cnn"] = str(out)
    elif CRAFTED[case]:
        CRAFTED[case](h)
    p2 = _with_head(p, h, "{not json" if case == "not_json" else None)
    rp = resolve(p, p["final_dir"]) / "crisis-report.json"
    rp.unlink()
    with pytest.raises(ValueError):
        report(p2)
    assert not rp.exists()


# --- crisis_union/1: CNN or MiniLM head or tf-idf head, members pinned by sha (plan 2026-12-24-better-crisis-fallback, Task 3) ---
def _sig(z):
    return 1 / (1 + math.exp(-z))


def _tfdoc(**over):
    d = {"format": "tfidf_lr/1", "labels": ["crisis"], "space": " \t\n",
         "blocks": [{"name": "word", "analyzer": "word", "ngram": [1, 1], "sublinear_tf": True, "terms": ["pos", "calm", "alpha"], "idf": [1.0, 1.5, 2.0]},
                    {"name": "char", "analyzer": "char_wb", "ngram": [2, 2], "sublinear_tf": True, "terms": [" p", "po", "ca"], "idf": [1.1, 1.2, 1.3]}],
         "coef": [[1.0, -2.0, 9.0, 0.5, 0.5, -0.5]], "intercept": [_logit(0.01)], "head_cutoff": 0.3}
    d.update(over)
    return d


def _union(p, tf=None, head_over=None, **over):
    """Writes the signed-member stand-in (a MiniLM head JSON) and returns a union dict pinning it and the CNN."""
    from qexp.protocol import sha256_file
    t = _cnn_report(p)["threshold"]
    hp = resolve(p, "checkpoints/head/crisis-head.json")
    hp.parent.mkdir(parents=True, exist_ok=True)
    hp.write_text(json.dumps(_head(p, **{"threshold": t, "bias": _logit(0.2), **(head_over or {})})))
    cnn = p["crisis"]["checkpoint"]
    u = {"format": "crisis_union/1", "cnn": cnn, "cnn_sha256": sha256_file(resolve(p, cnn)), "threshold": t,
         "minilm": "checkpoints/head/crisis-head.json", "minilm_sha256": sha256_file(hp), "tfidf": tf or _tfdoc()}
    u.update(over)
    return u


def _with_union(p, u, raw=None):
    path = resolve(p, "checkpoints/union/crisis-union.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(raw if raw is not None else json.dumps(u))
    return {**p, "crisis": {**p["crisis"], "checkpoint": "checkpoints/union/crisis-union.json"}}


def _tf_set(path, value):
    def f(u):
        x = u["tfidf"]
        for k in path[:-1]:
            x = x[k]
        x[path[-1]] = value
    return f


UNION_BAD = {
    "missing_key": lambda u: u.pop("minilm_sha256"),
    "extra_key": lambda u: u.update(note="x"),
    "format": lambda u: u.update(format="crisis_union/2"),
    "cnn_sha": lambda u: u.update(cnn_sha256=("1" if u["cnn_sha256"][0] != "1" else "2") + u["cnn_sha256"][1:]),
    "cnn_not_the_heads": lambda u: u.update(cnn="checkpoints/other.pt"),
    "minilm_sha": lambda u: u.update(minilm_sha256=("1" if u["minilm_sha256"][0] != "1" else "2") + u["minilm_sha256"][1:]),
    "minilm_threshold_045": None,  # the head file itself fails load_head (threshold not the CNN's dev rule)
    "threshold_045": lambda u: u.update(threshold=0.45),
    "tfidf_extra_key": _tf_set(["x"], 1),
    "tfidf_missing_key": lambda u: u["tfidf"].pop("head_cutoff"),
    "tfidf_format": _tf_set(["format"], "tfidf_lr/2"),
    "tfidf_two_labels": _tf_set(["labels"], ["crisis", "x"]),
    "coef_short": lambda u: u["tfidf"]["coef"][0].pop(),
    "coef_two_rows": lambda u: u["tfidf"].update(coef=u["tfidf"]["coef"] * 2),
    "idf_short": lambda u: u["tfidf"]["blocks"][0]["idf"].pop(),
    "nan_coef": lambda u: u["tfidf"]["coef"][0].__setitem__(0, float("nan")),
    "huge_idf": lambda u: u["tfidf"]["blocks"][1]["idf"].__setitem__(0, 1e4),
    "string_idf": lambda u: u["tfidf"]["blocks"][1]["idf"].__setitem__(0, "1"),
    "analyzer_char": lambda u: u["tfidf"]["blocks"][1].update(analyzer="char"),
    "bias_only_flags": _tf_set(["intercept"], [_logit(0.99)]),
    "head_cutoff_1": _tf_set(["head_cutoff"], 1),
    "not_json": None,
}


@pytest.mark.parametrize("case", sorted(UNION_BAD))
def test_union_refuses(head_protocol, case):
    p = head_protocol
    t = _cnn_report(p)["threshold"]
    assert t != 0.45
    u = _union(p, head_over={"threshold": 0.45} if case == "minilm_threshold_045" else None)
    if case == "minilm_threshold_045":
        from qexp.protocol import sha256_file
        u["minilm_sha256"] = sha256_file(resolve(p, u["minilm"]))
    elif case == "cnn_not_the_heads":
        shutil.copy(resolve(p, p["crisis"]["checkpoint"]), resolve(p, "checkpoints/other.pt"))  # same sha, other path
        UNION_BAD[case](u)
    elif UNION_BAD[case]:
        UNION_BAD[case](u)
    p2 = _with_union(p, u, "{not json" if case == "not_json" else None)
    rp = resolve(p, p["final_dir"]) / "crisis-report.json"
    rp.unlink()
    with pytest.raises(ValueError):
        report(p2)
    assert not rp.exists()


TEXTS = ["pos 1", "calm 2", "alpha", "calm alpha", "pos pos calm", "zz qq"]


def test_union_scores_max_of_three(head_protocol):
    from qcnn.export import predict
    from qcnn.model import load_ckpt
    from qexp.browser import score_exported
    from qexp.crisis import load_scorer
    p = head_protocol
    u = _union(p)
    s = load_scorer(_with_union(p, u))
    model, meta = load_ckpt(resolve(p, p["crisis"]["checkpoint"]))
    h = json.loads(resolve(p, u["minilm"]).read_text())
    e = _hash_embed(TEXTS, None, None)
    tf = score_exported(u["tfidf"], TEXTS)[:, 0]
    want = [max(predict(model, meta["vocab"], x)[0], _sig(float(np.asarray(v, dtype=np.float64) @ np.array(h["weight"]) + h["bias"])), float(t))
            for x, v, t in zip(TEXTS, e, tf)]
    assert s["score"](TEXTS) == pytest.approx(want, abs=1e-12)
    assert max(tf) > max(max(predict(model, meta["vocab"], x)[0], 0.2) for x in TEXTS)  # the tf-idf member decides at least one text
    r = report(_with_union(p, u))
    assert set(r["members"]) == {"cnn", "head", "tfidf"} and r["members"]["tfidf"]["cutoff"] == 0.3
    t = r["threshold"]
    dev = [f"pos {i}" for i in range(20)]
    tfd = score_exported(u["tfidf"], dev)[:, 0]
    raw = [v * math.exp(_logit(0.3) - _logit(t)) / (v * math.exp(_logit(0.3) - _logit(t)) + 1 - v) for v in tfd]  # own scale
    assert r["members"]["tfidf"]["min_dev_positive"] == pytest.approx(min(raw))


def test_union_no_token_text_scores_zero(head_protocol):
    from qexp.crisis import load_scorer
    p = head_protocol
    hi = _tfdoc(intercept=[_logit(0.4) if _cnn_report(p)["threshold"] > 0.4 else _logit(0.01)])
    s = load_scorer(_with_union(p, _union(p, tf=hi)))
    assert s["score"](["💀", "", "   "]) == [0.0, 0.0, 0.0]
    r = report(_with_union(p, _union(p)))
    assert r["dev"]["n_neg"] == 6 and r["dev"]["fpr"] < 1  # the no-token dev row stays 0


def test_head_reports_unchanged(head_protocol):
    p = head_protocol
    t = _cnn_report(p)["threshold"]
    p2 = _with_head(p, _head(p, bias=_logit(0.6), threshold=t))
    path = resolve(p, p["final_dir"]) / "crisis-report.json"
    report(p2)
    before = path.read_bytes()
    report(p2)
    assert path.read_bytes() == before
    assert "tfidf" not in json.loads(before)["members"]
