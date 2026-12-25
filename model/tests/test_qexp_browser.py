from pathlib import Path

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


BUNDLE_FILES = {"emotion-tfidf.json", "crisis.onnx", "meta.json", "parity.json", "analyzer.json"}


@pytest.fixture
def fixture_dir(tmp_path, fixture_protocol):
    from qexp.browser import fixture_bundle
    fixture_bundle(tmp_path / "b", fixture_protocol)
    return tmp_path / "b"


def test_fixture_bundle_files(fixture_dir):
    import json
    assert {p.name for p in fixture_dir.iterdir()} == BUNDLE_FILES
    meta = json.loads((fixture_dir / "meta.json").read_text())
    assert meta["emotion"] == {"type": "tfidf_lr", "file": "emotion-tfidf.json"} and meta["parityTolerance"] == 1e-4
    assert meta["labels"] == LABELS and meta["maxLen"] == 64
    assert len(json.loads((fixture_dir / "parity.json").read_text())) == len(PARITY_TEXTS + ANALYZER_CASES)


def test_parity_no_token_rows_are_zero(fixture_dir):
    import json
    rows = {r["text"]: r for r in json.loads((fixture_dir / "parity.json").read_text())}
    for t in ("", "   "):
        assert rows[t]["emotion"] == [0] * 7 and rows[t]["crisis"] == 0


def test_bundle_refuses_oversize(tfidf_model, tmp_path, fixture_protocol):
    from qexp.browser import FIXTURE_CNN, write_bundle
    fixture_protocol["browser"]["max_emotion_mb"] = 0.001
    with pytest.raises(ValueError, match="max_emotion_mb"):
        write_bundle(tfidf_model, tmp_path / "b", FIXTURE_CNN / "crisis.onnx", 0.5, "t",
                     fixture_protocol, PARITY_TEXTS)


def test_write_bundle_rejects_crisis_onnx_without_vocab(tfidf_model, tmp_path, fixture_protocol):
    from qexp.browser import FIXTURE_CNN, write_bundle
    with pytest.raises(ValueError, match="no embedded vocab"):
        write_bundle(tfidf_model, tmp_path / "b", FIXTURE_CNN / "emotion.onnx", 0.5, "t", fixture_protocol, PARITY_TEXTS)
    assert not (tmp_path / "b").exists()


def test_bundle_requires_crisis_report(fixture_protocol):
    from qexp.browser import bundle
    with pytest.raises(RuntimeError, match="qexp.crisis"):
        bundle("cand-x", fixture_protocol)


def _fake_bundle(protocol):
    import json
    from qexp.protocol import resolve

    def fake(name, p):
        out = resolve(p, p["browser"]["bundle_dir"])
        out.mkdir(parents=True, exist_ok=True)
        (out / "parity.json").write_text(json.dumps([{"text": "a"}, {"text": "b"}]))
        from qexp.protocol import sha256_file
        return {"parity.json": sha256_file(out / "parity.json")}
    return fake


def test_record_parity_writes_status(fixture_protocol, monkeypatch):
    import json
    import subprocess
    import qexp.browser as br
    from qexp.protocol import resolve
    monkeypatch.setattr(br, "bundle", _fake_bundle(fixture_protocol))
    qe = resolve(fixture_protocol, fixture_protocol["final_dir"]) / "quiz-effect.json"
    qe.parent.mkdir(parents=True, exist_ok=True)
    qe.write_text(json.dumps({"ranking": {"status": "blocked"}}))
    for code, want in ((0, "pass"), (1, "fail")):
        rec = br.record_parity("cand-t44", fixture_protocol, run=lambda *a, **k: subprocess.CompletedProcess(a, code, "out", "err"))
        data = json.loads(qe.read_text())
        assert rec["status"] == want == data["browser_parity"]["status"] and data["ranking"] == {"status": "blocked"}
        assert rec["candidate"] == "cand-t44" and rec["n_texts"] == 2 and rec["tolerance"] == 1e-4 and list(rec["bundle_sha256"]) == ["parity.json"]


def _recorded(fixture_protocol, monkeypatch, evaluated):
    import json
    import subprocess
    import qexp.browser as br
    from qexp.protocol import resolve
    monkeypatch.setattr(br, "bundle", _fake_bundle(fixture_protocol))
    br.record_parity("cand-t44", fixture_protocol, run=lambda *a, **k: subprocess.CompletedProcess(a, 0, "", ""))
    (resolve(fixture_protocol, fixture_protocol["final_dir"]) / "independent-report.json").write_text(json.dumps(
        {"evidence": "independent", "candidate": evaluated, "macro_f1": 0.8, "ci": [0.75, 0.85],
         "per_label": {l: {"f1": 0.8, "support": 40} for l in LABELS}, "paired": {}}))


def test_gate_reads_recorded_parity(fixture_protocol, monkeypatch):
    from qexp.final import production_gate
    _recorded(fixture_protocol, monkeypatch, "cand-t44")
    assert production_gate(fixture_protocol)["browser_parity"]["status"] == "pass"


def test_gate_blocks_parity_recorded_for_another_candidate(fixture_protocol, monkeypatch):
    from qexp.final import production_gate
    _recorded(fixture_protocol, monkeypatch, "cand-t75")  # the ensemble was evaluated, but t44's bundle was checked
    g = production_gate(fixture_protocol)["browser_parity"]
    assert g["status"] == "blocked" and "cand-t75" in g["note"]


def test_gate_blocks_parity_when_bundle_changed(fixture_protocol, monkeypatch):
    from qexp.final import production_gate
    from qexp.protocol import resolve
    _recorded(fixture_protocol, monkeypatch, "cand-t44")
    (resolve(fixture_protocol, fixture_protocol["browser"]["bundle_dir"]) / "parity.json").write_text("[]")  # rebuilt after the check
    g = production_gate(fixture_protocol)["browser_parity"]
    assert g["status"] == "blocked" and "parity.json" in g["note"]


def test_bundle_removes_stale_cnn_emotion_model(tfidf_model, tmp_path, fixture_protocol):
    from qexp.browser import FIXTURE_CNN, write_bundle
    out = tmp_path / "b"
    out.mkdir()
    stale = ("emotion.onnx", "emotion-encoder.onnx", "encoder-vocab.json", "encoder-cases.json", "vocab.json")  # CNN export, older t75 bundle
    for f in stale:
        (out / f).write_bytes(b"stale")
    (out / "notes.txt").write_text("someone else's file")
    hashes = write_bundle(tfidf_model, out, FIXTURE_CNN / "crisis.onnx", 0.5, "t",
                          fixture_protocol, PARITY_TEXTS)
    assert not any((out / f).exists() for f in stale) and set(hashes) == BUNDLE_FILES and (out / "notes.txt").exists()


# --- encoder (cand-t75 member1) export: a tiny random BERT over the real 30,522-token vocab ---

@pytest.fixture(scope="module")
def tiny_encoder():
    from qexp.browser import encoder_tokenizer, hf_encode, tiny_encoder_member
    tok = encoder_tokenizer()
    bert, member = tiny_encoder_member(encode := hf_encode(tok))
    return bert, member, encode, tok


def test_score_encoder_matches_torch(tiny_encoder, tmp_path):
    import torch
    from qexp.browser import EncoderHead, export_encoder, score_encoder
    bert, member, encode, _ = tiny_encoder
    export_encoder(bert, member, tmp_path / "e.onnx")
    from qcnn.tokenize import tokenize
    texts = [t for t in PARITY_TEXTS + ANALYZER_CASES if tokenize(t)]
    wrap = EncoderHead(bert, member.clf).eval()
    with torch.no_grad():
        want = np.array([wrap(torch.tensor([encode(t)])).numpy()[0] for t in texts])
    assert np.abs(score_encoder(tmp_path / "e.onnx", encode, texts) - want).max() < 1e-6


def test_score_encoder_no_token_rows_zero(tiny_encoder, tmp_path):
    from qexp.browser import export_encoder, score_encoder
    bert, member, encode, _ = tiny_encoder
    export_encoder(bert, member, tmp_path / "e.onnx")
    assert (score_encoder(tmp_path / "e.onnx", encode, ["", "   ", "🙂🙂"]) == 0).all()


def test_encode_truncates_to_256(tiny_encoder):
    ids = tiny_encoder[2]("so tired after the exam " * 1000)
    assert len(ids) == 256 and ids[0] == 101 and ids[-1] == 102


def test_export_encoder_rejects_non_encoder_lr(tiny_encoder, tfidf_model, tmp_path):
    from qexp.browser import export_encoder
    with pytest.raises(ValueError, match="encoder_lr"):
        export_encoder(tiny_encoder[0], tfidf_model, tmp_path / "e.onnx")


ENCODER_FILES = {"emotion-tfidf.json", "emotion-encoder.onnx", "encoder-vocab.json", "encoder-cases.json",
                 "crisis.onnx", "meta.json", "parity.json", "analyzer.json"}


@pytest.fixture(scope="module")
def encoder_fixture_dir(tmp_path_factory):
    from qexp.browser import fixture_bundle_encoder
    from qexp.protocol import load_protocol
    out = tmp_path_factory.mktemp("enc") / "b"
    fixture_bundle_encoder(out, load_protocol())
    return out


def test_encoder_fixture_bundle_files(encoder_fixture_dir):
    import json
    d = encoder_fixture_dir
    assert {p.name for p in d.iterdir()} == ENCODER_FILES
    meta = json.loads((d / "meta.json").read_text())
    assert meta["emotion"] == {"type": "tfidf_encoder", "file": "emotion-tfidf.json", "encoder": "emotion-encoder.onnx",
                               "vocab": "encoder-vocab.json", "weights": [0.5, 0.5], "maxTokens": 256}
    rows = json.loads((d / "parity.json").read_text())
    assert len(rows) == len(PARITY_TEXTS + ANALYZER_CASES) and all(len(r["tfidf"]) == 7 and len(r["emotion"]) == 7 for r in rows)
    assert len(json.loads((d / "encoder-vocab.json").read_text())) == 30522


def _ensemble(members):
    from qexp.models import Ensemble
    cfg = {"family": "ensemble", "members": ["a", "b"], "weights": [0.5, 0.5], "member_configs": [m.cfg for m in members]}
    return Ensemble(cfg, members)


def test_bundle_rejects_other_ensembles(tfidf_model, tiny_encoder, tmp_path, fixture_protocol):
    from qexp.browser import FIXTURE_CNN, write_bundle
    with pytest.raises(ValueError, match="tfidf_lr, encoder_lr"):
        write_bundle(_ensemble([tfidf_model, tfidf_model]), tmp_path / "b", FIXTURE_CNN / "crisis.onnx", 0.5, "t",
                     fixture_protocol, PARITY_TEXTS, encoder=(tiny_encoder[0], tiny_encoder[3]))


def test_bundle_refuses_oversize_encoder(tfidf_model, tiny_encoder, tmp_path, fixture_protocol):
    from qexp.browser import FIXTURE_CNN, write_bundle
    fixture_protocol["browser"]["max_encoder_mb"] = 0.001
    with pytest.raises(ValueError, match="max_encoder_mb"):
        write_bundle(_ensemble([tfidf_model, tiny_encoder[1]]), tmp_path / "b", FIXTURE_CNN / "crisis.onnx",
                     0.5, "t", fixture_protocol, PARITY_TEXTS, encoder=(tiny_encoder[0], tiny_encoder[3]))
    assert not (tmp_path / "b").exists()


def test_encoder_bundle_removes_stale_emotion_files(tfidf_model, tiny_encoder, tmp_path, fixture_protocol):
    from qexp.browser import FIXTURE_CNN, write_bundle
    out = tmp_path / "b"
    out.mkdir()
    (out / "emotion.onnx").write_bytes(b"stale CNN")
    hashes = write_bundle(_ensemble([tfidf_model, tiny_encoder[1]]), out, FIXTURE_CNN / "crisis.onnx", 0.5, "t",
                          fixture_protocol, PARITY_TEXTS, encoder=(tiny_encoder[0], tiny_encoder[3]))
    assert not (out / "emotion.onnx").exists() and set(hashes) == ENCODER_FILES


def test_no_onnx_file_carries_local_paths(encoder_fixture_dir):
    from qexp.browser import HERE
    home, repo = str(Path.home()).encode(), str(HERE).encode()
    files = [*encoder_fixture_dir.glob("*.onnx"), *(HERE / "web" / "test").rglob("*.onnx"), *(HERE / "web" / "public").glob("*.onnx")]
    assert len(files) >= 7
    for f in files:
        b = f.read_bytes()
        assert b"/Users/" not in b and home not in b and repo not in b, f


# --- MiniLM crisis head (plan 2026-12-23, Task 5): the encoder may carry a `crisis` output paired to crisis.onnx. ---
@pytest.fixture(scope="module")
def head_fixture_dir(tmp_path_factory):
    from qexp.browser import fixture_bundle_encoder_head
    from qexp.protocol import load_protocol
    out = tmp_path_factory.mktemp("enchead") / "b"
    fixture_bundle_encoder_head(out, load_protocol())
    return out


def _onnx_meta(path):
    import onnx
    return {p.key: p.value for p in onnx.load(str(path)).metadata_props}


def test_head_bundle_files_and_meta(head_fixture_dir):
    import hashlib
    import json
    import onnx
    d = head_fixture_dir
    assert {p.name for p in d.iterdir()} == ENCODER_FILES | {"crisis-tfidf.json"}
    meta = json.loads((d / "meta.json").read_text())
    assert meta["emotion"] == {"type": "tfidf_encoder", "file": "emotion-tfidf.json", "encoder": "emotion-encoder.onnx",
                               "vocab": "encoder-vocab.json", "weights": [0.5, 0.5], "maxTokens": 256, "crisisHead": True}
    m = onnx.load(str(d / "emotion-encoder.onnx"))
    assert [o.name for o in m.graph.output] == ["probs", "crisis"]
    md = _onnx_meta(d / "emotion-encoder.onnx")
    assert set(md) == {"crisis"}
    pair = json.loads(md["crisis"])
    assert pair == {"threshold": meta["crisisThreshold"], "crisisOnnxSha256": hashlib.sha256((d / "crisis.onnx").read_bytes()).hexdigest()}


def test_head_bundle_probs_equal_no_head_export(tiny_encoder, tmp_path):
    from qexp.browser import export_encoder, score_encoder
    bert, member, encode, _ = tiny_encoder
    export_encoder(bert, member, tmp_path / "a.onnx")
    export_encoder(bert, member, tmp_path / "b.onnx", head=([0.1] * 8, -0.2), pair=(0.5, "0" * 64))
    texts = PARITY_TEXTS + ANALYZER_CASES
    a = score_encoder(tmp_path / "a.onnx", encode, texts)
    b, c = score_encoder(tmp_path / "b.onnx", encode, texts, with_crisis=True)
    assert np.abs(a - b).max() == 0.0 and c.shape == (len(texts),)


def test_head_parity_is_union(head_fixture_dir):
    import json
    from qcnn.tokenize import tokenize
    rows = json.loads((head_fixture_dir / "parity.json").read_text())
    head_wins = cnn_wins = 0
    for r in rows:
        assert set(r) >= {"crisis", "crisisCnn"}
        if not tokenize(r["text"]):
            assert r["crisis"] == r["crisisCnn"] == 0
        else:
            assert r["crisis"] >= r["crisisCnn"]
            head_wins += r["crisis"] > r["crisisCnn"]
            cnn_wins += r["crisis"] == r["crisisCnn"]
    assert head_wins and cnn_wins


def _assert_clean_bundle(d, seed_csvs, shown, encoder):
    """No file in bundle dir d holds a local path, the user name, a crisis training text (>= 3 words, not shown in parity)
    or a date outside meta.version; the encoder carries only its `crisis` pairing metadata. Failures name the file only."""
    import csv
    import getpass
    import json
    import re
    import onnx
    from qexp.browser import HERE
    marks = []
    for c in seed_csvs:
        with open(c, newline="", encoding="utf-8") as f:
            marks += [r["text"].encode() for r in csv.DictReader(f) if len(r["text"].split()) >= 3 and r["text"] not in shown]
    bad = [str(d).encode(), str(d.resolve()).encode(), str(Path.home()).encode(), str(HERE).encode(), getpass.getuser().encode(),
           b"/private/", b"/Users/"]
    for f in d.iterdir():
        b = f.read_bytes()
        if f.name == "meta.json":
            m = json.loads(b)
            m.pop("version")
            b = json.dumps(m).encode()
        assert not any(x in b for x in bad + marks), f.name
        assert not re.search(rb"\d{4}-\d{2}-\d{2}", b), f.name
    m = onnx.load(str(d / encoder))
    assert set(_onnx_meta(d / encoder)) <= {"crisis"} and not m.graph.doc_string and not m.doc_string
    assert all(not n.metadata_props and not n.doc_string for n in m.graph.node)


def test_head_bundle_has_no_paths_users_or_text(head_fixture_dir):
    from qexp.browser import FIXTURE_CRISIS_SEED
    _assert_clean_bundle(head_fixture_dir, [FIXTURE_CRISIS_SEED], set(PARITY_TEXTS + ANALYZER_CASES), "emotion-encoder.onnx")
    assert set(_onnx_meta(head_fixture_dir / "emotion-encoder.onnx")) == {"crisis"}


def _served_dir():
    """web/public, or the bundle QCNN_BUNDLE_DIR names (as the vitest suites take it; e.g. a candidate bundle)."""
    import os
    from qexp.browser import HERE
    return Path(os.environ["QCNN_BUNDLE_DIR"]).resolve() if os.environ.get("QCNN_BUNDLE_DIR") else HERE / "web" / "public"


def test_served_bundle_has_no_paths_users_or_text():
    import json
    from qexp.browser import HERE
    d = _served_dir()
    if not (d / "meta.json").exists():
        pytest.skip("no served bundle in web/public")
    meta = json.loads((d / "meta.json").read_text())
    assert (d / "crisis-tfidf.json").exists() == (meta.get("crisisTfidf") is True)  # the scan below covers it when served
    shown = {r["text"] for r in json.loads((d / "parity.json").read_text())}
    seeds = [HERE / "data" / "crisis_seed.csv", *sorted((HERE / "data" / "augment").glob("crisis_*.csv"))]
    _assert_clean_bundle(d, seeds, shown, json.loads((d / "meta.json").read_text())["emotion"]["encoder"])


def test_content_named_encoder_replaces_stale_encoders(tfidf_model, tiny_encoder, tmp_path, fixture_protocol):
    import hashlib
    import json
    from qexp.browser import FIXTURE_CNN, write_bundle
    out = tmp_path / "b"
    out.mkdir()
    (out / "emotion-encoder.onnx").write_bytes(b"stale fixed-name encoder")
    (out / "emotion-encoder.deadbeef.onnx").write_bytes(b"stale hashed encoder")
    hashes = write_bundle(_ensemble([tfidf_model, tiny_encoder[1]]), out, FIXTURE_CNN / "crisis.onnx", 0.5, "t",
                          fixture_protocol, PARITY_TEXTS, encoder=(tiny_encoder[0], tiny_encoder[3]), content_named_encoder=True)
    enc = list(out.glob("emotion-encoder*.onnx"))
    assert len(enc) == 1
    name = enc[0].name
    assert name == f"emotion-encoder.{hashlib.sha256(enc[0].read_bytes()).hexdigest()[:8]}.onnx"
    assert json.loads((out / "meta.json").read_text())["emotion"]["encoder"] == name
    assert set(hashes) == ENCODER_FILES - {"emotion-encoder.onnx"} | {name}


def test_write_bundle_head_needs_encoder(tfidf_model, tmp_path, fixture_protocol):
    from qexp.browser import FIXTURE_CNN, write_bundle
    with pytest.raises(ValueError, match="encoder"):
        write_bundle(tfidf_model, tmp_path / "b", FIXTURE_CNN / "crisis.onnx", 0.53, "t", fixture_protocol, PARITY_TEXTS,
                     crisis_head={"weight": [0.0] * 8, "bias": 0.0, "threshold": 0.53})
    assert not (tmp_path / "b").exists()


# --- tf-idf crisis head (plan 2026-12-24-better-crisis-fallback, Task 6): crisis-tfidf.json, paired to crisis.onnx ---
def _tiny_crisis_tfidf(threshold, bias=-4.0):
    terms = ["kill", "myself", "die"]
    return {"doc": {"format": "tfidf_lr/1", "labels": ["crisis"], "space": " ",
                    "blocks": [{"name": "word", "analyzer": "word", "ngram": [1, 1], "sublinear_tf": True, "terms": terms, "idf": [1.0, 1.0, 1.0]}],
                    "coef": [[6.0, 6.0, 6.0]], "intercept": [bias], "head_cutoff": 0.3}, "threshold": threshold}


def test_tfidf_crisis_bundle_files_and_meta(head_fixture_dir):
    import hashlib
    import json
    from qcnn.tokenize import tokenize
    from qexp.browser import score_exported
    d = head_fixture_dir
    meta = json.loads((d / "meta.json").read_text())
    assert meta["crisisTfidf"] is True
    doc = json.loads((d / "crisis-tfidf.json").read_text())
    assert set(doc) == {"format", "labels", "space", "blocks", "coef", "intercept", "pair"} and doc["labels"] == ["crisis"]
    assert doc["pair"] == {"threshold": meta["crisisThreshold"], "crisisOnnxSha256": hashlib.sha256((d / "crisis.onnx").read_bytes()).hexdigest()}
    assert 1 / (1 + np.exp(-doc["intercept"][0])) < meta["crisisThreshold"]
    rows = json.loads((d / "parity.json").read_text())
    tf = score_exported(doc, [r["text"] for r in rows])[:, 0]
    tol = meta["parityTolerance"]
    for r, t in zip(rows, tf):
        early = max(r["crisisCnn"], float(t)) if tokenize(r["text"]) else r["crisisCnn"]
        assert r["crisisEarly"] == pytest.approx(early, abs=1e-12) and r["crisis"] >= r["crisisEarly"] >= r["crisisCnn"]
    assert any(r["crisisEarly"] - r["crisisCnn"] > 10 * tol for r in rows)  # the tf-idf head decides some parity text


def test_tfidf_crisis_refuses_threshold_mismatch_and_bias_only_flag(tfidf_model, tmp_path, fixture_protocol):
    import math
    from qexp.browser import FIXTURE_CNN, write_bundle
    for bad in (_tiny_crisis_tfidf(0.45), _tiny_crisis_tfidf(0.5, bias=math.log(0.6 / 0.4))):
        with pytest.raises(ValueError, match="crisis tf-idf"):
            write_bundle(tfidf_model, tmp_path / "b", FIXTURE_CNN / "crisis.onnx", 0.5, "t", fixture_protocol, PARITY_TEXTS, crisis_tfidf=bad)
        assert not (tmp_path / "b").exists()
    hashes = write_bundle(tfidf_model, tmp_path / "b", FIXTURE_CNN / "crisis.onnx", 0.5, "t", fixture_protocol, PARITY_TEXTS,
                          crisis_tfidf=_tiny_crisis_tfidf(0.5))
    assert set(hashes) == BUNDLE_FILES | {"crisis-tfidf.json"}  # no encoder needed: the tf-idf head loads on its own


def test_bundle_without_union_removes_stale_crisis_tfidf(tfidf_model, tmp_path, fixture_protocol):
    import json
    from qexp.browser import FIXTURE_CNN, write_bundle
    out = tmp_path / "b"
    out.mkdir()
    (out / "crisis-tfidf.json").write_bytes(b"stale")
    hashes = write_bundle(tfidf_model, out, FIXTURE_CNN / "crisis.onnx", 0.5, "t", fixture_protocol, PARITY_TEXTS)
    assert not (out / "crisis-tfidf.json").exists() and set(hashes) == BUNDLE_FILES
    assert "crisisTfidf" not in json.loads((out / "meta.json").read_text())
    assert all("crisisEarly" not in r for r in json.loads((out / "parity.json").read_text()))


def test_crisis_tfidf_vocab_has_no_reddit_only_terms():
    """Every served term occurs among the matching analyzer's n-grams of the non-Reddit crisis training text (seed train,
    augment crisis_*.csv, GoEmotions train.tsv: a superset of crisis_tfidf_head.py's fit text). Needs no Reddit data."""
    import csv
    import json
    from qexp.browser import HERE, _char_wb_ngrams, _word_ngrams
    d = _served_dir()
    gtsv = HERE / ".cache" / "train.tsv"
    if not (d / "crisis-tfidf.json").exists() or not gtsv.exists():
        pytest.skip("no served crisis-tfidf.json or no GoEmotions train.tsv")
    doc = json.loads((d / "crisis-tfidf.json").read_text())
    texts = []
    for f in [HERE / "data" / "crisis_seed.csv", *sorted((HERE / "data" / "augment").glob("crisis_*.csv"))]:
        with open(f, newline="", encoding="utf-8") as fh:
            texts += [r["text"] for r in csv.DictReader(fh) if r.get("split", "train") == "train"]
    texts += [line.split("\t")[0] for line in gtsv.read_text(encoding="utf-8").splitlines()]
    for b in doc["blocks"]:
        seen = set()
        for t in texts:
            seen.update(_word_ngrams(t, b["ngram"]) if b["analyzer"] == "word" else _char_wb_ngrams(t, b["ngram"], doc["space"]))
        missing = sum(t not in seen for t in b["terms"])
        assert missing == 0, f"block {b['name']}: {missing} served terms not in the non-Reddit training text"  # counts only
