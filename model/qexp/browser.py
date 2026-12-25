"""Run a frozen tfidf_lr model, or a [tfidf_lr, encoder_lr] ensemble, in the browser: export the tf-idf member to
JSON (scored in Python exactly as web/src/tfidf.js does) and the encoder member to one ONNX graph, and write the
deploy bundle and parity fixtures."""
import argparse
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
from collections import Counter
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion

from qcnn.data import LABELS, load_emotion_seed
from qcnn.export import MAX_LEN, PARITY_TEXTS, _to_onnx, finish_onnx, onnx_vocab
from qcnn.model import load_ckpt
from qcnn.tokenize import Vocab, tokenize
from qexp.protocol import load_protocol, resolve, sha256_file

HERE = Path(__file__).resolve().parent.parent
FIXTURE_CNN = HERE / "web" / "test" / "fixtures"            # tiny CNN bundle the JS tests already use (crisis side)
FIXTURE_TFIDF = HERE / "web" / "test" / "fixtures-tfidf"    # tiny TF-IDF bundle written by fixture_bundle
FIXTURE_ENCODER = HERE / "web" / "test" / "fixtures-encoder"  # tiny tf-idf + random-BERT bundle written by fixture_bundle_encoder
FIXTURE_SEED = HERE / "tests" / "fixtures" / "umich_emotion_seed.csv"
FIXTURE_ENCODER_HEAD = HERE / "web" / "test" / "fixtures-encoder-head"  # FIXTURE_ENCODER plus a crisis head on the encoder
FIXTURE_CRISIS_SEED = HERE / "tests" / "fixtures" / "crisis_seed.csv"
FIXTURE_TFIDF_WINS = ["zzpos 99", "zzpos 7 again"]  # synthetic: the fixture crisis seed's positive token, so its tf-idf head decides
EMOTION_FILE = "emotion-tfidf.json"
CRISIS_TFIDF = "crisis-tfidf.json"  # fixed name, served no-cache; paired to crisis.onnx by sha
ENCODER_FILE, ENCODER_VOCAB, ENCODER_CASES = "emotion-encoder.onnx", "encoder-vocab.json", "encoder-cases.json"
EMOTION_FILES = ("emotion.onnx", EMOTION_FILE, ENCODER_FILE, ENCODER_VOCAB, ENCODER_CASES)  # one bundle ships only its own
MAX_TOKENS = 256  # sentence-transformers max_seq_length for all-MiniLM-L6-v2 (tokenizer.json says 128; ST overrides it)
MINILM = ("sentence-transformers/all-MiniLM-L6-v2", "1110a243fdf4706b3f48f1d95db1a4f5529b4d41")  # fixture vocab source

FORMAT = "tfidf_lr/1"
PY_SPACE = "".join(chr(c) for c in range(0x110000) if chr(c).isspace())  # what str.split() splits on
_DEFAULTS = TfidfVectorizer().get_params()
_FIXED = ("token_pattern", "lowercase", "strip_accents", "norm", "use_idf", "binary", "preprocessor", "tokenizer", "stop_words")
WORD_RE = re.compile(_DEFAULTS["token_pattern"])  # (?u)\b\w\w+\b: maximal runs of 2+ word characters

ANALYZER_CASES = ["I’m fine, really — fine.", "DON'T   stop\t\tnow\n\nplease", "naïve café", "naïve café",
                  "ΟΔΥΣΣΕΥΣ ΣΟΦΟΣ", "İstanbul IŞIK", "x² + y² = 10_000", "🙂🙂 happy 😢", "a b c d e", "日本語のテキスト",
                  " non breaking space", "﻿bom start", "sep\x1cfile\x1dgroup", "tab\tand line",
                  "xq 0v xj", "so tired after the exam " * 1000]
# WordPiece edge cases for web/src/wordpiece.js (encoder-cases.json): controls, CJK, accents, punctuation, long words
WORDPIECE_CASES = ["a\ufeffb", "a\x85b", "a\x0bb\x0cc", "x\u200by", "\u3000wide\u3000space", "\u01c4emo \u01c5", "ß STRASSE",
                   "ﬁne ﬂow", "ı İ ŉ", "Ⅻ ①②", "你好世界 hi", "한국어 텍스트", "ｈａｌｆ\u3000ｗｉｄｔｈ", "e\u0301 \xe9",
                   "a$b+c<d=e>f^g`h|i~j", "¿qué? ¡sí!", "“quoted” ‘single’ «guillemets»", "word" * 30, "x" * 101, "x" * 100,
                   "🙂👍🏽 emoji", "tab\tnew\nline\rcr", "😀", "0xDEADBEEF 3.14 1,000", "\xa0nbsp", "\u2028ls\u2029ps",
                   "\u092e\u0948\u0902 \u0920\u0940\u0915 \u0939\u0942\u0901", "العربية", "Ελληνικά ΣΟΦΟΣ",
                   "ab\x00cd\ufffdef", "\U0002070e ext-b cjk", "a\u0300\u0301\u0302", "ﬀ ﬃ", "\u212b \xc5", "İstanbul"]


def _blocks(model) -> list[tuple[str, TfidfVectorizer]]:
    feats = model.pipe.named_steps["feats"]
    if isinstance(feats, FeatureUnion):
        return list(feats.transformer_list)
    return [("word" if feats.analyzer == "word" else "char", feats)]


def export_tfidf(model, decimals: int) -> dict:
    cfg = model.cfg
    if cfg.get("family") not in (None, "tfidf_lr"):
        raise ValueError(f"unsupported family {cfg.get('family')!r}: only tfidf_lr exports")
    if cfg["tokenizer"] != "sklearn":
        raise ValueError(f"unsupported tokenizer {cfg['tokenizer']!r}: only tokenizer='sklearn' exports")
    if cfg["estimator"] != "logreg":
        raise ValueError(f"unsupported estimator {cfg['estimator']!r}: only estimator='logreg' exports")
    ests = model.pipe.named_steps["clf"].estimators_
    if len(ests) != len(LABELS) or not all(isinstance(e, LogisticRegression) for e in ests):
        raise ValueError("unsupported estimator: expected one LogisticRegression per label")
    rnd = lambda xs: [round(float(x), decimals) for x in xs]
    blocks = []
    for name, vec in _blocks(model):
        params = vec.get_params()
        if params["analyzer"] not in ("word", "char_wb"):
            raise ValueError(f"unsupported analyzer {params['analyzer']!r} in block {name}")
        changed = [k for k in _FIXED if params[k] != _DEFAULTS[k]]
        if changed:
            raise ValueError(f"unsupported vectorizer settings {changed} in block {name}")
        terms = [t for t, _ in sorted(vec.vocabulary_.items(), key=lambda kv: kv[1])]
        blocks.append({"name": name, "analyzer": params["analyzer"], "ngram": list(params["ngram_range"]),
                       "sublinear_tf": bool(params["sublinear_tf"]), "terms": terms, "idf": rnd(vec.idf_)})
    return {"format": FORMAT, "labels": list(LABELS), "space": PY_SPACE, "blocks": blocks,
            "coef": [rnd(e.coef_[0]) for e in ests], "intercept": [round(float(e.intercept_[0]), decimals) for e in ests]}


def _word_ngrams(text: str, ngram) -> list[str]:
    toks = WORD_RE.findall(text.lower())
    lo, hi = ngram
    return [" ".join(toks[i:i + n]) for n in range(lo, hi + 1) for i in range(len(toks) - n + 1)]


def _char_wb_ngrams(text: str, ngram, space: str) -> list[str]:
    out = []
    lo, hi = ngram
    for w in (w for w in re.split(f"[{re.escape(space)}]+", text.lower()) if w):
        w = f" {w} "
        for n in range(lo, hi + 1):
            out.extend(w[i:i + n] for i in range(max(1, len(w) - n + 1)))
            if len(w) <= n:  # sklearn: once the whole padded word fits in n, larger n are skipped
                break
    return out


def score_exported(doc: dict, texts: list[str]) -> np.ndarray:
    """The reference for web/src/tfidf.js: TF-IDF per block (sublinear tf x idf, L2-normalized), then sigmoid(w.x + b)."""
    coef, b = np.array(doc["coef"]), np.array(doc["intercept"])
    index = [{t: j for j, t in enumerate(bl["terms"])} for bl in doc["blocks"]]
    out = np.zeros((len(texts), len(doc["labels"])))
    for r, text in enumerate(texts):
        if not tokenize(text):  # no-token rule, as classify.js and qexp.models apply it
            continue
        logits, offset = b.copy(), 0
        for bl, idx in zip(doc["blocks"], index):
            grams = _word_ngrams(text, bl["ngram"]) if bl["analyzer"] == "word" else _char_wb_ngrams(text, bl["ngram"], doc["space"])
            counts = Counter(idx[g] for g in grams if g in idx)
            v = {j: ((1 + math.log(n)) if bl["sublinear_tf"] else n) * bl["idf"][j] for j, n in counts.items()}
            norm = math.sqrt(sum(x * x for x in v.values()))
            for j, x in v.items():
                logits += coef[:, offset + j] * (x / norm)
            offset += len(bl["terms"])
        out[r] = 1 / (1 + np.exp(-logits))
    return out


def analyzer_cases(model, texts: list[str]) -> list[dict]:
    an = {name: vec.build_analyzer() for name, vec in _blocks(model)}
    return [{"text": t, **{name: list(f(t)) for name, f in an.items()}} for t in texts]


def _pool(bert, ids):
    """sentence-transformers mean pooling + L2 norm; for a batch of one without padding the mask is all ones."""
    h = bert(input_ids=ids, attention_mask=torch.ones_like(ids), token_type_ids=torch.zeros_like(ids)).last_hidden_state
    return torch.nn.functional.normalize(h.mean(1), dim=-1)


class EncoderHead(torch.nn.Module):
    """ids [1, seq] -> sigmoid(pooled embedding @ W.T + b) [1, 7]: the whole encoder_lr member in one graph. Given
    crisis = (weight, bias'), also sigmoid(pooled @ weight + bias') [1, 1], the crisis head on the same encoder run."""
    def __init__(self, bert, head, crisis=None):
        super().__init__()
        ests = getattr(head, "estimators_", [])
        if len(ests) != len(LABELS) or not all(isinstance(e, LogisticRegression) for e in ests):
            raise ValueError("unsupported encoder head: expected one LogisticRegression per label")
        self.bert = bert
        self.W = torch.nn.Parameter(torch.tensor(np.stack([e.coef_[0] for e in ests]), dtype=torch.float32))
        self.b = torch.nn.Parameter(torch.tensor([e.intercept_[0] for e in ests], dtype=torch.float32))
        self.crisis = crisis is not None
        if self.crisis:
            self.cw = torch.nn.Parameter(torch.tensor([crisis[0]], dtype=torch.float32))
            self.cb = torch.nn.Parameter(torch.tensor([crisis[1]], dtype=torch.float32))

    def forward(self, ids):
        e = _pool(self.bert, ids)
        probs = torch.sigmoid(e @ self.W.T + self.b)
        return (probs, torch.sigmoid(e @ self.cw.T + self.cb)) if self.crisis else probs


def export_encoder(bert, member, path: Path, head=None, pair=None) -> None:
    """The encoder_lr member (encoder + pooling + norm + LR heads + sigmoid) as one fp32 ONNX graph: ids -> probs. With
    head = (weight, bias') a second output `crisis` [1, 1], and metadata_props exactly {crisis: {threshold, crisisOnnxSha256}}
    from pair = (threshold, sha256 of the crisis.onnx it pairs with), so the browser can refuse a mismatched pair."""
    if getattr(member, "family", None) != "encoder_lr":
        raise ValueError(f"unsupported member {getattr(member, 'family', None)!r}: only encoder_lr exports to ONNX")
    if (head is None) != (pair is None):
        raise ValueError("a crisis head needs its pair (threshold, crisis.onnx sha256), and a pair needs a head")
    m = EncoderHead(bert.eval(), member.clf, head).eval()
    torch.onnx.export(m, (torch.tensor([[101, 1045, 2514, 6517, 102]]),), str(path), input_names=["ids"],
                      output_names=["probs", "crisis"] if head else ["probs"],
                      dynamic_shapes=({1: torch.export.Dim("seq", min=2, max=MAX_TOKENS)},), opset_version=18, dynamo=True,
                      external_data=False, verbose=False)
    finish_onnx(path)
    if head:
        import onnx
        g = onnx.load(str(path))
        del g.metadata_props[:]
        g.metadata_props.add(key="crisis", value=json.dumps({"threshold": pair[0], "crisisOnnxSha256": pair[1]}, separators=(",", ":")))
        onnx.save(g, str(path))


def hf_encode(tokenizer):
    return lambda t: tokenizer(t, truncation=True, max_length=MAX_TOKENS)["input_ids"]


def score_encoder(onnx_path: Path, encode, texts: list[str], with_crisis: bool = False):
    """The reference for the encoder half of classify.js: one text per run, no tokens -> zeros. with_crisis: also the
    `crisis` output per text (0 for no tokens), as (probs, crisis)."""
    import onnxruntime as ort
    sess = ort.InferenceSession(str(onnx_path))
    out, crisis = np.zeros((len(texts), len(LABELS))), np.zeros(len(texts))
    names = ["probs", "crisis"] if with_crisis else ["probs"]
    for r, t in enumerate(texts):
        if tokenize(t):
            got = sess.run(names, {"ids": np.array([encode(t)], dtype=np.int64)})
            out[r] = got[0][0]
            if with_crisis:
                crisis[r] = got[1][0][0]
    return (out, crisis) if with_crisis else out


def _vocab_list(tokenizer) -> list[str]:
    v = tokenizer.get_vocab()
    out = [None] * len(v)
    for t, i in v.items():
        out[i] = t
    assert all(x is not None for x in out) and len(set(out)) == len(out), "tokenizer ids must be 0..n-1 without gaps"
    return out


def encoder_tokenizer():
    """BertTokenizerFast over the real MiniLM vocab (from the committed fixture, else the offline HF cache)."""
    from transformers import BertTokenizerFast
    src = FIXTURE_ENCODER / ENCODER_VOCAB
    if src.exists():
        vocab = json.loads(src.read_text())
    else:
        from huggingface_hub import try_to_load_from_cache
        vocab = Path(try_to_load_from_cache(MINILM[0], "vocab.txt", revision=MINILM[1])).read_text(encoding="utf-8").splitlines()
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "vocab.txt").write_text("\n".join(vocab) + "\n", encoding="utf-8")
        return BertTokenizerFast(str(Path(d) / "vocab.txt"), do_lower_case=True)


def tiny_encoder_member(encode):
    """A seeded random 1-layer BERT (hidden 8) and an encoder_lr member whose head is fit on its embeddings of the seed rows."""
    from transformers import BertConfig, BertModel
    from qexp.models import EncoderLinear
    torch.manual_seed(13)
    bert = BertModel(BertConfig(vocab_size=30522, hidden_size=8, num_hidden_layers=1, num_attention_heads=1,
                                intermediate_size=16, max_position_embeddings=MAX_TOKENS)).eval()

    def vectors(texts):
        with torch.no_grad():
            return np.array([_pool(bert, torch.tensor([encode(t)]))[0].numpy() for t in texts])
    member = EncoderLinear({"family": "encoder_lr", "model": "tiny-random-bert", "revision": "seed13", "C": 1.0,
                            "class_weight": "none", "max_iter": 2000, "seed": 13, "cache_dir": "unused"})
    member._vectors = vectors  # embeddings from the tiny BERT, never the on-disk cache
    rows = load_emotion_seed(FIXTURE_SEED, "train")
    return bert, member.fit([t for t, _ in rows], np.array([y for _, y in rows]) > 0.5)


def _opset(onnx_path: Path) -> int:
    import onnx
    return next(o.version for o in onnx.load(str(onnx_path)).opset_import if o.domain == "")


def _crisis_scores(onnx_path: Path, vocab: Vocab, texts: list[str]) -> list[float]:
    """Python-side crisis scores from the same ONNX file the browser runs (no tokens -> 0, as classify.js does)."""
    import onnxruntime as ort
    sess = ort.InferenceSession(str(onnx_path))
    return [0.0 if not vocab.words(t) else float(sess.run(["probs"], {"ids": np.array([vocab.encode(t, MAX_LEN)], dtype=np.int64)})[0][0][0])
            for t in texts]


def export_crisis_tfidf(vec: FeatureUnion, w, b: float, decimals: int) -> dict:
    """A fitted word/char_wb FeatureUnion plus one logistic unit as a one-label tfidf_lr/1 doc (export_tfidf's block shape)."""
    rnd = lambda xs: [round(float(x), decimals) for x in xs]
    blocks = []
    for name, v in vec.transformer_list:
        p = v.get_params()
        blocks.append({"name": name, "analyzer": p["analyzer"], "ngram": list(p["ngram_range"]), "sublinear_tf": bool(p["sublinear_tf"]),
                       "terms": [t for t, _ in sorted(v.vocabulary_.items(), key=lambda kv: kv[1])], "idf": rnd(v.idf_)})
    return {"format": FORMAT, "labels": ["crisis"], "space": PY_SPACE, "blocks": blocks, "coef": [rnd(w)], "intercept": [round(float(b), decimals)]}


def write_bundle(model, out: Path, crisis_onnx: Path, crisis_threshold: float, version: str,
                 protocol: dict, parity_texts: list[str], encoder=None, crisis_head=None,
                 content_named_encoder: bool = False, crisis_tfidf=None) -> dict[str, str]:
    """emotion-tfidf.json + crisis.onnx (its vocab embedded) + meta.json + parity.json + analyzer.json, plus emotion-encoder.onnx,
    encoder-vocab.json and encoder-cases.json for a [tfidf_lr, encoder_lr] ensemble (encoder = (bert, tokenizer));
    returns {file: sha256}. crisis_head = {weight, bias, threshold} (bias pre-shifted, plan 2026-12-23 D2) adds the head as
    the encoder's `crisis` output, paired to this crisis.onnx; parity `crisis` is then max(CNN, head) and `crisisCnn` the CNN.
    content_named_encoder names the encoder emotion-encoder.<sha256[:8]>.onnx (served immutable: new bytes, new URL).
    crisis_tfidf = {doc: a crisis_union/1 tfidf doc (intercept pre-shifted), threshold} adds crisis-tfidf.json, paired to this
    crisis.onnx and loaded before the encoder; parity `crisisEarly` is then max(CNN, tf-idf) and `crisis` the max of all."""
    b, tol = protocol["browser"], protocol["production"]["ship"]["parity_tolerance"]
    v = onnx_vocab(crisis_onnx)  # before anything is written: a crisis.onnx without its vocab never ships
    ens = model.cfg.get("family") == "ensemble"
    if crisis_head is not None and (not ens or encoder is None):
        raise ValueError("a crisis head rides on the encoder: it needs a [tfidf_lr, encoder_lr] bundle with its encoder")
    if crisis_head is not None and crisis_head["threshold"] != crisis_threshold:
        raise ValueError("crisis head threshold differs from the bundle's crisis threshold")
    tf_blob = tf_scores = None
    if crisis_tfidf is not None:
        cd = crisis_tfidf["doc"]
        if crisis_tfidf["threshold"] != crisis_threshold:
            raise ValueError("crisis tf-idf head threshold differs from the bundle's crisis threshold")
        if 1 / (1 + math.exp(-cd["intercept"][0])) >= crisis_threshold:  # would flag every answer without a known n-gram
            raise ValueError("crisis tf-idf head's bias alone reaches the crisis threshold")
        served = {**{k: v for k, v in cd.items() if k != "head_cutoff"},
                  "pair": {"threshold": crisis_threshold, "crisisOnnxSha256": sha256_file(crisis_onnx)}}
        tf_blob = json.dumps(served, ensure_ascii=False, separators=(",", ":")).encode()
        tf_scores = score_exported(cd, parity_texts)[:, 0]
        tdrift = float(np.abs(score_exported(json.loads(tf_blob), parity_texts)[:, 0] - tf_scores).max()) if parity_texts else 0.0
        if tdrift > tol / 10:
            raise ValueError(f"exported crisis tf-idf head drifts {tdrift:.2e}, more than parity_tolerance/10 = {tol / 10:.0e}")
    if ens:
        fams = [getattr(m, "family", None) for m in model.members]
        if fams != ["tfidf_lr", "encoder_lr"] or encoder is None:
            raise ValueError(f"unsupported ensemble members {fams}: only [tfidf_lr, encoder_lr] exports, with its encoder")
    tf = model.members[0] if ens else model
    doc = export_tfidf(tf, b["decimals"])
    blob = json.dumps(doc, ensure_ascii=False, separators=(",", ":")).encode()
    if len(blob) / 1e6 > b["max_emotion_mb"]:
        raise ValueError(f"{EMOTION_FILE} is {len(blob) / 1e6:.1f} MB > browser.max_emotion_mb {b['max_emotion_mb']}")
    emotion = model.predict_proba(parity_texts)
    scored = score_exported(doc, parity_texts)
    with tempfile.TemporaryDirectory() as tmp:
        written = [EMOTION_FILE, "crisis.onnx", "meta.json", "parity.json", "analyzer.json"] + ([CRISIS_TFIDF] if tf_blob else [])
        emotion_meta = {"type": "tfidf_lr", "file": EMOTION_FILE}
        if ens:
            bert, tokenizer = encoder
            encode, enc_path = hf_encode(tokenizer), Path(tmp) / ENCODER_FILE
            head = pair = None
            if crisis_head is not None:
                head, pair = (crisis_head["weight"], crisis_head["bias"]), (crisis_threshold, sha256_file(crisis_onnx))
            export_encoder(bert, model.members[1], enc_path, head, pair)
            mb = enc_path.stat().st_size / 1e6
            if mb > b["max_encoder_mb"]:
                raise ValueError(f"{ENCODER_FILE} is {mb:.1f} MB > browser.max_encoder_mb {b['max_encoder_mb']}")
            w = model.cfg["weights"]
            enc_probs, head_scores = (score_encoder(enc_path, encode, parity_texts, with_crisis=True) if head
                                      else (score_encoder(enc_path, encode, parity_texts), None))
            scored = w[0] * scored + w[1] * enc_probs
            enc_name = f"emotion-encoder.{sha256_file(enc_path)[:8]}.onnx" if content_named_encoder else ENCODER_FILE
            written += [enc_name, ENCODER_VOCAB, ENCODER_CASES]
            emotion_meta = {"type": "tfidf_encoder", "file": EMOTION_FILE, "encoder": enc_name, "vocab": ENCODER_VOCAB,
                            "weights": list(w), "maxTokens": MAX_TOKENS}
            if crisis_head is not None:
                emotion_meta["crisisHead"] = True
                tok = [i for i, t in enumerate(parity_texts) if tokenize(t)]
                ref = 1 / (1 + np.exp(-(np.asarray(model.members[1]._vectors([parity_texts[i] for i in tok]), dtype=np.float64)
                                        @ np.asarray(crisis_head["weight"], dtype=np.float64) + crisis_head["bias"])))
                hdrift = float(np.abs(head_scores[tok] - ref).max()) if tok else 0.0
                if hdrift > tol / 10:
                    raise ValueError(f"exported crisis head drifts {hdrift:.2e} from Python, more than parity_tolerance/10 = {tol / 10:.0e}")
        drift = float(np.abs(scored - emotion).max())
        if drift > tol / 10:  # the rounded/exported model must stay well inside the browser parity tolerance
            raise ValueError(f"exported model drifts {drift:.2e} from Python, more than parity_tolerance/10 = {tol / 10:.0e}")
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        stale = [*EMOTION_FILES, CRISIS_TFIDF, "vocab.json", *(f.name for f in out.glob("emotion-encoder*.onnx"))]  # incl. older hashed encoders
        for f in stale:  # an older CNN (python -m qcnn.export) or other-engine bundle must not leave a second emotion model or a stale vocab
            if f not in written and (out / f).exists():
                (out / f).unlink()
        if ens:
            shutil.copyfile(enc_path, out / enc_name)
    (out / EMOTION_FILE).write_bytes(blob)
    if tf_blob:
        (out / CRISIS_TFIDF).write_bytes(tf_blob)
    if Path(crisis_onnx).resolve() != (out / "crisis.onnx").resolve():
        shutil.copyfile(crisis_onnx, out / "crisis.onnx")
    meta = {"labels": list(LABELS), "maxLen": MAX_LEN, "crisisThreshold": crisis_threshold, "version": version,
            "opset": _opset(out / "crisis.onnx"), "emotion": emotion_meta, "parityTolerance": tol}
    if tf_blob:
        meta["crisisTfidf"] = True
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    crisis = _crisis_scores(out / "crisis.onnx", v, parity_texts)
    parity = [{"text": t, "ids": v.encode(t, MAX_LEN), "emotion": [float(x) for x in e], "crisis": c}
              for t, e, c in zip(parity_texts, emotion, crisis)]
    for r in parity if crisis_head is not None or tf_blob else []:
        r["crisisCnn"] = r["crisis"]
    if tf_blob:  # the tf-idf head runs only for text with tokens, right after the CNN, before the encoder is ready
        for r, t in zip(parity, tf_scores):
            r["crisisEarly"] = r["crisis"] = max(r["crisis"], float(t)) if tokenize(r["text"]) else r["crisis"]
    if crisis_head is not None:  # the browser runs the encoder only for text with tokens; the CNN alone otherwise
        for r, h in zip(parity, head_scores):
            r["crisis"] = max(r["crisis"], float(h)) if tokenize(r["text"]) else r["crisis"]
    if ens:  # the tf-idf member alone, for web/test/tfidf.test.js
        for r, x in zip(parity, tf.predict_proba(parity_texts)):
            r["tfidf"] = [float(y) for y in x]
        (out / ENCODER_VOCAB).write_text(json.dumps(_vocab_list(tokenizer), ensure_ascii=False, separators=(",", ":")))
        cases = [{"text": t, "ids": encode(t)} for t in dict.fromkeys(WORDPIECE_CASES + parity_texts)]  # HF ids, tests only
        (out / ENCODER_CASES).write_text(json.dumps(cases, ensure_ascii=False, separators=(",", ":")))
    (out / "parity.json").write_text(json.dumps(parity, indent=1, ensure_ascii=False))
    (out / "analyzer.json").write_text(json.dumps(analyzer_cases(tf, ANALYZER_CASES), indent=1, ensure_ascii=False))
    return {f: sha256_file(out / f) for f in written}


def bundle(name: str, protocol: dict) -> dict[str, str]:
    """The deploy bundle for frozen candidate `name` in browser.bundle_dir, with the crisis CNN exported to ONNX.
    An encoder_lr member loads its pinned encoder from the HF cache (run with HF_HUB_OFFLINE=1)."""
    from qexp.data import _csv_rows
    from qexp.final import load_frozen
    report = resolve(protocol, protocol["final_dir"]) / "crisis-report.json"
    if not report.exists():
        raise RuntimeError(f"{report} missing: run python -m qexp.crisis first (it sets the crisis threshold)")
    model, _, _ = load_frozen(resolve(protocol, protocol["frozen_dir"]) / name)
    encoder = None
    if getattr(getattr(model, "members", [None])[-1], "family", None) == "encoder_lr":
        from transformers import AutoModel, AutoTokenizer
        c = model.members[-1].cfg
        encoder = (AutoModel.from_pretrained(c["model"], revision=c["revision"]).eval(),
                   AutoTokenizer.from_pretrained(c["model"], revision=c["revision"]))
    ck_path, head, tfc = resolve(protocol, protocol["crisis"]["checkpoint"]), None, None
    if ck_path.suffix == ".json":  # a MiniLM crisis head: crisis.onnx is its pinned CNN, the head rides on the encoder
        from qexp.crisis import UNION_FORMAT, _format, load_head, load_union
        if _format(ck_path) == UNION_FORMAT:  # plus a tf-idf head, served as crisis-tfidf.json
            net, vocab, head, doc = load_union(protocol, ck_path)
            tfc = {"doc": doc, "threshold": head["threshold"]}
        else:
            net, vocab, head = load_head(protocol, ck_path)
    else:
        net, ck = load_ckpt(ck_path)
        vocab = ck["vocab"]
    out = resolve(protocol, protocol["browser"]["bundle_dir"])
    out.mkdir(parents=True, exist_ok=True)
    _to_onnx(net, out / "crisis.onnx", vocab)
    dev = [t for t, _ in _csv_rows(resolve(protocol, protocol["data"]["dev_csv"]))]
    return write_bundle(model, out, out / "crisis.onnx", json.loads(report.read_text())["threshold"], f"{name} {date.today().isoformat()}", protocol,
                        PARITY_TEXTS + ANALYZER_CASES + dev, encoder, head, content_named_encoder=True, crisis_tfidf=tfc)


def _seed_tfidf(protocol: dict):
    from qexp.models import build
    rows = load_emotion_seed(FIXTURE_SEED, "train")
    cfg = {**protocol["defaults"]["tfidf_lr"], "family": "tfidf_lr", "tokenizer": "sklearn", "features": "word+char", "seed": protocol["seed"]}
    return build(cfg).fit([t for t, _ in rows], np.array([y for _, y in rows]) > 0.5)


def fixture_bundle(out: Path, protocol: dict) -> None:
    """A tiny TF-IDF bundle for the JS tests: trained on the seed fixture, crisis side copied from FIXTURE_CNN."""
    threshold = json.loads((FIXTURE_CNN / "meta.json").read_text())["crisisThreshold"]
    write_bundle(_seed_tfidf(protocol), out, FIXTURE_CNN / "crisis.onnx", threshold, "fixture-tfidf",
                 protocol, PARITY_TEXTS + ANALYZER_CASES)


def fixture_bundle_encoder(out: Path, protocol: dict) -> None:
    """A tiny tf-idf + random-BERT ensemble bundle (real MiniLM vocab) for the JS tests; crisis side from FIXTURE_CNN."""
    from qexp.models import Ensemble
    tokenizer = encoder_tokenizer()
    bert, enc = tiny_encoder_member(hf_encode(tokenizer))
    tf = _seed_tfidf(protocol)
    model = Ensemble({"family": "ensemble", "members": ["fixture-tfidf", "fixture-encoder"], "weights": [0.5, 0.5],
                      "member_configs": [tf.cfg, enc.cfg]}, [tf, enc])
    threshold = json.loads((FIXTURE_CNN / "meta.json").read_text())["crisisThreshold"]
    write_bundle(model, out, FIXTURE_CNN / "crisis.onnx", threshold, "fixture-encoder", protocol,
                 PARITY_TEXTS + ANALYZER_CASES, (bert, tokenizer))


def fixture_bundle_encoder_head(out: Path, protocol: dict) -> None:
    """FIXTURE_ENCODER plus a crisis head on the tiny BERT, fit on its embeddings of the crisis seed fixture and shifted so
    head' >= threshold <=> head >= its own dev rule (plan 2026-12-23 D2), paired to FIXTURE_CNN's crisis.onnx."""
    from qcnn.data import _crisis_rows
    from qcnn.train import crisis_threshold
    from qexp.models import Ensemble
    tokenizer = encoder_tokenizer()
    bert, enc = tiny_encoder_member(hf_encode(tokenizer))
    tf = _seed_tfidf(protocol)
    model = Ensemble({"family": "ensemble", "members": ["fixture-tfidf", "fixture-encoder"], "weights": [0.5, 0.5],
                      "member_configs": [tf.cfg, enc.cfg]}, [tf, enc])
    threshold = json.loads((FIXTURE_CNN / "meta.json").read_text())["crisisThreshold"]
    rows = [r for s in ("train", "dev", "test") for r in _crisis_rows(FIXTURE_CRISIS_SEED, s)]
    lr = LogisticRegression(class_weight="balanced", max_iter=2000, random_state=13).fit(enc._vectors([t for t, _ in rows]), [y for _, y in rows])
    w, b = [float(x) for x in lr.coef_[0]], float(lr.intercept_[0])
    dev = _crisis_rows(FIXTURE_CRISIS_SEED, "dev")
    c_h = crisis_threshold(list(lr.predict_proba(enc._vectors([t for t, _ in dev]))[:, 1]), [int(y) for _, y in dev])
    logit = lambda p: math.log(p / (1 - p))
    # a tiny tf-idf crisis head on the same rows plus the emotion fixtures as negatives (the crisis fixture is almost all
    # positives), shifted the same way (crisis_tfidf_head.py's export; LogisticRegression here)
    import csv
    neg = []
    for f in (FIXTURE_SEED, HERE / "tests" / "fixtures" / "qexp" / "dev.csv", HERE / "tests" / "fixtures" / "qexp" / "bench.csv"):
        with open(f, newline="", encoding="utf-8") as fh:
            neg += [(r["text"], 0) for r in csv.DictReader(fh)]
    trows = rows + neg
    common = dict(sublinear_tf=True)
    vec = FeatureUnion([("word", TfidfVectorizer(ngram_range=(1, 2), **common)),
                        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), **common))]).fit([t for t, _ in trows])
    lt = LogisticRegression(class_weight="balanced", max_iter=2000, random_state=13).fit(vec.transform([t for t, _ in trows]), [y for _, y in trows])
    doc = export_crisis_tfidf(vec, lt.coef_[0], lt.intercept_[0], protocol["browser"]["decimals"])
    c_t = crisis_threshold([float(x) for x in score_exported(doc, [t for t, _ in dev])[:, 0]], [int(y) for _, y in dev])
    doc |= {"intercept": [doc["intercept"][0] - logit(c_t) + logit(threshold)], "head_cutoff": c_t}
    write_bundle(model, out, FIXTURE_CNN / "crisis.onnx", threshold, "fixture-encoder-head", protocol,
                 PARITY_TEXTS + ANALYZER_CASES + FIXTURE_TFIDF_WINS, (bert, tokenizer),
                 {"weight": w, "bias": b - logit(c_h) + logit(threshold), "threshold": threshold}, crisis_tfidf={"doc": doc, "threshold": threshold})


def record_parity(name: str, protocol: dict, run=subprocess.run) -> dict:
    """Build the bundle, run the browser parity suites on it, and record browser_parity in final/quiz-effect.json."""
    hashes = bundle(name, protocol)
    out = resolve(protocol, protocol["browser"]["bundle_dir"])
    r = run(["npx", "vitest", "run", "test/classify.test.js", "test/tfidf.test.js", "test/wordpiece.test.js"], cwd=HERE / "web",
            env={**os.environ, "QCNN_BUNDLE_DIR": str(out)}, capture_output=True, text=True)
    parity = out / "parity.json"
    rec = {"status": "pass" if r.returncode == 0 else "fail", "candidate": name,
           "tolerance": protocol["production"]["ship"]["parity_tolerance"],
           "n_texts": len(json.loads(parity.read_text())) if parity.exists() else None, "bundle_sha256": hashes,
           "at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    if r.returncode != 0:
        rec["detail"] = f"{r.stdout}{r.stderr}"[-2000:]
    path = resolve(protocol, protocol["final_dir"]) / "quiz-effect.json"
    data = json.loads(path.read_text()) if path.exists() else {}
    data["browser_parity"] = rec  # other keys (ranking, crisis) are kept
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2))
    return rec


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m qexp.browser")
    ap.add_argument("--protocol", type=Path, default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("bundle").add_argument("name")
    sub.add_parser("fixture")
    sub.add_parser("parity").add_argument("name")
    a = ap.parse_args(argv)
    p = load_protocol(a.protocol) if a.protocol else load_protocol()
    if a.cmd == "bundle":
        print(json.dumps(bundle(a.name, p), indent=2))
    elif a.cmd == "parity":
        print(json.dumps(record_parity(a.name, p), indent=2))
    else:
        fixture_bundle(FIXTURE_TFIDF, p)
        print(FIXTURE_TFIDF)
        fixture_bundle_encoder(FIXTURE_ENCODER, p)
        print(FIXTURE_ENCODER)
        fixture_bundle_encoder_head(FIXTURE_ENCODER_HEAD, p)
        print(FIXTURE_ENCODER_HEAD)


if __name__ == "__main__":
    main()
