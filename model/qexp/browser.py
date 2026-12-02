"""Run a frozen tfidf_lr model in the browser: export it to JSON, score that JSON in Python exactly as
web/src/tfidf.js does, and write the deploy bundle and parity fixtures."""
import math
import re
from collections import Counter

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion

from qcnn.data import LABELS
from qcnn.tokenize import tokenize

FORMAT = "tfidf_lr/1"
PY_SPACE = "".join(chr(c) for c in range(0x110000) if chr(c).isspace())  # what str.split() splits on
_DEFAULTS = TfidfVectorizer().get_params()
_FIXED = ("token_pattern", "lowercase", "strip_accents", "norm", "use_idf", "binary", "preprocessor", "tokenizer", "stop_words")
WORD_RE = re.compile(_DEFAULTS["token_pattern"])  # (?u)\b\w\w+\b: maximal runs of 2+ word characters

ANALYZER_CASES = ["I’m fine, really — fine.", "DON'T   stop\t\tnow\n\nplease", "naïve café", "naïve café",
                  "ΟΔΥΣΣΕΥΣ ΣΟΦΟΣ", "İstanbul IŞIK", "x² + y² = 10_000", "🙂🙂 happy 😢", "a b c d e", "日本語のテキスト",
                  " non breaking space", "﻿bom start", "sep\x1cfile\x1dgroup", "tab\tand line",
                  "xq 0v xj", "so tired after the exam " * 1000]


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
