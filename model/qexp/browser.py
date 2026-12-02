"""Run a frozen tfidf_lr model in the browser: export it to JSON, score that JSON in Python exactly as
web/src/tfidf.js does, and write the deploy bundle and parity fixtures."""
import argparse
import json
import math
import os
import re
import shutil
import subprocess
from collections import Counter
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion

from qcnn.data import LABELS, load_emotion_seed
from qcnn.export import MAX_LEN, PARITY_TEXTS, _to_onnx
from qcnn.model import load_ckpt
from qcnn.tokenize import Vocab, tokenize
from qexp.protocol import load_protocol, resolve, sha256_file

HERE = Path(__file__).resolve().parent.parent
FIXTURE_CNN = HERE / "web" / "test" / "fixtures"            # tiny CNN bundle the JS tests already use (crisis side)
FIXTURE_TFIDF = HERE / "web" / "test" / "fixtures-tfidf"    # tiny TF-IDF bundle written by fixture_bundle
FIXTURE_SEED = HERE / "tests" / "fixtures" / "umich_emotion_seed.csv"
EMOTION_FILE = "emotion-tfidf.json"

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


def _opset(onnx_path: Path) -> int:
    import onnx
    return next(o.version for o in onnx.load(str(onnx_path)).opset_import if o.domain == "")


def _crisis_scores(onnx_path: Path, vocab: Vocab, texts: list[str]) -> list[float]:
    """Python-side crisis scores from the same ONNX file the browser runs (no tokens -> 0, as classify.js does)."""
    import onnxruntime as ort
    sess = ort.InferenceSession(str(onnx_path))
    return [0.0 if not tokenize(t) else float(sess.run(["probs"], {"ids": np.array([vocab.encode(t, MAX_LEN)], dtype=np.int64)})[0][0][0])
            for t in texts]


def write_bundle(model, out: Path, crisis_onnx: Path, vocab: Path, crisis_threshold: float, version: str,
                 protocol: dict, parity_texts: list[str]) -> dict[str, str]:
    """emotion-tfidf.json + crisis.onnx + vocab.json + meta.json + parity.json + analyzer.json; returns {file: sha256}."""
    b, tol = protocol["browser"], protocol["production"]["ship"]["parity_tolerance"]
    doc = export_tfidf(model, b["decimals"])
    blob = json.dumps(doc, ensure_ascii=False, separators=(",", ":")).encode()
    if len(blob) / 1e6 > b["max_emotion_mb"]:
        raise ValueError(f"{EMOTION_FILE} is {len(blob) / 1e6:.1f} MB > browser.max_emotion_mb {b['max_emotion_mb']}")
    emotion = model.predict_proba(parity_texts)
    drift = float(np.abs(score_exported(doc, parity_texts) - emotion).max())
    if drift > tol / 10:  # the rounded export must stay well inside the browser parity tolerance
        raise ValueError(f"exported model drifts {drift:.2e} from Python, more than parity_tolerance/10 = {tol / 10:.0e}")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    stale = out / "emotion.onnx"  # left by python -m qcnn.export; a TF-IDF bundle must not ship a second emotion model
    if stale.exists():
        stale.unlink()
    (out / EMOTION_FILE).write_bytes(blob)
    for src, name in ((Path(crisis_onnx), "crisis.onnx"), (Path(vocab), "vocab.json")):
        if src.resolve() != (out / name).resolve():
            shutil.copyfile(src, out / name)
    meta = {"labels": list(LABELS), "maxLen": MAX_LEN, "crisisThreshold": crisis_threshold, "version": version,
            "opset": _opset(out / "crisis.onnx"), "emotion": {"type": "tfidf_lr", "file": EMOTION_FILE}, "parityTolerance": tol}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    v = Vocab.load(out / "vocab.json")
    crisis = _crisis_scores(out / "crisis.onnx", v, parity_texts)
    parity = [{"text": t, "ids": v.encode(t, MAX_LEN), "emotion": [float(x) for x in e], "crisis": c}
              for t, e, c in zip(parity_texts, emotion, crisis)]
    (out / "parity.json").write_text(json.dumps(parity, indent=1, ensure_ascii=False))
    (out / "analyzer.json").write_text(json.dumps(analyzer_cases(model, ANALYZER_CASES), indent=1, ensure_ascii=False))
    written = (EMOTION_FILE, "crisis.onnx", "vocab.json", "meta.json", "parity.json", "analyzer.json")
    return {f: sha256_file(out / f) for f in written}


def bundle(name: str, protocol: dict) -> dict[str, str]:
    """The deploy bundle for frozen candidate `name` in browser.bundle_dir, with the crisis CNN exported to ONNX."""
    from qexp.data import _csv_rows
    from qexp.final import load_frozen
    report = resolve(protocol, protocol["final_dir"]) / "crisis-report.json"
    if not report.exists():
        raise RuntimeError(f"{report} missing: run python -m qexp.crisis first (it sets the crisis threshold)")
    model, _, _ = load_frozen(resolve(protocol, protocol["frozen_dir"]) / name)
    net, ck = load_ckpt(resolve(protocol, protocol["crisis"]["checkpoint"]))
    vp = Path(ck["vocab_path"])
    out = resolve(protocol, protocol["browser"]["bundle_dir"])
    out.mkdir(parents=True, exist_ok=True)
    _to_onnx(net, out / "crisis.onnx")
    dev = [t for t, _ in _csv_rows(resolve(protocol, protocol["data"]["dev_csv"]))]
    return write_bundle(model, out, out / "crisis.onnx", vp if vp.is_absolute() else resolve(protocol, str(vp)),
                        json.loads(report.read_text())["threshold"], f"{name} {date.today().isoformat()}", protocol,
                        PARITY_TEXTS + ANALYZER_CASES + dev)


def fixture_bundle(out: Path, protocol: dict) -> None:
    """A tiny TF-IDF bundle for the JS tests: trained on the seed fixture, crisis side copied from FIXTURE_CNN."""
    from qexp.models import build
    rows = load_emotion_seed(FIXTURE_SEED, "train")
    cfg = {**protocol["defaults"]["tfidf_lr"], "family": "tfidf_lr", "tokenizer": "sklearn", "features": "word+char", "seed": protocol["seed"]}
    model = build(cfg).fit([t for t, _ in rows], np.array([y for _, y in rows]) > 0.5)
    threshold = json.loads((FIXTURE_CNN / "meta.json").read_text())["crisisThreshold"]
    write_bundle(model, out, FIXTURE_CNN / "crisis.onnx", FIXTURE_CNN / "vocab.json", threshold, "fixture-tfidf", protocol,
                 PARITY_TEXTS + ANALYZER_CASES)


def record_parity(name: str, protocol: dict, run=subprocess.run) -> dict:
    """Build the bundle, run the browser parity suites on it, and record browser_parity in final/quiz-effect.json."""
    hashes = bundle(name, protocol)
    out = resolve(protocol, protocol["browser"]["bundle_dir"])
    r = run(["npx", "vitest", "run", "test/classify.test.js", "test/tfidf.test.js"], cwd=HERE / "web",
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


if __name__ == "__main__":
    main()
