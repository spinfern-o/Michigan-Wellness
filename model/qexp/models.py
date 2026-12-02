"""Model families behind one interface: fit(texts, y) / predict_proba(texts) -> [N, 7] / save(dir).

Every family returns all-zero scores for text with no tokens, as qcnn.export.predict and classify.js do.
"""
import json
import re
import shutil
from pathlib import Path

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from qcnn.data import LABELS
from qcnn.export import predict
from qcnn.model import load_ckpt
from qcnn.tokenize import Vocab, normalize, tokenize
from qexp.protocol import sha256_file


class ConfigError(ValueError):
    pass


def _require(cfg: dict, allowed: dict) -> None:
    """allowed maps key -> tuple of allowed values, or a predicate."""
    for k, rule in allowed.items():
        if k not in cfg:
            raise ConfigError(f"{cfg.get('family')}: missing config key {k!r}")
        ok = rule(cfg[k]) if callable(rule) else cfg[k] in rule
        if not ok:
            raise ConfigError(f"{cfg.get('family')}: bad value {k}={cfg[k]!r}")


def _mask_empty(texts: list[str], fn) -> np.ndarray:
    """No-token rule: rows without tokens score 0 and never reach the model."""
    out = np.zeros((len(texts), len(LABELS)))
    keep = [i for i, t in enumerate(texts) if tokenize(t)]
    if keep:
        out[keep] = fn([texts[i] for i in keep])
    return out


def _write_meta(d: Path, family: str, cfg: dict) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    (d / "model.json").write_text(json.dumps({"family": family, "config": cfg}, indent=2))
    return d / "model.json"


_ngram = lambda v: isinstance(v, (list, tuple)) and len(v) == 2 and all(isinstance(x, int) for x in v) and 1 <= v[0] <= v[1]


class TfidfLinear:
    family = "tfidf_lr"
    RULES = {
        "tokenizer": ("qcnn", "sklearn"), "features": ("word", "char", "word+char"),
        "word_ngram": _ngram, "char_ngram": _ngram, "sublinear_tf": (True, False),
        "min_df": lambda v: isinstance(v, int) and v >= 1, "C": lambda v: isinstance(v, (int, float)) and v > 0,
        "class_weight": ("none", "balanced"), "estimator": ("logreg", "linear_svc"),
        "max_iter": lambda v: isinstance(v, int) and v > 0, "seed": lambda v: isinstance(v, int),
    }

    def __init__(self, cfg: dict, pipe: Pipeline | None = None):
        _require(cfg, self.RULES)
        self.cfg, self.pipe = cfg, pipe

    def _pipeline(self) -> Pipeline:
        c = self.cfg
        common = dict(sublinear_tf=c["sublinear_tf"], min_df=c["min_df"])
        if c["tokenizer"] == "qcnn":  # same normalization and tokens as the browser
            word = TfidfVectorizer(tokenizer=tokenize, token_pattern=None, lowercase=False, ngram_range=tuple(c["word_ngram"]), **common)
            char = TfidfVectorizer(analyzer="char_wb", preprocessor=normalize, lowercase=False, ngram_range=tuple(c["char_ngram"]), **common)
        else:  # sklearn defaults, as in the historical baseline
            word = TfidfVectorizer(ngram_range=tuple(c["word_ngram"]), **common)
            char = TfidfVectorizer(analyzer="char_wb", ngram_range=tuple(c["char_ngram"]), **common)
        feats = {"word": word, "char": char, "word+char": FeatureUnion([("word", word), ("char", char)])}[c["features"]]
        cw = None if c["class_weight"] == "none" else c["class_weight"]
        if c["estimator"] == "logreg":
            est = LogisticRegression(C=c["C"], class_weight=cw, max_iter=c["max_iter"])
        else:
            est = CalibratedClassifierCV(LinearSVC(C=c["C"], class_weight=cw, max_iter=c["max_iter"], random_state=c["seed"]))
        return Pipeline([("feats", feats), ("clf", OneVsRestClassifier(est))])

    def fit(self, texts: list[str], y: np.ndarray) -> "TfidfLinear":
        keep = [i for i, t in enumerate(texts) if tokenize(t)]
        self.pipe = self._pipeline().fit([texts[i] for i in keep], np.asarray(y, int)[keep])
        return self

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        return _mask_empty(texts, lambda xs: self.pipe.predict_proba(xs))

    def save(self, d: Path) -> list[Path]:
        d = Path(d)
        meta = _write_meta(d, self.family, self.cfg)
        joblib.dump(self.pipe, d / "model.joblib")
        return [meta, d / "model.joblib"]

    @classmethod
    def load(cls, d: Path, cfg: dict) -> "TfidfLinear":
        return cls(cfg, joblib.load(Path(d) / "model.joblib"))


class CnnCheckpoint:
    """The existing TextCNN as a fixed scorer: fit is a no-op."""
    family = "cnn_ckpt"
    RULES = {"checkpoint": lambda v: isinstance(v, str) and v != "",
             "checkpoint_sha256": lambda v: isinstance(v, str) and re.fullmatch(r"[0-9a-f]{64}", v) is not None}

    def __init__(self, cfg: dict, ckpt: Path | None = None, vocab: Path | None = None):
        _require(cfg, self.RULES)
        self.cfg = cfg
        self.ckpt = Path(ckpt or cfg["checkpoint"])
        if not self.ckpt.exists():
            raise ConfigError(f"cnn_ckpt: checkpoint {self.ckpt} not found")
        got = sha256_file(self.ckpt)
        if got != cfg["checkpoint_sha256"]:
            raise ConfigError(f"cnn_ckpt: {self.ckpt} sha256 {got} != configured {cfg['checkpoint_sha256']}")
        self.net, ck = load_ckpt(self.ckpt)
        if ck["labels"] != LABELS:
            raise ConfigError(f"cnn_ckpt: label order {ck['labels']} != {LABELS}")
        self.vocab_path = Path(vocab or ck["vocab_path"])
        self.vocab = Vocab.load(self.vocab_path)

    def fit(self, texts: list[str], y: np.ndarray) -> "CnnCheckpoint":
        return self

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        return _mask_empty(texts, lambda xs: np.array([predict(self.net, self.vocab, t) for t in xs]))

    def save(self, d: Path) -> list[Path]:
        d = Path(d)
        meta = _write_meta(d, self.family, self.cfg)
        shutil.copy2(self.ckpt, d / "emotion.pt")
        shutil.copy2(self.vocab_path, d / "vocab.json")
        return [meta, d / "emotion.pt", d / "vocab.json"]

    @classmethod
    def load(cls, d: Path, cfg: dict) -> "CnnCheckpoint":
        return cls(cfg, Path(d) / "emotion.pt", Path(d) / "vocab.json")


FAMILIES: dict[str, type] = {"tfidf_lr": TfidfLinear, "cnn_ckpt": CnnCheckpoint}


def build(config: dict):
    fam = FAMILIES.get(config.get("family"))
    if fam is None:
        raise ConfigError(f"unknown family {config.get('family')!r}; known: {sorted(FAMILIES)}")
    return fam(config)


def load_model(d: Path):
    meta = json.loads((Path(d) / "model.json").read_text())
    return FAMILIES[meta["family"]].load(Path(d), meta["config"])
