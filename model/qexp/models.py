"""Model families behind one interface: fit(texts, y) / predict_proba(texts) -> [N, 7] / save(dir).

Every family returns all-zero scores for text with no tokens, as qcnn.export.predict and classify.js do.
"""
import hashlib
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


def cache_key(text: str) -> str:
    """Embedding cache id: the raw text, not normalize(text), because the encoder sees raw text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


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
        self.net, ck = load_ckpt(self.ckpt, vocab)
        if ck["labels"] != LABELS:
            raise ConfigError(f"cnn_ckpt: label order {ck['labels']} != {LABELS}")
        self.vocab = ck["vocab"]
        if vocab is not None and Vocab.load(vocab).tokens != self.vocab.tokens:
            raise ConfigError(f"cnn_ckpt: vocab {vocab} differs from the one embedded in {self.ckpt}")

    def fit(self, texts: list[str], y: np.ndarray) -> "CnnCheckpoint":
        return self

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        return _mask_empty(texts, lambda xs: np.array([predict(self.net, self.vocab, t) for t in xs]))

    def save(self, d: Path) -> list[Path]:
        d = Path(d)
        meta = _write_meta(d, self.family, self.cfg)
        shutil.copy2(self.ckpt, d / "emotion.pt")
        self.vocab.save(d / "vocab.json")  # frozen candidates keep the file: legacy checkpoints need it to load
        return [meta, d / "emotion.pt", d / "vocab.json"]

    @classmethod
    def load(cls, d: Path, cfg: dict) -> "CnnCheckpoint":
        return cls(cfg, Path(d) / "emotion.pt", Path(d) / "vocab.json")


def _embed(texts: list[str], model: str, revision: str) -> np.ndarray:
    """Sentence embeddings from a pinned model revision on CPU. The one seam tests stub."""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as e:
        raise ImportError("encoder_lr needs sentence-transformers: `.venv/bin/python -m pip install -c requirements.lock "
                          "sentence-transformers`, then re-freeze requirements.lock") from e
    return SentenceTransformer(model, revision=revision, device="cpu").encode(texts, normalize_embeddings=True)


class EncoderLinear:
    """Frozen sentence encoder + one logistic regression per label. Embeddings are cached on disk by raw-text hash."""
    family = "encoder_lr"
    RULES = {"model": lambda v: isinstance(v, str) and v != "", "revision": lambda v: isinstance(v, str) and v != "",
             "C": lambda v: isinstance(v, (int, float)) and v > 0, "class_weight": ("none", "balanced"),
             "max_iter": lambda v: isinstance(v, int) and v > 0, "seed": lambda v: isinstance(v, int),
             "cache_dir": lambda v: isinstance(v, str) and v != ""}

    def __init__(self, cfg: dict, clf=None):
        _require(cfg, self.RULES)
        self.cfg, self.clf = cfg, clf
        self.write_cache = True  # final.load_frozen turns this off: holdout text must never be cached in the repo
        key = hashlib.sha256(f"{cfg['model']}@{cfg['revision']}@raw".encode()).hexdigest()[:12]  # @raw: never read pre-raw-key caches
        self.cache = Path(cfg["cache_dir"]) / f"emb-{key}.npz"

    def _vectors(self, texts: list[str]) -> np.ndarray:
        known = {}
        if self.cache.exists():
            z = np.load(self.cache)
            known = dict(zip(z["ids"].tolist(), z["vecs"]))
        ids = [cache_key(t) for t in texts]
        missing = list(dict.fromkeys(t for t, i in zip(texts, ids) if i not in known))
        if missing:
            vecs = _embed(missing, self.cfg["model"], self.cfg["revision"])
            known.update(zip(map(cache_key, missing), vecs))
            if not self.write_cache:
                return np.array([known[i] for i in ids])
            self.cache.parent.mkdir(parents=True, exist_ok=True)
            all_ids = list(known)
            np.savez(self.cache, ids=np.array(all_ids), vecs=np.array([known[i] for i in all_ids]))
        return np.array([known[i] for i in ids])

    def fit(self, texts: list[str], y: np.ndarray) -> "EncoderLinear":
        keep = [i for i, t in enumerate(texts) if tokenize(t)]
        cw = None if self.cfg["class_weight"] == "none" else self.cfg["class_weight"]
        self.clf = OneVsRestClassifier(LogisticRegression(C=self.cfg["C"], class_weight=cw, max_iter=self.cfg["max_iter"]))
        self.clf.fit(self._vectors([texts[i] for i in keep]), np.asarray(y, int)[keep])
        return self

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        return _mask_empty(texts, lambda xs: self.clf.predict_proba(self._vectors(xs)))

    def save(self, d: Path) -> list[Path]:
        d = Path(d)
        meta = _write_meta(d, self.family, self.cfg)
        joblib.dump(self.clf, d / "head.joblib")
        return [meta, d / "head.joblib"]

    @classmethod
    def load(cls, d: Path, cfg: dict) -> "EncoderLinear":
        return cls(cfg, joblib.load(Path(d) / "head.joblib"))


class Ensemble:
    """Weighted mean of member models' probabilities. trials.resolved() fills member_configs from member trial ids."""
    family = "ensemble"
    RULES = {"members": lambda v: isinstance(v, list) and len(v) >= 2 and all(isinstance(x, str) for x in v),
             "member_configs": lambda v: isinstance(v, list) and all(isinstance(x, dict) for x in v)}

    def __init__(self, cfg: dict, members: list | None = None):
        w = cfg.get("weights")
        if not (isinstance(w, list) and len(w) == len(cfg.get("members") or []) and all(isinstance(x, (int, float)) and x > 0 for x in w)
                and abs(sum(w) - 1) < 1e-9):
            raise ConfigError(f"ensemble: weights {w!r} must be positive, one per member, and sum to 1")
        _require(cfg, self.RULES)
        if len(cfg["member_configs"]) != len(cfg["members"]):
            raise ConfigError("ensemble: member_configs do not match members")
        self.cfg = cfg
        self.members = members or [build(c) for c in cfg["member_configs"]]

    def fit(self, texts: list[str], y: np.ndarray) -> "Ensemble":
        self.members = [m.fit(texts, y) for m in self.members]
        return self

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        return sum(w * m.predict_proba(texts) for w, m in zip(self.cfg["weights"], self.members))

    def save(self, d: Path) -> list[Path]:
        d = Path(d)
        out = [_write_meta(d, self.family, self.cfg)]
        for i, m in enumerate(self.members):
            out += m.save(d / f"member{i}")
        return out

    @classmethod
    def load(cls, d: Path, cfg: dict) -> "Ensemble":
        return cls(cfg, [load_model(Path(d) / f"member{i}") for i in range(len(cfg["members"]))])


FAMILIES: dict[str, type] = {"tfidf_lr": TfidfLinear, "cnn_ckpt": CnnCheckpoint, "encoder_lr": EncoderLinear, "ensemble": Ensemble}


def build(config: dict):
    fam = FAMILIES.get(config.get("family"))
    if fam is None:
        raise ConfigError(f"unknown family {config.get('family')!r}; known: {sorted(FAMILIES)}")
    return fam(config)


def load_model(d: Path):
    meta = json.loads((Path(d) / "model.json").read_text())
    return FAMILIES[meta["family"]].load(Path(d), meta["config"])
