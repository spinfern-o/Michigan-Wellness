"""The crisis classifier under its own protocol: threshold from dev positives (qcnn.train.crisis_threshold: highest all-positive cutoff minus a 0.10 margin),
recall and false-positive rate on dev and test with Wilson intervals. With --external DIR, also on DIR/crisis.csv (outside the repo),
per post and per user (`group`). Only aggregate numbers are written or printed, never text, group ids or the path."""
import argparse
import csv
import hashlib
import io
import json
import math
import re
from pathlib import Path

import numpy as np
from scipy.stats import norm

import qexp.models

from qcnn.data import _crisis_rows
from qcnn.export import MAX_LEN, predict
from qcnn.model import load_ckpt
from qcnn.tokenize import tokenize
from qcnn.train import crisis_threshold
from qexp.audit import cross_near_duplicates
from qexp.holdout import _outside_repo
from qexp.protocol import load_protocol, resolve, sha256_file

EXTERNAL_COLUMNS = {"text", "label", "group", "source"}
EXTERNAL_LABELS = {"0", "1", "exclude"}
SOURCE_SLUG = re.compile(r"[a-z0-9-]{1,40}")
HEAD_FORMAT = "minilm_crisis_head/1"
HEAD_KEYS = {"format", "model", "revision", "max_tokens", "weight", "bias", "head_cutoff", "threshold", "cnn", "cnn_sha256"}
HEAD_DIM, HEAD_MAX_TOKENS = 384, 256
UNION_FORMAT = "crisis_union/1"
UNION_KEYS = {"format", "cnn", "cnn_sha256", "threshold", "minilm", "minilm_sha256", "tfidf"}
TFIDF_KEYS = {"format", "labels", "space", "blocks", "coef", "intercept", "head_cutoff"}
BLOCK_KEYS = {"name", "analyzer", "ngram", "sublinear_tf", "terms", "idf"}


def wilson(k: int, n: int, ci: float) -> tuple[float, float]:
    if n <= 0:
        raise ValueError("wilson interval needs n > 0")
    z = float(norm.ppf((1 + ci) / 2))
    p, z2 = k / n, z * z
    center = (p + z2 / (2 * n)) / (1 + z2 / n)
    half = z * ((p * (1 - p) / n + z2 / (4 * n * n)) ** 0.5) / (1 + z2 / n)
    return max(0.0, center - half), min(1.0, center + half)


def _split(scores, labels, t, ci) -> dict:
    pos = [s for s, y in zip(scores, labels) if y]
    neg = [s for s, y in zip(scores, labels) if not y]
    tp, fp = sum(s >= t for s in pos), sum(s >= t for s in neg)
    return {"n_pos": len(pos), "n_neg": len(neg), "recall": tp / len(pos) if pos else None, "recall_ci": list(wilson(tp, len(pos), ci)) if pos else None,
            "fpr": fp / len(neg) if neg else None, "fpr_ci": list(wilson(fp, len(neg), ci)) if neg else None}


def _read_external(protocol: dict, d: Path) -> tuple[list[dict], str]:
    """Validated rows of d/crisis.csv and the sha256 of the bytes read. Refuses a dir inside the repo, or a crisis.csv that
    resolves into it, before reading anything; errors carry row numbers or byte offsets, never cells."""
    path = _outside_repo(protocol, _outside_repo(protocol, d) / "crisis.csv")  # resolve() follows a symlinked file too
    data = path.read_bytes()
    bad = None
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as e:
        bad = e.start
    if bad is not None:  # raised outside the except, so no exception holding the raw bytes rides along as __context__
        raise ValueError(f"crisis.csv is not UTF-8 at byte {bad}")
    csv.field_size_limit(max(csv.field_size_limit(), len(data)))
    r = csv.DictReader(io.StringIO(text, newline=""))
    if set(r.fieldnames or []) != EXTERNAL_COLUMNS or len(r.fieldnames) != len(EXTERNAL_COLUMNS):
        # never echo the header: a headerless file would put its first data row here
        raise ValueError(f"crisis.csv header has {len(r.fieldnames or [])} columns; it must be exactly {sorted(EXTERNAL_COLUMNS)} "
                         f"(missing: {sorted(EXTERNAL_COLUMNS - set(r.fieldnames or []))})")
    rows = list(r)
    seen, labels = {}, {}
    for n, row in enumerate(rows, 1):  # n = 1-based data row
        if None in row or None in row.values():
            raise ValueError(f"crisis.csv row {n}: wrong number of fields")
        if any("\x00" in v for v in row.values()):
            raise ValueError(f"crisis.csv row {n}: NUL byte")
        if row["label"] not in EXTERNAL_LABELS:
            raise ValueError(f"crisis.csv row {n}: label must be one of {sorted(EXTERNAL_LABELS)}")
        if not row["text"].strip():
            raise ValueError(f"crisis.csv row {n}: empty text")
        if not row["group"].strip():
            raise ValueError(f"crisis.csv row {n}: empty group")
        if not SOURCE_SLUG.fullmatch(row["source"]):
            raise ValueError(f"crisis.csv row {n}: source must match {SOURCE_SLUG.pattern}")
        key = (row["source"], row["group"], row["text"])
        if key in seen:
            raise ValueError(f"crisis.csv row {n}: duplicates row {seen[key]} (same source, group and text)")
        seen[key] = n
        g = labels.setdefault((row["source"], row["group"]), (row["label"], n))
        if g[0] != row["label"]:
            raise ValueError(f"crisis.csv row {n}: label differs from row {g[1]} in the same group")
    if not any(l == "1" for l, _ in labels.values()):
        raise ValueError("crisis.csv has no positive group")
    return rows, hashlib.sha256(data).hexdigest()


def _load_external(protocol: dict, d: Path) -> list[dict]:
    return _read_external(protocol, d)[0]


def _external_block(rows: list[dict], s: list[float], idx: list[int], t: float, ci: float) -> dict:
    groups = {}
    for i in idx:
        groups.setdefault((rows[i]["source"], rows[i]["group"]), []).append(i)
    g = [(max(s[i] for i in v), rows[v[0]]["label"]) for v in groups.values()]  # a user is flagged if any post is
    post = [i for i in idx if rows[i]["label"] != "exclude"]
    return {"post": _split([s[i] for i in post], [rows[i]["label"] == "1" for i in post], t, ci),
            "group": _split([m for m, l in g if l != "exclude"], [l == "1" for m, l in g if l != "exclude"], t, ci),
            "excluded": {"n_groups": sum(l == "exclude" for _, l in g), "n_posts": sum(rows[i]["label"] == "exclude" for i in idx),
                         "flagged_groups": sum(m >= t for m, l in g if l == "exclude")},
            "share_posts_over_max_len": sum(len(tokenize(rows[i]["text"])) > MAX_LEN for i in idx) / len(idx)}


def _external(protocol: dict, rows: list[dict], sha: str, score, t: float, ci: float) -> dict:
    s = score([r["text"] for r in rows])
    c = protocol["crisis"]
    # conservative superset of the shipped crisis training text: seed train split + every augment crisis file + GoEmotions train
    train = [x for x, _ in _crisis_rows(resolve(protocol, c["seed_csv"]), "train")]
    for f in sorted(resolve(protocol, protocol["data"]["augment_dir"]).glob("crisis_*.csv")):
        with open(f, newline="", encoding="utf-8") as fh:
            train += [r["text"] for r in csv.DictReader(fh)]
    gtsv = resolve(protocol, protocol["data"]["goemotions_dir"]) / "train.tsv"  # crisis training samples its negatives here
    goemo = [line.split("\t")[0] for line in gtsv.read_text(encoding="utf-8").splitlines()] if gtsv.exists() else []
    posts, cos = [r["text"] for r in rows], protocol["dev_protocol"]["near_dup_cosine"]
    near_c = {i for i, _, _ in cross_near_duplicates(posts, train, cos)}
    near_g = {i for i, _, _ in cross_near_duplicates(posts, goemo, cos)}
    out = {"sha256": sha, **_external_block(rows, s, list(range(len(rows))), t, ci), "near_dup_train_posts": len(near_c | near_g),
           "near_dup_crisis_train_posts": len(near_c), "near_dup_goemotions_posts": len(near_g),
           "near_dup_pool": {"crisis_train": len(train), "goemotions_train": len(goemo)}, "by_source": {}}
    for src in sorted({r["source"] for r in rows}):
        b = _external_block(rows, s, [i for i, r in enumerate(rows) if r["source"] == src], t, ci)
        out["by_source"][src] = b
    acc = sorted(set(protocol["production"]["crisis"]["accepted_external"]) & set(out["by_source"]))
    out["accepted"] = {"sources": acc, "group": _external_block(rows, s, [i for i, r in enumerate(rows) if r["source"] in acc], t, ci)["group"]} if acc else None
    return out


def _logit(p: float) -> float:
    return math.log(p / (1 - p))


def _fin(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def load_head(protocol: dict, path: Path):
    """A validated crisis-head.json (docs/superpowers/plans/2026-12-23-minilm-crisis-head.md, D7) -> (cnn model, cnn vocab,
    head dict). Raises ValueError, before anything is scored or written, on any key, value, encoder pin, CNN path or sha
    mismatch, and when the pinned CNN's own dev-rule cutoff is not the JSON's threshold."""
    try:
        h = json.loads(Path(path).read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise ValueError(f"crisis-head.json is not JSON ({type(e).__name__})") from None
    if not isinstance(h, dict) or set(h) != HEAD_KEYS:
        raise ValueError(f"crisis-head.json keys must be exactly {sorted(HEAD_KEYS)}")
    enc = protocol["defaults"]["encoder_lr"]
    if h["format"] != HEAD_FORMAT or h["model"] != enc["model"] or h["revision"] != enc["revision"] or type(h["max_tokens"]) is not int or h["max_tokens"] != HEAD_MAX_TOKENS:
        raise ValueError("crisis-head.json format, encoder model/revision or max_tokens does not match the protocol")
    w = h["weight"]
    # bounded, not just finite: a huge logit overflows math.exp in report() or pins every score to 1
    ok = lambda x: _fin(x) and abs(x) <= 1e3
    if not (isinstance(w, list) and len(w) == HEAD_DIM and all(map(ok, w)) and ok(h["bias"])):
        raise ValueError(f"crisis-head.json weight must be {HEAD_DIM} numbers and bias a number, each within ±1000")
    if not all(_fin(h[k]) and 0 < h[k] < 1 for k in ("head_cutoff", "threshold")):
        raise ValueError("crisis-head.json head_cutoff and threshold must be in (0, 1)")
    if not isinstance(h["cnn"], str) or not isinstance(h["cnn_sha256"], str):
        raise ValueError("crisis-head.json cnn and cnn_sha256 must be strings")
    ck = resolve(protocol, h["cnn"])
    try:
        _outside_repo(protocol, ck)
    except ValueError:
        pass  # inside the repo: wanted
    else:
        raise ValueError("crisis-head.json cnn must resolve inside the repo")
    if not ck.is_file() or sha256_file(ck) != h["cnn_sha256"]:
        raise ValueError("crisis-head.json cnn_sha256 does not match the CNN checkpoint")
    model, meta = load_ckpt(ck)
    dev = _crisis_rows(resolve(protocol, protocol["crisis"]["seed_csv"]), "dev")
    t = crisis_threshold([predict(model, meta["vocab"], x)[0] for x, _ in dev], [int(y) for _, y in dev])
    if t != h["threshold"]:
        raise ValueError(f"crisis-head.json threshold {h['threshold']} != the CNN's dev-rule cutoff {t}")
    return model, meta["vocab"], h


def _in_repo_sha(protocol: dict, rel, sha, what: str) -> Path:
    if not isinstance(rel, str) or not isinstance(sha, str):
        raise ValueError(f"crisis-union.json {what} and {what}_sha256 must be strings")
    path = resolve(protocol, rel)
    try:
        _outside_repo(protocol, path)
    except ValueError:
        pass  # inside the repo: wanted
    else:
        raise ValueError(f"crisis-union.json {what} must resolve inside the repo")
    if not path.is_file() or sha256_file(path) != sha:
        raise ValueError(f"crisis-union.json {what}_sha256 does not match the file")
    return path


def load_union(protocol: dict, path: Path):
    """A validated crisis-union.json (CNN or MiniLM head or tf-idf head; plan 2026-12-24-better-crisis-fallback, Task 3) ->
    (cnn model, cnn vocab, MiniLM head dict, tf-idf doc). Raises ValueError, before anything is scored or written, on any
    key, format, member sha, threshold, shape or value mismatch, and when the tf-idf head's bias alone reaches the threshold."""
    try:
        u = json.loads(Path(path).read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise ValueError(f"crisis-union.json is not JSON ({type(e).__name__})") from None
    if not isinstance(u, dict) or set(u) != UNION_KEYS or u["format"] != UNION_FORMAT:
        raise ValueError(f"crisis-union.json keys must be exactly {sorted(UNION_KEYS)} and format {UNION_FORMAT}")
    _in_repo_sha(protocol, u["cnn"], u["cnn_sha256"], "cnn")
    mp = _in_repo_sha(protocol, u["minilm"], u["minilm_sha256"], "minilm")
    model, vocab, head = load_head(protocol, mp)  # checks the encoder pin, its CNN's sha and the CNN's dev-rule threshold
    if (head["cnn"], head["cnn_sha256"]) != (u["cnn"], u["cnn_sha256"]):
        raise ValueError("crisis-union.json cnn is not the CNN its MiniLM head pins")
    if not _fin(u["threshold"]) or u["threshold"] != head["threshold"]:
        raise ValueError(f"crisis-union.json threshold {u['threshold']} != the CNN's dev-rule cutoff {head['threshold']}")
    d = u["tfidf"]
    ok = lambda x: _fin(x) and abs(x) <= 1e3
    if not isinstance(d, dict) or set(d) != TFIDF_KEYS or d["format"] != "tfidf_lr/1" or d["labels"] != ["crisis"]:
        raise ValueError(f"crisis-union.json tfidf keys must be exactly {sorted(TFIDF_KEYS)}, format tfidf_lr/1, labels ['crisis']")
    if not (isinstance(d["space"], str) and d["space"] and isinstance(d["blocks"], list) and d["blocks"]):
        raise ValueError("crisis-union.json tfidf space and blocks must be non-empty")
    total = 0
    for b in d["blocks"]:
        if not isinstance(b, dict) or set(b) != BLOCK_KEYS or b["analyzer"] not in ("word", "char_wb") or type(b["sublinear_tf"]) is not bool:
            raise ValueError(f"crisis-union.json tfidf blocks need exactly {sorted(BLOCK_KEYS)} and a word or char_wb analyzer")
        ng = b["ngram"]
        if not (isinstance(ng, list) and len(ng) == 2 and all(type(n) is int for n in ng) and 1 <= ng[0] <= ng[1] <= 10):
            raise ValueError("crisis-union.json tfidf block ngram must be [lo, hi] integers")
        if not (isinstance(b["terms"], list) and all(isinstance(t, str) for t in b["terms"]) and isinstance(b["idf"], list)
                and len(b["idf"]) == len(b["terms"]) and all(map(ok, b["idf"]))):
            raise ValueError("crisis-union.json tfidf block needs one idf, a number within ±1000, per term")
        total += len(b["terms"])
    c, b0 = d["coef"], d["intercept"]
    if not (isinstance(c, list) and len(c) == 1 and isinstance(c[0], list) and len(c[0]) == total and all(map(ok, c[0]))
            and isinstance(b0, list) and len(b0) == 1 and ok(b0[0])):
        raise ValueError(f"crisis-union.json tfidf needs one coef row of {total} numbers and one intercept, each within ±1000")
    if not (_fin(d["head_cutoff"]) and 0 < d["head_cutoff"] < 1):
        raise ValueError("crisis-union.json tfidf head_cutoff must be in (0, 1)")
    if 1 / (1 + math.exp(-b0[0])) >= u["threshold"]:  # else every answer without a known n-gram would be flagged
        raise ValueError("crisis-union.json tfidf bias alone reaches the threshold")
    return model, vocab, head, d


def _format(path: Path):
    try:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None  # load_head raises its own error
    return d.get("format") if isinstance(d, dict) else None


def load_scorer(protocol: dict) -> dict:
    """The [crisis] checkpoint as report() scores it: {"score", "cnn", "logits", "tfidf", "head", "doc", "vocab"}.
    score(texts) -> max of the members (0 for no-token text); cnn(texts); logits(texts) -> the MiniLM head' logits (None
    for no-token text) or None; tfidf(texts) -> the tf-idf head' scores or None. Validates fully before returning."""
    ck = resolve(protocol, protocol["crisis"]["checkpoint"])
    head = doc = None
    if ck.suffix == ".json":
        if _format(ck) == UNION_FORMAT:
            model, vocab, head, doc = load_union(protocol, ck)
        else:
            model, vocab, head = load_head(protocol, ck)
    else:
        model, meta = load_ckpt(ck)
        vocab = meta["vocab"]
    cnn = lambda texts: [predict(model, vocab, x)[0] for x in texts]
    out = {"score": cnn, "cnn": cnn, "logits": None, "tfidf": None, "head": head, "doc": doc, "vocab": vocab, "path": ck}
    if head is None:
        return out
    # max(CNN, head'[, tf-idf']); each head' is exported pre-shifted so head' >= threshold <=> head >= its own cutoff (plan D2)
    w, b = np.array(head["weight"], dtype=np.float64), head["bias"]

    def logits(texts):  # head' logits; None for no-token text, where neither member runs (the CNN's and the browser's rule)
        keep = [i for i, x in enumerate(texts) if vocab.words(x)]
        e = qexp.models._embed([texts[i] for i in keep], head["model"], head["revision"]) if keep else []
        res = [None] * len(texts)
        for i, v in zip(keep, e):
            res[i] = float(np.asarray(v, dtype=np.float64) @ w + b)
        return res

    def tfidf(texts):  # 0 for no-token text (score_exported's rule)
        from qexp.browser import score_exported  # qexp.browser imports this module
        return [float(v) for v in score_exported(doc, texts)[:, 0]] if doc is not None else [0.0] * len(texts)

    sig = lambda z: 1 / (1 + math.exp(-z))
    out.update(logits=logits, tfidf=tfidf if doc is not None else None,
               score=lambda texts: [0.0 if z is None else max(c, sig(z), t) for c, z, t in zip(cnn(texts), logits(texts), tfidf(texts))])
    return out


def report(protocol: dict, external: Path | None = None, heldout_only: bool = False) -> dict:
    c, ci = protocol["crisis"], protocol["final"]["ci"]
    if external is not None:  # validate fully before anything is scored or written
        ext_rows, sha = _read_external(protocol, external)
        if heldout_only:  # the CLI writes the gate's report: a source with a recorded held-out file is scored on that file only
            for src in sorted({r["source"] for r in ext_rows}):
                pin = c.get("external", {}).get(src, {}).get("heldout_sha256")
                if pin and sha != pin:
                    raise ValueError(f"crisis.csv sha256 {sha} is not the recorded held-out file {pin} of source {src}; "
                                     "a model trained on that source may be scored on its held-out users only")
    sc = load_scorer(protocol)
    ck, head, doc, score, cnn, logits = sc["path"], sc["head"], sc["doc"], sc["score"], sc["cnn"], sc["logits"]
    sig = lambda z: 1 / (1 + math.exp(-z))
    seed = resolve(protocol, c["seed_csv"])
    out = {"checkpoint": c["checkpoint"], "checkpoint_sha256": sha256_file(ck),
           "negatives_note": "dev/test negatives are the seed's hand-written hard negatives only (qcnn/train.py takes no "
                             "GoEmotions negatives for dev/test), so FPR says nothing about ordinary answers"}
    scored = {}
    for split in ("dev", "test"):
        rows = _crisis_rows(seed, split)
        scored[split] = (score([x for x, _ in rows]), [int(y) for _, y in rows])
    if head is None:
        t = crisis_threshold(*scored["dev"])
    else:
        dev_cnn = cnn([x for x, _ in _crisis_rows(seed, "dev")])
        t = crisis_threshold(dev_cnn, scored["dev"][1])
        assert t == head["threshold"]  # load_head checked it on the same rows
        mdp = lambda s: min(v for v, y in zip(s, scored["dev"][1]) if y)
        shift = _logit(head["head_cutoff"]) - _logit(t)  # undo the export shift: the head's own scale, where cutoff applies
        raw = [0.0 if z is None else sig(z + shift) for z in logits([x for x, _ in _crisis_rows(seed, "dev")])]
        out["members"] = {"cnn": {"threshold": t, "min_dev_positive": mdp(dev_cnn)},
                          "head": {"cutoff": head["head_cutoff"], "min_dev_positive": mdp(raw)}}
        if doc is not None:  # the tf-idf head on its own scale: odds times exp(shift), exact at 0 and 1
            k = math.exp(_logit(doc["head_cutoff"]) - _logit(t))
            own = [v * k / (v * k + 1 - v) for v in sc["tfidf"]([x for x, _ in _crisis_rows(seed, "dev")])]
            out["members"]["tfidf"] = {"cutoff": doc["head_cutoff"], "min_dev_positive": mdp(own)}
    out["threshold"] = t
    out["min_dev_positive"] = min(s for s, y in zip(*scored["dev"]) if y)
    for split, (s, y) in scored.items():
        out[split] = _split(s, y, t, ci)
    # the ordinary-answer probe: team-written emotion rows, never crisis training (the same set as scripts/crisis_loop.py PROBE)
    probe = []
    for key in ("seed_csv", "dev_csv"):
        with open(resolve(protocol, protocol["data"][key]), newline="", encoding="utf-8") as fh:
            probe += score([r["text"] for r in csv.DictReader(fh)])
    flagged = sum(v >= t for v in probe)
    out["probe"] = {"count": flagged, "n": len(probe), "rate": flagged / len(probe),
                    "sources": [protocol["data"]["seed_csv"], protocol["data"]["dev_csv"]]}
    if external is not None:
        out["external"] = _external(protocol, ext_rows, sha, score, t, ci)
    path = resolve(protocol, protocol["final_dir"]) / "crisis-report.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2))
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m qexp.crisis")
    ap.add_argument("--protocol", type=Path, default=None)
    ap.add_argument("--external", type=Path, default=None, help="dir outside the repo holding crisis.csv (text,label,group,source)")
    a = ap.parse_args(argv)
    p = load_protocol(a.protocol) if a.protocol else load_protocol()
    print(json.dumps(report(p, a.external, heldout_only=True), indent=2))


if __name__ == "__main__":
    main()
