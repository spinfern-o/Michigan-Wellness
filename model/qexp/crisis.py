"""The crisis classifier under its own protocol: threshold from dev positives (qcnn.train.crisis_threshold: highest all-positive cutoff minus a 0.10 margin),
recall and false-positive rate on dev and test with Wilson intervals. With --external DIR, also on DIR/crisis.csv (outside the repo),
per post and per user (`group`). Only aggregate numbers are written or printed, never text, group ids or the path."""
import argparse
import csv
import hashlib
import io
import json
import re
from pathlib import Path

from scipy.stats import norm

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


def _external(protocol: dict, rows: list[dict], sha: str, model, vocab, t: float, ci: float) -> dict:
    s = [predict(model, vocab, r["text"])[0] for r in rows]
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


def report(protocol: dict, external: Path | None = None) -> dict:
    c, ci = protocol["crisis"], protocol["final"]["ci"]
    if external is not None:  # validate fully before anything is scored or written
        ext_rows, sha = _read_external(protocol, external)
    ck = resolve(protocol, c["checkpoint"])
    model, meta = load_ckpt(ck)
    vocab = meta["vocab"]
    seed = resolve(protocol, c["seed_csv"])
    out = {"checkpoint": c["checkpoint"], "checkpoint_sha256": sha256_file(ck),
           "negatives_note": "dev/test negatives are the seed's hand-written hard negatives only (qcnn/train.py takes no "
                             "GoEmotions negatives for dev/test), so FPR says nothing about ordinary answers"}
    scored = {}
    for split in ("dev", "test"):
        rows = _crisis_rows(seed, split)
        scored[split] = ([predict(model, vocab, t)[0] for t, _ in rows], [int(y) for _, y in rows])
    t = crisis_threshold(*scored["dev"])
    out["threshold"] = t
    out["min_dev_positive"] = min(s for s, y in zip(*scored["dev"]) if y)
    for split, (s, y) in scored.items():
        out[split] = _split(s, y, t, ci)
    # the ordinary-answer probe: team-written emotion rows, never crisis training (the same set as scripts/crisis_loop.py PROBE)
    probe = []
    for key in ("seed_csv", "dev_csv"):
        with open(resolve(protocol, protocol["data"][key]), newline="", encoding="utf-8") as fh:
            probe += [predict(model, vocab, r["text"])[0] for r in csv.DictReader(fh)]
    flagged = sum(v >= t for v in probe)
    out["probe"] = {"count": flagged, "n": len(probe), "rate": flagged / len(probe),
                    "sources": [protocol["data"]["seed_csv"], protocol["data"]["dev_csv"]]}
    if external is not None:
        out["external"] = _external(protocol, ext_rows, sha, model, vocab, t, ci)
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
    print(json.dumps(report(p, a.external), indent=2))


if __name__ == "__main__":
    main()
