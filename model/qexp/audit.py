"""Phase 2: data manifest, duplicate and near-duplicate groups, and an out-of-repo review sample.

MANIFEST.json and groups.csv hold hashes, counts and row ids only, never text. The review sample contains
benchmark text, so it is written only to a directory outside the repo.
"""
import argparse
import csv
import hashlib
import json
import random
from pathlib import Path

from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from qcnn.data import LABELS
from qcnn.tokenize import normalize
from qexp.holdout import _outside_repo
from qexp.protocol import load_protocol, resolve, sha256_file

DEDUP_NGRAM = (3, 5)  # the near-duplicate method itself; the tunable is dev_protocol.near_dup_cosine


def row_id(text: str) -> str:
    return hashlib.sha256(normalize(text).encode()).hexdigest()[:16]


def near_duplicate_pairs(texts: list[str], threshold: float) -> list[tuple[int, int, float]]:
    # shortcut: char TF-IDF cosine finds lexical paraphrases only; add encoder cosine if Task 8 is installed and audits miss semantic paraphrases
    if len(texts) < 2:
        return []
    x = TfidfVectorizer(analyzer="char_wb", ngram_range=DEDUP_NGRAM, preprocessor=normalize, lowercase=False).fit_transform(texts)
    sim = (x @ x.T).tocoo()
    return sorted((int(i), int(j), float(v)) for i, j, v in zip(sim.row, sim.col, sim.data) if i < j and v >= threshold)


def cross_near_duplicates(a: list[str], b: list[str], threshold: float) -> list[tuple[int, int, float]]:
    """(i in a, j in b, cosine) pairs at or above threshold; a x b only, so large pools stay cheap."""
    if not a or not b:
        return []
    v = TfidfVectorizer(analyzer="char_wb", ngram_range=DEDUP_NGRAM, preprocessor=normalize, lowercase=False).fit(a + b)
    sim = (v.transform(a) @ v.transform(b).T).tocoo()
    return sorted((int(i), int(j), float(s)) for i, j, s in zip(sim.row, sim.col, sim.data) if s >= threshold)


def union_groups(n: int, pairs) -> list[int]:
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b, *_ in pairs:
        ra, rb = find(a), find(b)
        parent[max(ra, rb)] = min(ra, rb)  # the smallest index names the group: deterministic
    return [find(i) for i in range(n)]


def _files(protocol: dict) -> list[str]:
    d = protocol["data"]
    return [d["seed_csv"], d["dev_csv"], d["benchmark_csv"]]


def _all_rows(protocol: dict) -> list[dict]:
    rows = []
    for rel in _files(protocol):
        with open(resolve(protocol, rel), newline="") as f:
            for line, r in enumerate(csv.DictReader(f), start=2):
                labels = r["labels"].split(";")
                bad = set(labels) - set(LABELS)
                if bad:
                    raise ValueError(f"{rel}:{line}: unknown label(s) {sorted(bad)}")
                rows.append({"file": rel, "split": r["split"], "line": line, "text": r["text"], "labels": labels, "row_id": row_id(r["text"])})
    return rows


def _groups(protocol: dict, rows: list[dict]) -> tuple[list[int], list[tuple[int, int, float]]]:
    near = near_duplicate_pairs([r["text"] for r in rows], protocol["dev_protocol"]["near_dup_cosine"])
    first: dict[str, int] = {}
    exact = []
    for i, r in enumerate(rows):
        if r["row_id"] in first:
            exact.append((first[r["row_id"]], i, 1.0))
        first.setdefault(r["row_id"], i)
    return union_groups(len(rows), exact + near), near


def data_version(manifest: dict) -> str:
    lines = sorted(f"{p}:{v['sha256']}" for p, v in manifest["files"].items())
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()[:12]


def build_manifest(protocol: dict) -> dict:
    rows = _all_rows(protocol)
    _, near = _groups(protocol, rows)
    loc = lambda r: f"{r['file']}:{r['line']}"
    files = {}
    for rel in _files(protocol):
        splits: dict[str, dict] = {}
        for r in (r for r in rows if r["file"] == rel):
            s = splits.setdefault(r["split"], {"n": 0, "multi_label": 0, "labels": {l: 0 for l in LABELS}})
            s["n"] += 1
            s["multi_label"] += len(r["labels"]) > 1
            for l in r["labels"]:
                s["labels"][l] += 1
        files[rel] = {"sha256": sha256_file(resolve(protocol, rel)), "splits": splits}
    by_id: dict[str, list[str]] = {}
    for r in rows:
        by_id.setdefault(r["row_id"], []).append(loc(r))
    a = protocol["audit"]
    top = {}
    for rel in (protocol["data"]["seed_csv"], protocol["data"]["dev_csv"]):  # never the benchmark
        texts = [r["text"] for r in rows if r["file"] == rel]
        cv = CountVectorizer(ngram_range=(a["top_ngram_n"],) * 2, binary=True, preprocessor=normalize).fit(texts)
        df = cv.transform(texts).sum(0).A1
        top[rel] = sorted(([g, int(df[i])] for g, i in cv.vocabulary_.items()), key=lambda x: (-x[1], x[0]))[:a["top_ngrams"]]
    m = {"files": files,
         "exact_duplicates": [{"row_id": k, "where": v} for k, v in by_id.items() if len(v) > 1],
         "near_duplicates": [{"a": loc(rows[i]), "b": loc(rows[j]), "cosine": round(c, 4)} for i, j, c in near],
         "top_ngrams": top}
    m["data_version"] = data_version(m)
    return m


def write_groups(protocol: dict) -> Path:
    rows = _all_rows(protocol)
    g, _ = _groups(protocol, rows)
    path = resolve(protocol, protocol["data"]["groups"])
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["row_id", "file", "split", "group"])
        w.writerows([r["row_id"], r["file"], r["split"], f"g{g[i]}"] for i, r in enumerate(rows))
    return path


def write_review(protocol: dict, d: Path, all_rows: bool) -> Path:
    """Dev + benchmark rows in the holdout layout (examples.csv, gold.csv = current labels), outside the repo."""
    d = _outside_repo(protocol, d)
    for name in ("examples.csv", "gold.csv"):
        if (d / name).exists():
            raise FileExistsError(f"{d / name} exists; refusing to overwrite a review folder")
    data = protocol["data"]
    pool = [r for r in _all_rows(protocol) if r["file"] in (data["dev_csv"], data["benchmark_csv"])]
    pool = list({r["row_id"]: r for r in pool}.values())  # response ids must be unique
    if not all_rows:
        rng, picked = random.Random(protocol["seed"]), {}
        for l in LABELS:
            cands = [r for r in pool if l in r["labels"] and r["row_id"] not in picked]
            for r in rng.sample(cands, min(protocol["audit"]["review_per_label"], len(cands))):
                picked[r["row_id"]] = r
        pool = [r for r in pool if r["row_id"] in picked]
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "examples.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["response_id", "participant_id", "scenario_id", "text"])
        w.writerows([r["row_id"], r["row_id"], r["row_id"], r["text"]] for r in pool)
    with open(d / "gold.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["response_id", "labels"])
        w.writerows([r["row_id"], ";".join(r["labels"])] for r in pool)
    return d


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m qexp.audit")
    ap.add_argument("--protocol", type=Path, default=None)
    ap.add_argument("--review-out", type=Path, help="write a review sample here (must be outside the repo)")
    ap.add_argument("--all-dev-and-benchmark", action="store_true", help="review every dev and benchmark row, not a sample")
    a = ap.parse_args(argv)
    p = load_protocol(a.protocol) if a.protocol else load_protocol()
    m = build_manifest(p)
    path = resolve(p, p["data"]["manifest"])
    path.write_text(json.dumps(m, indent=2))
    write_groups(p)
    if a.review_out:
        print("review sample:", write_review(p, a.review_out, a.all_dev_and_benchmark))
    print(json.dumps({"data_version": m["data_version"],
                      "files": {k: {s: {"n": v["n"], "multi_label": v["multi_label"]} for s, v in f["splits"].items()} for k, f in m["files"].items()},
                      "exact_duplicates": len(m["exact_duplicates"]), "near_duplicates": m["near_duplicates"]}, indent=2))


if __name__ == "__main__":
    main()
