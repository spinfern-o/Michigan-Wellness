"""The dev protocol's data: the training pool, folds over dev rows, and the data-integrity check."""
import csv
import json
import random
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold

from qcnn.data import load_emotion_seed, load_goemotions
from qexp.audit import cross_near_duplicates, row_id
from qexp.protocol import resolve, sha256_file

GOEMOTIONS_FILES = ("train.tsv", "emotions.txt", "ekman_mapping.json")  # what qcnn.data.load_goemotions reads


@dataclass
class Pool:
    texts: list[str]
    y: np.ndarray
    source: list[str]  # "seed", "dev", "goemotions", "augment:<file>"
    row_id: list[str]
    group: list[str]
    excluded: list[str] = field(default_factory=list)  # row ids dropped as near-duplicates of benchmark rows


def _csv_rows(path: Path) -> list[tuple[str, list[float]]]:
    with open(path, newline="") as f:
        splits = list(dict.fromkeys(r["split"] for r in csv.DictReader(f)))
    return [r for s in splits for r in load_emotion_seed(path, s)]  # validates labels


def _benchmark_texts(protocol: dict) -> list[str]:
    return [t for t, _ in _csv_rows(resolve(protocol, protocol["data"]["benchmark_csv"]))]


def load_pool(protocol: dict, cfg: dict) -> Pool:
    d, thr = protocol["data"], protocol["dev_protocol"]["near_dup_cosine"]
    rows: list[tuple[str, list[float], str]] = []
    if cfg["use_seed"]:
        rows += [(t, y, "seed") for t, y in _csv_rows(resolve(protocol, d["seed_csv"]))]
    dev_rows = _csv_rows(resolve(protocol, d["dev_csv"]))
    rows += [(t, y, "dev") for t, y in dev_rows]
    bench = _benchmark_texts(protocol)

    if cfg["goemotions_n"]:
        cache = resolve(protocol, d["goemotions_dir"])
        for name in GOEMOTIONS_FILES:
            want = (protocol.get("external_sha256") or {}).get(name)
            got = sha256_file(cache / name) if (cache / name).exists() else "missing"
            if got != want:
                raise RuntimeError(f"{cache / name}: sha256 {got} != protocol {want}")
        go = load_goemotions(cache, "train")
        rows += [(t, y, "goemotions") for t, y in random.Random(protocol["seed"]).sample(go, min(cfg["goemotions_n"], len(go)))]

    for name in cfg["augment"]:
        path = resolve(protocol, d["augment_dir"]) / name
        if not path.with_name(path.stem + ".prompt.md").exists():
            raise ValueError(f"{path}: no sibling {path.stem}.prompt.md recording how the rows were written")
        aug = _csv_rows(path)
        hits = cross_near_duplicates([t for t, _ in aug], [t for t, _ in dev_rows] + bench, thr)
        if hits:
            raise ValueError(f"{path}: {len(hits)} row(s) are near-duplicates (cosine >= {thr}) of dev or benchmark rows")
        rows += [(t, y, f"augment:{name}") for t, y in aug]

    drop = {i for i, _, _ in cross_near_duplicates([t for t, _, _ in rows], bench, thr)}
    ids = [row_id(t) for t, _, _ in rows]
    groups_path = resolve(protocol, d["groups"])
    known = {}
    if groups_path.exists():
        with open(groups_path, newline="") as f:
            known = {r["row_id"]: r["group"] for r in csv.DictReader(f)}
    keep = [i for i in range(len(rows)) if i not in drop]
    return Pool(texts=[rows[i][0] for i in keep], y=np.array([rows[i][1] for i in keep]) > 0.5,
                source=[rows[i][2] for i in keep], row_id=[ids[i] for i in keep],
                group=[known.get(ids[i], f"r:{ids[i]}") for i in keep], excluded=[ids[i] for i in sorted(drop)])


def assign_folds(pool: Pool, k: int, seed: int) -> np.ndarray:
    """Dev rows: GroupKFold over groups. Other rows: their dev group's fold, else -1 (always training)."""
    folds = np.full(len(pool.texts), -1)
    dev = [i for i, s in enumerate(pool.source) if s == "dev"]
    g = [pool.group[i] for i in dev]
    for f, (_, test) in enumerate(GroupKFold(n_splits=k, shuffle=True, random_state=seed).split(dev, groups=g)):
        folds[[dev[i] for i in test]] = f
    fold_of = {pool.group[i]: folds[i] for i in dev}
    for i, s in enumerate(pool.source):
        if s != "dev" and pool.group[i] in fold_of:
            folds[i] = fold_of[pool.group[i]]
    return folds


def check_data_unchanged(protocol: dict) -> str:
    path = resolve(protocol, protocol["data"]["manifest"])
    if not path.exists():
        raise RuntimeError(f"{path} missing: run python -m qexp.audit")
    m = json.loads(path.read_text())
    for rel, info in m["files"].items():
        got = sha256_file(resolve(protocol, rel))
        if got != info["sha256"]:
            raise RuntimeError(f"{rel} changed since the audit (sha256 {got} != MANIFEST {info['sha256']}); "
                               "label changes end the experiment: rerun the audit and start a new runs_dir")
    return m["data_version"]
