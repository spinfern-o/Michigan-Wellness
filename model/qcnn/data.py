import csv
import json
import random
from pathlib import Path

LABELS = ["anger", "disgust", "fear", "joy", "sadness", "surprise", "neutral"]


def _multihot(names) -> list[float]:
    return [1.0 if l in names else 0.0 for l in LABELS]


def _goemotions_sets(root: Path, split: str) -> list[tuple[str, set[str]]]:
    emotions = (root / "emotions.txt").read_text().split("\n")
    ekman = {e: k for k, v in json.loads((root / "ekman_mapping.json").read_text()).items() for e in v}
    ekman["neutral"] = "neutral"
    rows = []
    for line in (root / f"{split}.tsv").read_text().splitlines():
        text, ids, _ = line.split("\t")
        rows.append((text, {ekman[emotions[int(i)]] for i in ids.split(",")}))
    return rows


def load_goemotions(root: Path, split: str) -> list[tuple[str, list[float]]]:
    return [(t, _multihot(s)) for t, s in _goemotions_sets(root, split)]


def load_emotion_seed(path: Path, split: str) -> list[tuple[str, list[float]]]:
    with open(path, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == split]
    for r in rows:
        bad = set(r["labels"].split(";")) - set(LABELS)
        if bad:
            raise ValueError(f"unknown label(s) {sorted(bad)} in row {r['text']!r}")
    return [(r["text"], _multihot(r["labels"].split(";"))) for r in rows]


def _crisis_rows(path: Path, split: str) -> list[tuple[str, float]]:
    with open(path, newline="") as f:
        return [(r["text"], float(r["label"])) for r in csv.DictReader(f) if r["split"] == split]


def load_crisis(seed: Path, goemotions_root: Path, split: str, n_neg: int, cssrs: Path | None = None) -> list[tuple[str, float]]:
    rows = _crisis_rows(seed, split)
    if cssrs is not None:
        with open(cssrs, newline="") as f:
            if {"group", "source"} & set(next(csv.reader(f), [])):
                raise ValueError(f"{cssrs} has a group/source column: it is an external crisis test file, which is test-only and never training")
        rows += _crisis_rows(cssrs, split)
    negs = [t for t, s in _goemotions_sets(goemotions_root, split) if not s & {"sadness", "fear"}]
    negs = random.Random(13).sample(negs, min(n_neg, len(negs)))
    return rows + [(t, 0.0) for t in negs]
