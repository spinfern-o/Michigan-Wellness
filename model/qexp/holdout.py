"""Phase 3: the independent holdout lives outside the repo. Validate it, measure human agreement, freeze it, load it.

Layout of a holdout directory:
  examples.csv     response_id, participant_id, scenario_id, text
  annotations.csv  response_id, annotator, labels      (exactly two annotators; labels ';'-joined)
  gold.csv         response_id, labels                 (adjudicated; never a text column)
"""
import argparse
import csv
import json
import math
import subprocess
from pathlib import Path

import numpy as np
from sklearn.metrics import cohen_kappa_score

from qcnn.data import LABELS
from qexp.metrics import score
from qexp.protocol import load_protocol, resolve, sha256_file

COLUMNS = {"examples.csv": ["response_id", "participant_id", "scenario_id", "text"],
           "annotations.csv": ["response_id", "annotator", "labels"],
           "gold.csv": ["response_id", "labels"]}


def _read(d: Path, name: str, problems: list[str]) -> list[dict] | None:
    path = Path(d) / name
    if not path.exists():
        problems.append(f"{name}: missing")
        return None
    with open(path, newline="") as f:
        r = csv.DictReader(f)
        rows = list(r)
        cols = r.fieldnames or []
    if cols != COLUMNS[name]:
        problems.append(f"{name}: columns {cols} != {COLUMNS[name]}" + (" (no text column allowed)" if "text" in cols and name == "gold.csv" else ""))
    return rows


def _labels(s: str, where: str, problems: list[str]) -> set[str]:
    got = {l for l in s.split(";") if l}
    bad = got - set(LABELS)
    if not got:
        problems.append(f"{where}: no labels")
    if bad:
        problems.append(f"{where}: unknown label(s) {sorted(bad)}")
    return got & set(LABELS)


def _multihot(sets: list[set[str]]) -> np.ndarray:
    return np.array([[l in s for l in LABELS] for s in sets], bool)


def _load(d: Path, require_gold: bool) -> tuple[list[dict], dict[str, dict[str, set]], dict[str, set] | None]:
    """Validated examples, annotations {annotator: {rid: labels}}, gold {rid: labels} (None when absent and allowed)."""
    problems: list[str] = []
    ex = _read(d, "examples.csv", problems) or []
    ids = [r.get("response_id", "") for r in ex]
    for r in ex:
        for c in ("response_id", "participant_id", "scenario_id", "text"):
            if not (r.get(c) or "").strip():
                problems.append(f"examples.csv {r.get('response_id')!r}: empty {c}")
    dup = {i for i in ids if ids.count(i) > 1}
    if dup:
        problems.append(f"examples.csv: duplicate response_id {sorted(dup)}")

    ann: dict[str, dict[str, set]] = {}
    per_resp: dict[str, list[str]] = {i: [] for i in ids}
    for r in _read(d, "annotations.csv", problems) or []:
        rid, who = r.get("response_id", ""), r.get("annotator", "")
        if rid not in per_resp:
            problems.append(f"annotations.csv {rid!r}: not in examples.csv")
            continue
        per_resp[rid].append(who)
        ann.setdefault(who, {})[rid] = _labels(r.get("labels", ""), f"annotations.csv {rid} ({who})", problems)
    if len(ann) != 2:
        problems.append(f"annotations.csv: need exactly 2 annotators, got {sorted(ann)}")
    for rid, who in per_resp.items():
        if len(who) != 2 or len(set(who)) != 2:
            problems.append(f"annotations.csv {rid}: needs one label set from each of 2 distinct annotators, got {who}")

    gold = None
    if require_gold or (Path(d) / "gold.csv").exists():
        gold = {}
        for r in _read(d, "gold.csv", problems) or []:
            gold[r.get("response_id", "")] = _labels(r.get("labels", ""), f"gold.csv {r.get('response_id')}", problems)
        missing = [i for i in ids if i not in gold]
        if missing:
            problems.append(f"gold.csv: missing response(s) {missing}")
    if problems:
        raise ValueError("holdout invalid:\n" + "\n".join(problems))
    return ex, ann, gold


def validate(d: Path, require_gold: bool = True) -> None:
    _load(d, require_gold)


def _num(x: float) -> float | None:
    return None if math.isnan(x) else float(x)  # undefined kappa (a label nobody used) -> null in JSON


def agreement(d: Path) -> dict:
    ex, ann, gold = _load(d, require_gold=False)
    ids = [r["response_id"] for r in ex]
    (na, a), (nb, b) = sorted((who, _multihot([m[i] for i in ids])) for who, m in ann.items())
    out = {"annotators": [na, nb], "n": len(ids),
           "per_label": {l: {"kappa": _num(cohen_kappa_score(a[:, k], b[:, k])),
                             "percent_agreement": float((a[:, k] == b[:, k]).mean()),
                             "prevalence_a": float(a[:, k].mean()), "prevalence_b": float(b[:, k].mean())}
                         for k, l in enumerate(LABELS)},
           "macro_f1_a_vs_b": score(a, b)["macro_f1"]}  # F1 is symmetric in which side is "gold"
    if gold is not None:
        g = _multihot([gold[i] for i in ids])
        out["macro_f1_vs_gold"] = {na: score(g, a)["macro_f1"], nb: score(g, b)["macro_f1"]}
    return out


def _outside_repo(protocol: dict, d: Path) -> Path:
    top = Path(subprocess.run(["git", "rev-parse", "--show-toplevel"], cwd=protocol["_root"], check=True,
                              capture_output=True, text=True).stdout.strip()).resolve()
    d = Path(d).resolve()
    if d == top or top in d.parents:
        raise ValueError(f"holdout dir {d} is inside the repo {top}; it must stay outside the repo")
    return d


def freeze(d: Path, protocol: dict) -> dict:
    d = _outside_repo(protocol, d)
    ex, _, gold = _load(d, require_gold=True)
    g = _multihot([gold[r["response_id"]] for r in ex])
    lock = {"examples_sha256": sha256_file(d / "examples.csv"), "gold_sha256": sha256_file(d / "gold.csv"),
            "n": len(ex), "n_participants": len({r["participant_id"] for r in ex}),
            "support": {l: int(g[:, k].sum()) for k, l in enumerate(LABELS)},
            "scoring": {"metric": "macro_f1", "ci": protocol["final"]["ci"],
                        "bootstrap_resamples": protocol["final"]["bootstrap_resamples"],
                        "participant_column": protocol["final"]["participant_column"], "seed": protocol["seed"]}}
    for l, n in lock["support"].items():
        if n < protocol["holdout"]["min_support_per_label"]:
            print(f"warning: {l} has {n} positives, below min_support_per_label {protocol['holdout']['min_support_per_label']}")
    path = resolve(protocol, protocol["holdout"]["lock"])
    if path.exists():  # re-freezing after an edit would bless the changed gold labels
        raise FileExistsError(f"{path} exists: the holdout is frozen once; changed files must not be re-frozen")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(lock, indent=2))
    return lock


def load_holdout(protocol: dict, d: Path) -> tuple[list[str], np.ndarray, list[str]]:
    d = _outside_repo(protocol, d)
    path = resolve(protocol, protocol["holdout"]["lock"])
    if not path.exists():
        raise RuntimeError(f"{path} missing: run python -m qexp.holdout freeze DIR first")
    lock = json.loads(path.read_text())
    for key, name in (("examples_sha256", "examples.csv"), ("gold_sha256", "gold.csv")):
        if sha256_file(d / name) != lock[key]:
            raise RuntimeError(f"{name} changed since the holdout was frozen ({key} mismatch)")
    ex, _, gold = _load(d, require_gold=True)
    col = protocol["final"]["participant_column"]
    return [r["text"] for r in ex], _multihot([gold[r["response_id"]] for r in ex]), [r[col] for r in ex]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m qexp.holdout")
    ap.add_argument("--protocol", type=Path, default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("validate", "agreement", "freeze"):
        s = sub.add_parser(name)
        s.add_argument("dir", type=Path)
        if name == "agreement":
            s.add_argument("--out", type=Path, help="write the numbers (no text) to this JSON file")
    a = ap.parse_args(argv)
    p = load_protocol(a.protocol) if a.protocol else load_protocol()
    if a.cmd == "validate":
        validate(a.dir)
        print("ok")
    elif a.cmd == "agreement":
        res = agreement(a.dir)
        if a.out:
            a.out.write_text(json.dumps(res, indent=2))
        print(json.dumps(res, indent=2))
    else:
        print(json.dumps(freeze(a.dir, p), indent=2))


if __name__ == "__main__":
    main()
