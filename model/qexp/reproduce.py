"""Phase 1: reproduce the historical CNN (cutoff 0.20) and TF-IDF scores on the 140-row benchmark.

Writes <runs_dir>/baseline/reproduce.json. Trials refuse to start until reproduce_gate passes.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from qcnn.data import load_emotion_seed
from qcnn.finetune import main as finetune_main
from qcnn.train import main as train_main
from qexp.metrics import pick_thresholds, score
from qexp.models import build
from qexp.protocol import load_protocol, provenance, resolve, sha256_file


def compare(measured: float, historical: float, decimals: int) -> dict:
    return {"measured": measured, "historical": historical, "delta": measured - historical,
            "match": round(measured, decimals) == round(historical, decimals)}


def _rows(path: Path, splits: list[str] | None = None) -> tuple[list[str], np.ndarray]:
    with open(path, newline="") as f:
        present = list(dict.fromkeys(r["split"] for r in csv.DictReader(f)))
    rows = [r for s in present if splits is None or s in splits for r in load_emotion_seed(path, s)]
    return [t for t, _ in rows], np.array([y for _, y in rows]) > 0.5


def _check_hash(path: Path, expected: str | None) -> None:
    if not expected:
        raise RuntimeError(f"no sha256 recorded for {path}; add it to the protocol")
    got = sha256_file(path) if path.exists() else "missing"
    if got != expected:
        raise RuntimeError(f"{path}: sha256 {got} != protocol {expected}")


def _cnn_result(path: Path, sha: str, texts, y, cutoff: float, historical: float, decimals: int) -> dict:
    probs = build({"family": "cnn_ckpt", "checkpoint": str(path), "checkpoint_sha256": sha}).predict_proba(texts)
    s = score(y, probs >= cutoff)
    return {**compare(s["macro_f1"], historical, decimals), "cutoff": cutoff, "checkpoint": str(path),
            "checkpoint_sha256": sha, "per_label_f1": {k: v["f1"] for k, v in s["per_label"].items()}}


def _retrain(protocol: dict) -> tuple[Path, dict]:
    R = protocol["reproduce"]
    cache = resolve(protocol, protocol["data"]["goemotions_dir"])
    ext = protocol.get("external_sha256") or {}
    if not ext:
        raise RuntimeError("[external_sha256] is empty; hash the .cache inputs before retraining")
    for name, h in ext.items():
        _check_hash(cache / name, h)
    out = resolve(protocol, R["retrain_dir"]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    seed_csv = resolve(protocol, protocol["data"]["seed_csv"])
    # every output path is explicit: finetune's defaults would overwrite checkpoints/ and export/metrics.json
    train_argv = ["--task", "emotion", "--device", "cpu", "--cache", str(cache), "--seed-dir", str(seed_csv.parent),
                  "--glove", str(resolve(protocol, R["glove"])), "--out", str(out), "--metrics", str(out / "metrics.json")]
    ft_argv = ["--ckpt-in", str(out / "emotion.pt"), "--seed", str(seed_csv), "--ckpt-out", str(out / "emotion_ft.pt"),
               "--metrics", str(out / "metrics.json"), "--device", "cpu"]
    train_main(train_argv)
    finetune_main(ft_argv)
    return out / "emotion_ft.pt", {"train": ["python", "-m", "qcnn.train", *train_argv],
                                   "finetune": ["python", "-m", "qcnn.finetune", *ft_argv]}


def reproduce(protocol: dict, retrain: bool) -> dict:
    R, D = protocol["reproduce"], protocol["data"]
    out_dir = resolve(protocol, protocol["runs_dir"]) / "baseline"
    path = out_dir / "reproduce.json"
    prev = json.loads(path.read_text()) if path.exists() else {}
    ckpt = resolve(protocol, R["checkpoint"])
    _check_hash(ckpt, R["checkpoint_sha256"])
    bench, seed_csv = resolve(protocol, D["benchmark_csv"]), resolve(protocol, D["seed_csv"])
    texts, y = _rows(bench)

    rec = {"provenance": provenance(protocol),
           "inputs": {str(p): sha256_file(p) for p in (seed_csv, bench, ckpt)},
           "commands": {"reproduce": ["python", "-m", "qexp.reproduce", *(["--retrain"] if retrain else [])]},
           "cnn": _cnn_result(ckpt, R["checkpoint_sha256"], texts, y, R["cutoff_cnn"], R["historical"]["cnn"], R["decimals"])}

    cfg = {**R["tfidf"], "seed": protocol["seed"]}
    tx, ty = _rows(seed_csv, cfg["train_splits"])
    probs = build(cfg).fit(tx, ty).predict_proba(texts)
    th = pick_thresholds(probs, y, mode=cfg["threshold_mode"], fixed=cfg["threshold"], grid=[], min_pos=0)
    s = score(y, probs >= th)
    rec["tfidf"] = {**compare(s["macro_f1"], R["historical"]["tfidf"], R["decimals"]), "config": cfg,
                    "per_label_f1": {k: v["f1"] for k, v in s["per_label"].items()}}

    if retrain:
        ft, cmds = _retrain(protocol)
        rec["commands"]["retrain"] = cmds
        rec["cnn_retrained"] = _cnn_result(ft, sha256_file(ft), texts, y, R["cutoff_cnn"], R["historical"]["cnn"], R["decimals"])
    elif "cnn_retrained" in prev:  # a quick rerun must not erase the slow retrain result
        rec["cnn_retrained"] = prev["cnn_retrained"]
        rec["commands"]["retrain"] = prev.get("commands", {}).get("retrain")

    out_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rec, indent=2))
    return rec


def reproduce_gate(protocol: dict) -> None:
    out_dir = resolve(protocol, protocol["runs_dir"]) / "baseline"
    path = out_dir / "reproduce.json"
    if not path.exists():
        raise RuntimeError(f"{path} missing: run python -m qexp.reproduce --retrain first")
    rec = json.loads(path.read_text())
    off = [k for k in ("cnn", "tfidf", "cnn_retrained") if k in rec and not rec[k]["match"]]
    if off and not (out_dir / "DISCREPANCY.md").exists():
        raise RuntimeError(f"{', '.join(off)} did not reproduce the historical score; "
                           f"explain it in {out_dir / 'DISCREPANCY.md'} before running trials")
    if "cnn_retrained" not in rec:
        raise RuntimeError("no cnn_retrained in reproduce.json: the CPU retrain has not finished or was never run (--retrain)")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m qexp.reproduce")
    ap.add_argument("--retrain", action="store_true", help="also retrain the CNN on CPU from GoEmotions (slow)")
    ap.add_argument("--protocol", type=Path, default=None)
    a = ap.parse_args(argv)
    p = load_protocol(a.protocol) if a.protocol else load_protocol()
    rec = reproduce(p, a.retrain)
    print(json.dumps({k: {x: rec[k][x] for x in ("measured", "historical", "delta", "match")}
                      for k in ("cnn", "tfidf", "cnn_retrained") if k in rec}, indent=2))


if __name__ == "__main__":
    main()
