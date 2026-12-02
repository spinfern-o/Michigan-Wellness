"""Phase 5: freeze a candidate, confirm it on the benchmark (capped), and evaluate it once."""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from qcnn.data import LABELS
from qexp.data import _csv_rows, check_data_unchanged, load_pool
from qexp.audit import row_id
from qexp.holdout import load_holdout
from qexp.metrics import bootstrap, score
from qexp.models import build, load_model
from qexp.protocol import load_protocol, provenance, resolve, sha256_file
from qexp.trials import read_metrics, resolved

PREPROCESSING = {"normalize": "qcnn.tokenize.normalize (NFKC, curly apostrophes -> ', lowercase)",
                 "tokenize": "qcnn.tokenize.tokenize ([a-z0-9']+)", "no_token_rule": "no tokens -> all-zero scores",
                 "decision": "prob >= threshold per label, thresholds in label order"}


def freeze(trial_id: str, name: str, protocol: dict) -> Path:
    run = resolve(protocol, protocol["runs_dir"]) / trial_id
    m = read_metrics(run)
    if not m or m["status"] != "ok":
        raise RuntimeError(f"{trial_id} has no successful run record")
    rec = json.loads((run / "config.json").read_text())
    dv = check_data_unchanged(protocol)
    if dv != rec["data_version"]:
        raise RuntimeError(f"{trial_id} ran on data_version {rec['data_version']}, data is now {dv}")
    out = resolve(protocol, protocol["frozen_dir"]) / name
    if out.exists():
        raise FileExistsError(f"{out} exists: frozen candidates are never overwritten")
    cfg = rec["config"]
    pool = load_pool(protocol, cfg)
    model = build(resolved(cfg, protocol)).fit(pool.texts, pool.y)  # refit on every pool row
    files = model.save(out)
    pv = provenance(protocol)
    meta = {"trial_id": trial_id, "name": name, "config": cfg, "config_hash": rec["config_hash"],
            "thresholds": json.loads((run / "thresholds.json").read_text())["final"], "labels": LABELS,
            "preprocessing": PREPROCESSING, "data_version": dv, "protocol_sha256": pv["protocol_sha256"],
            "git_commit": pv["git_commit"], "dev_macro_f1": m["macro_f1"],
            "artifacts": {str(Path(f).relative_to(out)): sha256_file(f) for f in files}}
    (out / "FROZEN.json").write_text(json.dumps(meta, indent=2))
    return out


def load_frozen(d: Path):
    d = Path(d)
    meta = json.loads((d / "FROZEN.json").read_text())
    for f, h in meta["artifacts"].items():
        if sha256_file(d / f) != h:
            raise RuntimeError(f"{d / f} changed since it was frozen (sha256 mismatch)")
    if meta["labels"] != LABELS:
        raise RuntimeError(f"{d}: label order {meta['labels']} != {LABELS}")
    return load_model(d), np.array(meta["thresholds"]), meta


def _benchmark(protocol: dict) -> tuple[list[str], np.ndarray, list[str]]:
    rows = _csv_rows(resolve(protocol, protocol["data"]["benchmark_csv"]))
    texts = [t for t, _ in rows]
    return texts, np.array([y for _, y in rows]) > 0.5, [row_id(t) for t in texts]


def _confirmations(protocol: dict) -> list[dict]:
    p = resolve(protocol, protocol["runs_dir"]) / "confirmations.jsonl"
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def confirm(name: str, protocol: dict) -> dict:
    s = protocol["search"]
    used = _confirmations(protocol)
    if len(used) >= s["max_confirmations"]:
        raise RuntimeError(f"all {s['max_confirmations']} benchmark confirmations are used (max_confirmations)")
    model, th, meta = load_frozen(resolve(protocol, protocol["frozen_dir"]) / name)
    texts, y, _ = _benchmark(protocol)
    f1 = score(y, model.predict_proba(texts) >= th)["macro_f1"]
    out = {"name": name, "trial_id": meta["trial_id"], "macro_f1": f1, "passed": f1 >= s["target"]}
    path = resolve(protocol, protocol["runs_dir"]) / "confirmations.jsonl"
    with open(path, "a") as fh:
        fh.write(json.dumps({**out, "at": datetime.now(timezone.utc).isoformat(timespec="seconds")}) + "\n")
    return out  # macro-F1 and pass/fail only: no per-row feedback reaches the loop


def decision_text(report: dict, target: float) -> str:
    f1, (lo, hi) = report["macro_f1"], report["ci"]
    below = ("Below target: inspect dominant errors (`qexp.trials errors`) and decide between better labels, "
             "different training examples, or a different model.")
    if report["evidence"] == "synthetic":
        txt = (f"Synthetic benchmark score: macro-F1 {f1:.3f} (95% CI [{lo:.3f}, {hi:.3f}]). "
               "Performance on real student responses remains unverified.")
        return txt if f1 >= target else f"{txt} {below}"
    if f1 < target:
        return f"Independent holdout macro-F1 {f1:.3f} (95% CI [{lo:.3f}, {hi:.3f}]) is below the target {target:g}. {below}"
    txt = f"Independent holdout macro-F1 {f1:.3f} meets the target {target:g} (95% CI [{lo:.3f}, {hi:.3f}]); per-label results are in this report."
    return txt + (f" The interval extends below {target:g}." if lo < target else "")


def _summary(y, pred, groups, protocol, pred_b=None) -> dict:
    s = score(y, pred)
    fin = protocol["final"]
    b = bootstrap(y, pred, groups, n=fin["bootstrap_resamples"], seed=protocol["seed"], ci=fin["ci"], pred_b=pred_b)
    out = {"macro_f1": s["macro_f1"], "ci": b["ci"], "exact_match": s["exact_match"], "mean_labels_per_row": s["mean_labels_per_row"],
           "per_label": {l: {k: v[k] for k in ("f1", "support", "precision", "recall")} for l, v in s["per_label"].items()}}
    return (out, {"diff": b["diff"], "diff_ci": b["diff_ci"]}) if pred_b is not None else (out, None)


def evaluate(candidate: str, baselines: list[str], protocol: dict, holdout: Path | None = None) -> dict:
    evidence = "independent" if holdout is not None else "synthetic"  # only an explicit holdout argument switches this
    out_dir = resolve(protocol, protocol["final_dir"])
    path = out_dir / f"{evidence}-report.json"
    if path.exists():
        raise RuntimeError(f"{path} already exists: the {evidence} evaluation runs once")
    texts, y, groups = load_holdout(protocol, holdout) if holdout is not None else _benchmark(protocol)
    frozen = resolve(protocol, protocol["frozen_dir"])
    preds = {}
    for name in [candidate, *baselines]:
        model, th, meta = load_frozen(frozen / name)
        preds[name] = (model.predict_proba(texts) >= th, meta["trial_id"])
    report, _ = _summary(y, preds[candidate][0], groups, protocol)
    report = {"evidence": evidence, "n": len(texts), "candidate": candidate, "trial_id": preds[candidate][1], **report,
              "baselines": {}, "paired": {}}
    for b in baselines:
        report["baselines"][b] = {"trial_id": preds[b][1], **_summary(y, preds[b][0], groups, protocol)[0]}
        report["paired"][b] = _summary(y, preds[candidate][0], groups, protocol, pred_b=preds[b][0])[1]
    if evidence == "synthetic":
        confs = _confirmations(protocol)
        mine = [c for c in confs if c["name"] == candidate or c["trial_id"] == report["trial_id"]]
        report["confirmations_used"] = len(confs)
        report["first_confirmation"] = mine[0]["macro_f1"] if mine else None
        if confs:
            report["post_selection_note"] = (f"The benchmark was used for {len(confs)} confirmation(s); every score after "
                                             "the first is post-selection and optimistic.")
    report["decision"] = decision_text(report, protocol["search"]["target"])
    out_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2))
    return report


def scores(name: str, texts_json: Path, out_json: Path, protocol: dict) -> Path:
    model, _, _ = load_frozen(resolve(protocol, protocol["frozen_dir"]) / name)
    items = json.loads(Path(texts_json).read_text())
    probs = model.predict_proba(list(items.values()))
    Path(out_json).write_text(json.dumps({sid: dict(zip(LABELS, map(float, p))) for sid, p in zip(items, probs)}, indent=2))
    return Path(out_json)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m qexp.final")
    ap.add_argument("--protocol", type=Path, default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("freeze"); f.add_argument("trial_id"); f.add_argument("name")
    c = sub.add_parser("confirm"); c.add_argument("name")
    e = sub.add_parser("evaluate"); e.add_argument("candidate"); e.add_argument("baselines", nargs="+")
    e.add_argument("--holdout", type=Path, help="independent holdout dir (outside the repo); humans only")
    s = sub.add_parser("scores"); s.add_argument("name"); s.add_argument("texts_json", type=Path); s.add_argument("out_json", type=Path)
    a = ap.parse_args(argv)
    p = load_protocol(a.protocol) if a.protocol else load_protocol()
    if a.cmd == "freeze":
        print(freeze(a.trial_id, a.name, p))
    elif a.cmd == "confirm":
        print(json.dumps(confirm(a.name, p)))
    elif a.cmd == "evaluate":
        print(json.dumps(evaluate(a.candidate, a.baselines, p, a.holdout), indent=2))
    else:
        print(scores(a.name, a.texts_json, a.out_json, p))


if __name__ == "__main__":
    main()
