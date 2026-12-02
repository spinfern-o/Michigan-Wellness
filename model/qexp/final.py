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
from qexp.trials import gates, read_metrics, resolved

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
    model = load_model(d)
    _read_only_cache(model)
    return model, np.array(meta["thresholds"]), meta


def _read_only_cache(model) -> None:
    """Frozen models score benchmark, scenario and holdout text: never persist those embeddings."""
    if hasattr(model, "write_cache"):
        model.write_cache = False
    for m in getattr(model, "members", []):
        _read_only_cache(m)


def _benchmark(protocol: dict) -> tuple[list[str], np.ndarray, list[str]]:
    rows = _csv_rows(resolve(protocol, protocol["data"]["benchmark_csv"]))
    texts = [t for t, _ in rows]
    return texts, np.array([y for _, y in rows]) > 0.5, [row_id(t) for t in texts]


def _confirmations(protocol: dict) -> list[dict]:
    p = resolve(protocol, protocol["runs_dir"]) / "confirmations.jsonl"
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def confirm(name: str, protocol: dict) -> dict:
    from qexp.loop import status
    gates(protocol)  # each confirmation must be committed before the next one runs
    s = protocol["search"]
    used = _confirmations(protocol)
    if len(used) >= s["max_confirmations"]:
        raise RuntimeError(f"all {s['max_confirmations']} benchmark confirmations are used (max_confirmations)")
    model, th, meta = load_frozen(resolve(protocol, protocol["frozen_dir"]) / name)
    want = status(protocol)["confirm_trial"]
    if meta["trial_id"] != want:
        raise RuntimeError(f"{name} is trial {meta['trial_id']}, but the loop's confirm_trial is {want}")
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
    gates(protocol)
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


def _read(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.exists() else None


def production_gate(protocol: dict) -> dict:
    """Every production gate as pass / fail / blocked. A missing input blocks its gates; it never passes them."""
    pe, pc = protocol["production"]["emotion"], protocol["production"]["crisis"]
    fin = resolve(protocol, protocol["final_dir"])
    rep, quiz, cri = _read(fin / "independent-report.json"), _read(fin / "quiz-effect.json"), _read(fin / "crisis-report.json")
    agree = _read(resolve(protocol, protocol["holdout"]["agreement"]))
    signoff = resolve(protocol, pc["signoff"])
    g = {}

    def put(name, value, required, ok, note=None):
        g[name] = {"status": "blocked" if value is None else ("pass" if ok(value) else "fail"), "value": value, "required": required}
        if note:
            g[name]["note"] = note

    macro_req, note = pe["macro_f1"], None
    if agree and agree.get("macro_f1_a_vs_b") is not None and agree["macro_f1_a_vs_b"] < pe["agreement_floor"]:
        macro_req = min(macro_req, agree["macro_f1_a_vs_b"] - pe["agreement_margin"])
        note = f"lowered: human agreement {agree['macro_f1_a_vs_b']:.3f} < {pe['agreement_floor']}"
    put("emotion_macro_f1", rep and rep["macro_f1"], macro_req, lambda v: v >= macro_req, note)
    put("emotion_ci_lower", rep and rep["ci"][0], pe["ci_lower"], lambda v: v >= pe["ci_lower"])
    put("emotion_per_label", rep and min(v["f1"] for v in rep["per_label"].values()), pe["per_label_f1"], lambda v: v >= pe["per_label_f1"])
    put("emotion_support", rep and min(v["support"] for v in rep["per_label"].values()), pe["min_support_per_label"],
        lambda v: v >= pe["min_support_per_label"])
    paired = (rep or {}).get("paired", {}).get(pe["compare_to"])
    put("emotion_vs_shipped", paired and paired["diff_ci"][0], f"> 0 vs {pe['compare_to']}", lambda v: v > 0)
    rank = (quiz or {}).get("ranking") or {}
    res = rank.get("result") if rank.get("status") == "ok" else None
    cand_hit = res and res["perModel"][rank["candidate"]]["hitAt3"]
    put("ranking_non_inferior", cand_hit, res and f">= rules-only hit@3 {res['nullHitAt3']}", lambda v: v >= res["nullHitAt3"])
    test = (cri or {}).get("test") or {}
    put("crisis_recall", test.get("recall_ci", [None])[0], pc["recall_ci_lower"], lambda v: v >= pc["recall_ci_lower"])
    put("crisis_fpr", test.get("fpr"), pc["max_fpr"], lambda v: v <= pc["max_fpr"])
    signed = signoff.exists() and signoff.read_text().strip() != ""
    put("crisis_signoff", str(signoff) if signed else None, "CAPS sign-off file", lambda v: True)
    bp = (quiz or {}).get("browser_parity") or {}
    parity, pnote = bp.get("status"), None
    if parity in ("pass", "fail"):
        if not rep or bp.get("candidate") != rep.get("candidate"):  # parity must be for the model the report evaluated
            parity, pnote = None, f"parity was recorded for {bp.get('candidate')}, but the evaluated candidate is {(rep or {}).get('candidate')}"
        elif bp.get("bundle_sha256"):
            bdir = resolve(protocol, protocol["browser"]["bundle_dir"])
            stale = [f for f, h in bp["bundle_sha256"].items() if not (bdir / f).exists() or sha256_file(bdir / f) != h]
            if stale:
                parity, pnote = None, f"bundle changed since parity was recorded: {stale}; rerun python -m qexp.browser parity"
    put("browser_parity", parity if parity in ("pass", "fail") else None,
        f"|python - browser| <= {protocol['production']['ship']['parity_tolerance']}", lambda v: v == "pass", pnote)
    g["ready"] = all(v["status"] == "pass" for v in g.values())
    fin.mkdir(parents=True, exist_ok=True)
    (fin / "production-gate.json").write_text(json.dumps(g, indent=2))
    return g


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m qexp.final")
    ap.add_argument("--protocol", type=Path, default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("freeze"); f.add_argument("trial_id"); f.add_argument("name")
    c = sub.add_parser("confirm"); c.add_argument("name")
    e = sub.add_parser("evaluate"); e.add_argument("candidate"); e.add_argument("baselines", nargs="+")
    e.add_argument("--holdout", type=Path, help="independent holdout dir (outside the repo); humans only")
    s = sub.add_parser("scores"); s.add_argument("name"); s.add_argument("texts_json", type=Path); s.add_argument("out_json", type=Path)
    sub.add_parser("gate", help="check every production gate")
    a = ap.parse_args(argv)
    p = load_protocol(a.protocol) if a.protocol else load_protocol()
    if a.cmd == "freeze":
        print(freeze(a.trial_id, a.name, p))
    elif a.cmd == "confirm":
        print(json.dumps(confirm(a.name, p)))
    elif a.cmd == "evaluate":
        print(json.dumps(evaluate(a.candidate, a.baselines, p, a.holdout), indent=2))
    elif a.cmd == "gate":
        print(json.dumps(production_gate(p), indent=2))
    else:
        print(scores(a.name, a.texts_json, a.out_json, p))


if __name__ == "__main__":
    main()
