"""Phase 5: freeze a candidate, confirm it on the benchmark (capped), and evaluate it once."""
import argparse
import csv
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from qcnn.data import LABELS
from qexp.data import _csv_rows, check_data_unchanged, load_pool
from qexp.audit import row_id
from qexp.crisis import wilson
from qexp.holdout import load_holdout
from qexp.metrics import bootstrap, score
from qexp.models import build, load_model
from qexp.protocol import check_frozen, load_protocol, provenance, resolve, sha256_file
from qexp.trials import gates, read_metrics, resolved

SIGNOFF_LINE = re.compile(r"(#.*|accept: [a-z0-9-]+|waive: [a-z0-9-]+|signoff: crisis-model [0-9a-f]{64})?")
# CAPS may waive checks whose evidence does not exist yet (a whole `waive: <slug>` line in caps-signoff.md). A waiver only
# turns `blocked` into `waived`: a check that has evidence and fails stays failed, and crisis checks are never waivable.
WAIVERS = {"emotion-holdout": ("emotion_macro_f1", "emotion_ci_lower", "emotion_per_label", "emotion_support",
                               "emotion_per_label_precision", "emotion_vs_shipped", "ranking_non_inferior")}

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


def _prob(v):
    """v if it is a finite, non-bool number in [0, 1], else None: crafted report values (5.0, true, "0.9", NaN) never pass."""
    return _num(v, 0, 1)


def _count(v):
    return v if isinstance(v, int) and not isinstance(v, bool) and v >= 0 else None


def _num(v, lo: float, hi: float):
    """v if it is a finite, non-bool number in [lo, hi], else None (for signed values such as a paired macro-F1 delta)."""
    if isinstance(v, bool) or not isinstance(v, (int, float)) or (isinstance(v, int) and abs(v) > 2**53):  # huge ints overflow isfinite
        return None
    return v if math.isfinite(v) and lo <= v <= hi else None


def _dig(obj, *keys):
    """obj[k1][k2]... or None, never raising on a missing key, a wrong type or a short list."""
    for k in keys:
        if isinstance(obj, dict) and isinstance(k, str):
            obj = obj.get(k)
        elif isinstance(obj, list) and isinstance(k, int) and -len(obj) <= k < len(obj):
            obj = obj[k]
        else:
            return None
    return obj


def _per_label(rep, key, check):
    """check() of `key` for exactly the 7 labels, or None if any is missing or invalid."""
    pl = _dig(rep, "per_label")
    if not isinstance(pl, dict) or set(pl) != set(LABELS):
        return None
    vals = [check(_dig(pl, l, key)) for l in LABELS]
    return None if any(v is None for v in vals) else vals


def _ready(g: dict) -> bool:
    """Every check must pass, except crisis_fpr, which must be exactly 'report' (CAPS: false alarms are reported, not gated),
    and checks CAPS waived (status 'waived', only ever set from WAIVERS)."""
    waivable = {c for slug in g.get("waivers", []) for c in WAIVERS[slug]}
    return all(v["status"] == "report" if k == "crisis_fpr" else v["status"] == "pass" or (k in waivable and v["status"] == "waived")
               for k, v in g.items() if k not in ("ready", "waivers"))


def production_gate(protocol: dict) -> dict:
    """Every production gate as pass / fail / blocked / report. If the gate itself raises, production-gate.json still gets
    {"ready": false, "error": ...} before the exception propagates, so a stale ready:true file never survives."""
    try:
        return _gate(protocol)
    except Exception as e:
        fin = resolve(protocol, protocol["final_dir"])
        fin.mkdir(parents=True, exist_ok=True)
        (fin / "production-gate.json").write_text(json.dumps({"ready": False, "error": type(e).__name__}, indent=2))
        raise


def _gate(protocol: dict) -> dict:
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

    def bad(src, what):  # a present report whose value is missing or not a valid number blocks, with this note
        return f"invalid or missing {what} in {src}" if src else None

    IR = "independent-report.json"
    macro_req, note = pe["macro_f1"], None
    raw_agree = _dig(agree, "macro_f1_a_vs_b")
    a_val = _prob(raw_agree)
    if raw_agree is not None and a_val is None:  # an invalid agreement never lowers the bar
        note = "invalid macro_f1_a_vs_b in the holdout agreement file: ignored, bar not lowered"
    elif a_val is not None and a_val < pe["agreement_floor"]:
        macro_req = max(min(macro_req, a_val - pe["agreement_margin"]), pe["per_label_f1"])  # floored at the per-label F1 floor
        note = f"lowered: human agreement {a_val:.3f} < {pe['agreement_floor']}"
    mf = _prob(_dig(rep, "macro_f1"))
    put("emotion_macro_f1", mf, macro_req, lambda v: v >= macro_req, note if mf is not None or rep is None else
        "; ".join(x for x in (bad(IR, "macro_f1"), note) if x))
    cl = _prob(_dig(rep, "ci", 0))
    put("emotion_ci_lower", cl, pe["ci_lower"], lambda v: v >= pe["ci_lower"], bad(rep and cl is None and IR, "ci[0]"))
    f1s = _per_label(rep, "f1", _prob)
    put("emotion_per_label", f1s and min(f1s), pe["per_label_f1"], lambda v: v >= pe["per_label_f1"],
        bad(rep and f1s is None and IR, "per-label f1 (7 labels, each in [0, 1])"))
    sup = _per_label(rep, "support", _count)
    put("emotion_support", sup and min(sup), pe["min_support_per_label"], lambda v: v >= pe["min_support_per_label"],
        bad(rep and sup is None and IR, "per-label support (7 labels, each a non-negative integer)"))
    # CAPS 2026-12-22: every label's precision point estimate, on the real-student holdout only (never the synthetic report)
    pl = (rep or {}).get("per_label")
    prec = {l: _prob(v.get("precision")) for l, v in pl.items() if isinstance(v, dict)} if isinstance(pl, dict) else {}
    pval = (min(prec.values()) if rep and rep.get("evidence") == "independent" and set(prec) == set(LABELS) and len(prec) == len(pl)
            and all(isinstance(v, (int, float)) for v in prec.values()) else None)
    pnote_e = (f"lowest: {min(prec, key=prec.get)}; CAPS target {pe['per_label_precision_target']}, stretch {pe['per_label_precision_stretch']}"
               if pval is not None else "needs per-label precision (a number in [0, 1] for exactly the 7 labels) from the real-student independent holdout (independent-report.json)")
    put("emotion_per_label_precision", pval, pe["per_label_precision"], lambda v: v >= pe["per_label_precision"], pnote_e)
    g["emotion_per_label_precision"].update(target=pe["per_label_precision_target"], stretch=pe["per_label_precision_stretch"])
    dlo = _num(_dig(rep, "paired", pe["compare_to"], "diff_ci", 0), -1, 1)  # a macro-F1 difference: may be negative
    put("emotion_vs_shipped", dlo, f"> 0 vs {pe['compare_to']}", lambda v: v > 0,
        bad(rep and dlo is None and IR, f"paired.{pe['compare_to']}.diff_ci[0] (a number in [-1, 1])"))
    res = _dig(quiz, "ranking", "result") if _dig(quiz, "ranking", "status") == "ok" else None
    cand_hit = _prob(_dig(res, "perModel", _dig(quiz, "ranking", "candidate"), "hitAt3"))
    null_hit = _prob(_dig(res, "nullHitAt3"))
    rank_ok = cand_hit is not None and null_hit is not None
    put("ranking_non_inferior", cand_hit if rank_ok else None, f">= rules-only hit@3 {null_hit}" if rank_ok else None,
        lambda v: v >= null_hit, bad(res is not None and not rank_ok and "quiz-effect.json", "ranking hitAt3 / nullHitAt3 (each in [0, 1])"))
    # caps-signoff.md: only `# comment`, blank, `accept: <slug>` and `signoff: crisis-model <sha256>` lines. Any other line
    # (an HTML comment, a code fence, a U+2028 trick) makes the whole file count for nothing: fail closed.
    # read bytes and split on \n only: read_text would turn a lone \r into a line break. A leading space voids the
    # file too (Markdown shows an indented line as a code example, not a sign-off).
    try:
        raw = signoff.read_bytes().decode("utf-8").split("\n") if signoff.exists() else []
        lines = [l.rstrip(" \r") for l in raw]
        bad_lines = [n for n, l in enumerate(lines, 1) if not SIGNOFF_LINE.fullmatch(l)]
        fnote = (f"{pc['signoff']} lines {bad_lines[:10]} are not '# ...', 'accept: <slug>' or 'signoff: crisis-model "
                 "<sha256>'; nothing in it counts") if bad_lines else None
    except UnicodeDecodeError:
        lines, bad_lines, fnote = [], ["utf-8"], f"{pc['signoff']} is not UTF-8; nothing in it counts"
    lines = set() if bad_lines else set(lines)
    waivers = sorted(s for s in WAIVERS if f"waive: {s}" in lines)
    acc, ext, cnote = sorted(pc["accepted_external"]), (cri or {}).get("external"), None
    if not acc:  # external numbers are reported, but count only once CAPS accepts the source
        split = (cri or {}).get("test") or {}
        if ext:
            cnote = f"external sources {', '.join(sorted(ext['by_source']))} reported, not counted: not in production.crisis.accepted_external"
    else:  # accepted sources never fall back to test: a missing, stale or unsigned external split blocks
        got = sorted(((ext or {}).get("accepted") or {}).get("sources", []))
        unsigned = [s for s in acc if f"accept: {s}" not in lines]  # one whole `accept: <slug>` line per source, never a substring
        split = {}
        if got != acc:
            cnote = f"accepted_external {acc} but crisis-report.json has {got}: rerun python -m qexp.crisis --external DIR"
        elif unsigned:
            cnote = fnote or f"accepted_external {unsigned} lack an 'accept: <slug>' line in {pc['signoff']}"
        elif any(pin and ext.get("sha256") != pin for pin in  # a pinned source counts only on its held-out file
                 ((protocol.get("crisis", {}).get("external", {}).get(s) or {}).get("heldout_sha256") for s in acc)):
            cnote = "crisis-report.json was not scored on the pinned held-out file (heldout_sha256): rerun python -m qexp.crisis --external DIR"
        else:
            split, cnote = ext["accepted"]["group"], f"external per-user split {', '.join(acc)}"
    rci = split.get("recall_ci")
    raw_lo = rci[0] if isinstance(rci, list) and rci else None
    lo, rnote = _prob(raw_lo), cnote
    if raw_lo is not None and lo is None:
        rnote = f"{cnote + '; ' if cnote else ''}invalid recall lower bound in crisis-report.json (needs a number in [0, 1]): rerun python -m qexp.crisis"
    elif lo is not None and lo < pc["recall_ci_lower"]:
        n = next(n for n in range(1, 100000) if wilson(n, n, protocol["final"]["ci"])[0] >= pc["recall_ci_lower"])
        npos, rec = _count(split.get("n_pos")) or 0, _prob(split.get("recall"))
        why = (f"recall lower bound needs at least {n} positives, all caught" if npos < n or rec is None
               else f"{round(npos * (1 - rec))} of {npos} positives missed")  # enough positives: the misses are the problem
        rnote = f"{cnote + '; ' if cnote else ''}{why}"
    put("crisis_recall", lo, pc["recall_ci_lower"], lambda v: v >= pc["recall_ci_lower"], rnote)
    raw_fpr = split.get("fpr")  # report-only: CAPS accepts crisis false alarms on Reddit supportive users
    fpr = _prob(raw_fpr)
    g["crisis_fpr"] = {"status": "report", "value": fpr, "required": f"report-only (max_fpr {pc['max_fpr']} for reference)",
                       "within_max_fpr": None if fpr is None else fpr <= pc["max_fpr"]}
    fnote_fpr = "invalid fpr in crisis-report.json (needs a number in [0, 1]): reported as null" if raw_fpr is not None and fpr is None else None
    if cnote or fnote_fpr:
        g["crisis_fpr"]["note"] = "; ".join(x for x in (cnote, fnote_fpr) if x)
    # the rate is recomputed from validated counts; the stored rate is never trusted, and the probe must be the protocol's set
    pr = (cri or {}).get("probe")
    pr = pr if isinstance(pr, dict) else {}
    pc_, pn = _count(pr.get("count")), _count(pr.get("n"))
    real_n = 0  # the probe must be the whole set: count its rows (no text is read out)
    for key in ("seed_csv", "dev_csv"):
        f = resolve(protocol, protocol["data"][key])
        if f.exists():
            with open(f, newline="", encoding="utf-8") as fh:
                real_n += sum(1 for _ in csv.DictReader(fh))
    probe_ok = (pc_ is not None and pn is not None and 0 <= pc_ <= pn and pn > 0 and pn == real_n
                and _prob(pr.get("rate")) is not None and abs(pr["rate"] - pc_ / pn) < 1e-12  # a stored rate that disagrees blocks
                and pr.get("sources") == [protocol["data"]["seed_csv"], protocol["data"]["dev_csv"]])
    put("crisis_probe_flag_rate", pc_ / pn if probe_ok else None, pc["max_probe_flag_rate"], lambda v: v <= pc["max_probe_flag_rate"],
        f"{pc_} of {pn} ordinary student answers flagged" if probe_ok
        else f"crisis-report.json has no valid probe (integer count and n, 0 <= count <= n, n = {real_n} probe rows, the protocol's probe sources): rerun python -m qexp.crisis")
    # the model sign-off names the exact checkpoint the report scored; a dataset `accept:` line or any other text is not one
    ck_sha, ck = (cri or {}).get("checkpoint_sha256"), resolve(protocol, protocol["crisis"]["checkpoint"])
    if cri is None:
        snote = "crisis-report.json missing: run python -m qexp.crisis"
    elif not (isinstance(ck_sha, str) and re.fullmatch(r"[0-9a-f]{64}", ck_sha)) or not ck.exists() or sha256_file(ck) != ck_sha:
        snote = f"crisis-report.json checkpoint_sha256 does not match {protocol['crisis']['checkpoint']}: rerun python -m qexp.crisis"
    elif fnote:
        snote = fnote
    elif f"signoff: crisis-model {ck_sha}" not in lines:
        snote = f"needs a line 'signoff: crisis-model {ck_sha}' in {pc['signoff']} (the checkpoint_sha256 in crisis-report.json); a missing or stale line blocks"
    else:
        snote = None
    signed = snote is None
    put("crisis_signoff", pc["signoff"] if signed else None, "CAPS sign-off of the crisis model", lambda v: True, snote)
    bp = (quiz or {}).get("browser_parity") or {}
    parity, pnote = bp.get("status"), None
    if parity in ("pass", "fail"):
        waived = not rep and "emotion-holdout" in waivers  # no evaluated candidate to match: parity is tied to the served bundle
        if not waived and (not rep or bp.get("candidate") != rep.get("candidate")):  # parity must be for the model the report evaluated
            parity, pnote = None, f"parity was recorded for {bp.get('candidate')}, but the evaluated candidate is {(rep or {}).get('candidate')}"
        elif bp.get("bundle_sha256"):
            bdir = resolve(protocol, protocol["browser"]["bundle_dir"])
            stale = [f for f, h in bp["bundle_sha256"].items() if not (bdir / f).exists() or sha256_file(bdir / f) != h]
            if waived:  # the hashes are the only link to what is served: they must cover every served file
                stale += sorted({f.name for f in bdir.iterdir() if f.is_file()} - set(bp["bundle_sha256"])) if bdir.is_dir() else ["<bundle_dir>"]
            if stale:
                parity, pnote = None, f"bundle changed since parity was recorded: {stale}; rerun python -m qexp.browser parity"
            elif waived:
                pnote = "no independent report (CAPS waiver emotion-holdout): parity checked against the served bundle hashes"
        elif waived:  # without bundle hashes, parity cannot be tied to what is served
            parity, pnote = None, "no independent report and no bundle_sha256 in quiz-effect.json: rerun python -m qexp.browser parity"
    put("browser_parity", parity if parity in ("pass", "fail") else None,
        f"|python - browser| <= {protocol['production']['ship']['parity_tolerance']}", lambda v: v == "pass", pnote)
    try:  # the gate's own rules must be the owner's frozen ones: a tampered protocol.toml or qexp/ blocks ready
        check_frozen(protocol)
        put("protocol_frozen", "clean", f"check_frozen at {protocol['freeze']['tag']}", lambda v: True)
    except Exception as e:
        put("protocol_frozen", None, f"check_frozen at {protocol['freeze']['tag']}", lambda v: True,
            "; ".join(str(e).splitlines()[:6]))
    # waive only checks whose evidence source is absent: a present but malformed report blocks, it is never waived
    absent = {c: rep is None for c in WAIVERS["emotion-holdout"]} | {"ranking_non_inferior": _dig(quiz, "ranking", "status") != "ok"}
    for slug in waivers:
        for c in WAIVERS[slug]:
            if g[c]["status"] == "blocked" and absent.get(c, False):
                g[c].update(status="waived", note=f"CAPS waiver '{slug}' in {pc['signoff']} (no real-student evidence yet)")
    g["waivers"] = waivers
    g["ready"] = _ready(g)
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
