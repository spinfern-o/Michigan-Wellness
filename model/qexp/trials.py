"""Trials: append-only configs in trials.toml, the cross-fitted dev runner, run records, leaderboard, error report."""
import argparse
import csv
import hashlib
import json
import os
import shutil
import time
import tomllib
import traceback
from pathlib import Path

import numpy as np

from qcnn.data import LABELS
from qexp.data import assign_folds, check_data_unchanged, load_pool
from qexp.metrics import bootstrap, cross_fit, pick_thresholds, score, threshold_grid
from qexp.models import ConfigError, build
from qexp.protocol import check_environment, check_frozen, load_protocol, provenance, require_clean, resolve, sha256_file
from qexp.reproduce import reproduce_gate

META = ("batch", "category", "hypothesis")  # batch-level fields, not part of a model config
TRIAL_KEYS = ("id", "family", "members", "weights")  # allowed besides defaults.all and defaults.<family>
THRESHOLD_MODES = ("fixed", "global", "per_label")


def gates(protocol: dict) -> None:
    """Shared by run-batch, confirm and evaluate: frozen code/data/protocol, pinned environment, committed records."""
    check_frozen(protocol)
    check_environment(protocol)
    fz = protocol["freeze"]
    require_clean([resolve(protocol, x) for x in fz["frozen"] + fz["append_only"]])


def load_trials(path: Path) -> list[dict]:
    path = Path(path)
    if not path.exists() or not path.read_text().strip():
        return []
    out = []
    for b in tomllib.loads(path.read_text()).get("batch", []):
        for t in b.get("trial", []):
            out.append({**t, "batch": b["id"], "category": b["category"], "hypothesis": b.get("hypothesis", "")})
    return out


def merge_config(trial: dict, protocol: dict) -> dict:
    d = protocol.get("defaults", {})
    cfg = {**d.get("all", {}), **d.get(trial.get("family"), {}), **{k: v for k, v in trial.items() if k not in META}}
    cfg["seed"] = protocol["seed"]
    return cfg


def config_hash(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:16]


PATH_KEYS = ("checkpoint", "cache_dir")  # config values that are protocol-relative paths


def resolved(cfg: dict, protocol: dict) -> dict:
    """The config ready for build(): protocol-relative paths made absolute, ensemble member ids replaced by their
    merged configs. Hashes and records use the unresolved config."""
    c = dict(cfg)
    for k in PATH_KEYS:
        if c.get(k) and not Path(c[k]).is_absolute():
            c[k] = str(resolve(protocol, c[k]))
    if c.get("family") == "ensemble":
        by_id = {t["id"]: t for t in load_trials(resolve(protocol, protocol["trials"]))}
        unknown = [m for m in c.get("members", []) if m not in by_id or by_id[m].get("family") == "ensemble"]
        if unknown:
            raise ConfigError(f"ensemble: unknown or nested member trial(s) {unknown}")
        c["member_configs"] = [resolved(merge_config(by_id[m], protocol), protocol) for m in c["members"]]
    return c


def read_metrics(run_dir: Path) -> dict | None:
    p = Path(run_dir) / "metrics.json"
    return json.loads(p.read_text()) if p.exists() else None


def _atomic_json(path: Path, obj) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    os.replace(tmp, path)  # metrics.json appears whole or not at all: a dir without it is an incomplete run


def run_trial(cfg: dict, protocol: dict, out_dir: Path) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    try:
        dv = check_data_unchanged(protocol)
        pool = load_pool(protocol, cfg)
        aug_dir = resolve(protocol, protocol["data"]["augment_dir"])
        (out / "config.json").write_text(json.dumps(
            {"config": cfg, "config_hash": config_hash(cfg), "data_version": dv, "provenance": provenance(protocol),
             "augment_sha256": {n: sha256_file(aug_dir / n) for n in cfg["augment"]}, "excluded": pool.excluded}, indent=2))
        dp, fin = protocol["dev_protocol"], protocol["final"]
        folds = assign_folds(pool, dp["folds"], protocol["seed"])
        texts = np.array(pool.texts, dtype=object)
        dev = np.array([s == "dev" for s in pool.source])
        probs = np.zeros(pool.y.shape)
        rc = resolved(cfg, protocol)
        for f in sorted(set(folds[dev].tolist())):
            model = build(rc).fit(list(texts[folds != f]), pool.y[folds != f])
            test = dev & (folds == f)
            probs[test] = model.predict_proba(list(texts[test]))
        P, Y, F = probs[dev], pool.y[dev], folds[dev]
        G = [g for g, d in zip(pool.group, dev) if d]
        kw = dict(mode=cfg["threshold_mode"], fixed=cfg["threshold"], grid=threshold_grid(dp["threshold_grid"]),
                  min_pos=dp["min_pos_per_label_threshold"])
        pred, per_fold = cross_fit(P, Y, F, **kw)
        s = score(Y, pred)
        ci = bootstrap(Y, pred, G, n=fin["bootstrap_resamples"], seed=protocol["seed"], ci=fin["ci"])
        ids = [r for r, d in zip(pool.row_id, dev) if d]
        with open(out / "oof_predictions.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["row_id", "fold"] + [f"gold_{l}" for l in LABELS] + [f"prob_{l}" for l in LABELS] + [f"pred_{l}" for l in LABELS])
            for i in range(len(ids)):
                w.writerow([ids[i], int(F[i])] + [int(v) for v in Y[i]] + [repr(float(v)) for v in P[i]] + [int(v) for v in pred[i]])
        (out / "thresholds.json").write_text(json.dumps(
            {"final": pick_thresholds(P, Y, **kw).tolist(), "per_fold": {str(k): v for k, v in per_fold.items()}}, indent=2))
        m = {"status": "ok", **s, "fold_macro_f1": {str(f): score(Y[F == f], pred[F == f])["macro_f1"] for f in sorted(set(F.tolist()))},
             "dev_ci": ci["ci"], "seconds": round(time.time() - t0, 2)}
    except Exception as e:  # failed trials keep their error log and still count toward the budget
        (out / "error.log").write_text(traceback.format_exc())
        m = {"status": "failed", "error": f"{type(e).__name__}: {e}", "seconds": round(time.time() - t0, 2)}
    _atomic_json(out / "metrics.json", m)
    return m


def validate(protocol: dict) -> list[dict]:
    from qexp.loop import analyze, load_state
    s = protocol["search"]
    trials = load_trials(resolve(protocol, protocol["trials"]))
    runs = resolve(protocol, protocol["runs_dir"])
    problems = []
    ids = [t["id"] for t in trials]
    problems += [f"duplicate trial id {i}" for i in sorted({i for i in ids if ids.count(i) > 1})]
    for b in sorted({t["batch"] for t in trials}):
        n = sum(t["batch"] == b for t in trials)
        if n > s["batch_size"]:
            problems.append(f"batch {b} has {n} trials > batch_size {s['batch_size']}")
    a = analyze(load_state(protocol), s)
    d = protocol.get("defaults", {})
    for t in trials:
        known = set(d.get("all", {})) | set(d.get(t.get("family"), {})) | set(TRIAL_KEYS) | set(META)
        unknown = sorted(set(t) - known)
        if unknown:  # a typo like goemotion_n would silently run the defaults and waste budget
            problems.append(f"{t['id']}: unknown key(s) {unknown}")
        cfg = merge_config(t, protocol)
        if cfg.get("threshold_mode") not in THRESHOLD_MODES:
            problems.append(f"{t['id']}: threshold_mode {cfg.get('threshold_mode')!r} not in {THRESHOLD_MODES}")
        if not isinstance(cfg.get("threshold"), (int, float)) or not 0 < cfg["threshold"] <= 1:
            problems.append(f"{t['id']}: threshold {cfg.get('threshold')!r} must be in (0, 1]")
        if t["category"] not in s["categories"]:
            problems.append(f"{t['id']}: category {t['category']!r} not in {s['categories']}")
        rec = runs / t["id"] / "config.json"
        if read_metrics(runs / t["id"]) is not None:
            if rec.exists() and json.loads(rec.read_text())["config_hash"] != config_hash(cfg):
                problems.append(f"{t['id']} changed after it ran: trial configs are immutable; add a new trial instead")
            continue
        try:
            build(resolved(cfg, protocol))
        except ConfigError as e:
            problems.append(f"{t['id']}: {e}")
        if t["category"] in a["plateaued"]:
            problems.append(f"{t['id']}: category {t['category']} has plateaued; next category is {a['next_category']}")
    if problems:
        raise ValueError("trials.toml invalid:\n" + "\n".join(problems))
    return trials


def run_batch(protocol: dict) -> list[str]:
    runs = resolve(protocol, protocol["runs_dir"])
    runs.mkdir(parents=True, exist_ok=True)
    lock = runs.with_name(runs.name + ".lock")  # beside runs/, so it never shows up as an untracked run file
    try:
        os.close(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
    except FileExistsError:
        raise RuntimeError(f"{lock} exists: a batch is running, or one crashed. Delete the lock only if no batch is running.")
    try:
        trials = load_trials(resolve(protocol, protocol["trials"]))
        for t in trials:  # an interrupted run never wrote metrics.json and was never committed
            d = runs / t["id"]
            if d.exists() and read_metrics(d) is None:
                shutil.rmtree(d)
        gates(protocol)
        reproduce_gate(protocol)
        check_data_unchanged(protocol)
        trials = validate(protocol)
        pending = [t for t in trials if read_metrics(runs / t["id"]) is None]
        if not pending:
            return []
        batch = [t for t in pending if t["batch"] == min(p["batch"] for p in pending)]
        used = sum(read_metrics(runs / t["id"]) is not None for t in trials)
        if used + len(batch) > protocol["search"]["max_trials"]:
            raise RuntimeError(f"batch {batch[0]['batch']} would use {used + len(batch)} trials > max_trials {protocol['search']['max_trials']}")
        for t in batch:
            run_trial(merge_config(t, protocol), protocol, runs / t["id"])
        return [t["id"] for t in batch]
    finally:
        lock.unlink(missing_ok=True)


def report(protocol: dict) -> Path:
    runs = resolve(protocol, protocol["runs_dir"])
    rows = []
    for t in load_trials(resolve(protocol, protocol["trials"])):
        m = read_metrics(runs / t["id"])
        if m is not None:
            rows.append((t, m))
    rows.sort(key=lambda tm: (tm[1]["status"] != "ok", -(tm[1].get("macro_f1") or 0)))
    lines = ["# Leaderboard (dev: cross-fitted out-of-fold macro-F1)", "",
             "| trial | batch | category | family | macro-F1 | 95% CI | " + " | ".join(LABELS) + " | status |",
             "|---" * (len(LABELS) + 7) + "|"]
    for t, m in rows:
        if m["status"] == "ok":
            per = " | ".join(f"{m['per_label'][l]['f1']:.3f}" for l in LABELS)
            lines.append(f"| {t['id']} | {t['batch']} | {t['category']} | {t['family']} | {m['macro_f1']:.4f} | "
                         f"[{m['dev_ci'][0]:.3f}, {m['dev_ci'][1]:.3f}] | {per} | ok |")
        else:
            lines.append(f"| {t['id']} | {t['batch']} | {t['category']} | {t['family']} | | | " + " | " * (len(LABELS) - 1) + f" | failed: {m['error'][:60]} |")
    path = runs / "LEADERBOARD.md"
    path.write_text("\n".join(lines) + "\n")
    return path


def errors(protocol: dict, trial_id: str) -> Path:
    d = resolve(protocol, protocol["runs_dir"]) / trial_id
    cfg = json.loads((d / "config.json").read_text())["config"]
    pool = load_pool(protocol, cfg)
    text = dict(zip(pool.row_id, pool.texts))
    out = []
    with open(d / "oof_predictions.csv", newline="") as f:
        for r in csv.DictReader(f):
            gold = [l for l in LABELS if r[f"gold_{l}"] == "1"]
            pred = [l for l in LABELS if r[f"pred_{l}"] == "1"]
            out.append({"row_id": r["row_id"], "wrong": len(set(gold) ^ set(pred)), "gold": ";".join(gold),
                        "pred": ";".join(pred), "text": text.get(r["row_id"], ""),
                        **{f"prob_{l}": f"{float(r[f'prob_{l}']):.3f}" for l in LABELS}})
    out.sort(key=lambda r: -r["wrong"])
    path = d / "errors.csv"
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]) if out else ["row_id"])
        w.writeheader()
        w.writerows(out)
    return path


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m qexp.trials")
    ap.add_argument("--protocol", type=Path, default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("validate")
    sub.add_parser("run-batch")
    sub.add_parser("report")
    e = sub.add_parser("errors")
    e.add_argument("trial_id")
    a = ap.parse_args(argv)
    p = load_protocol(a.protocol) if a.protocol else load_protocol()
    from qexp.loop import status
    if a.cmd == "validate":
        print(f"ok: {len(validate(p))} trials")
    elif a.cmd == "run-batch":
        print("ran:", run_batch(p))
    elif a.cmd == "report":
        print(report(p))
        print(json.dumps(status(p), indent=2))
    else:
        print(errors(p, a.trial_id))


if __name__ == "__main__":
    main()
