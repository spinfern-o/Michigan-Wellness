"""CANDIDATE crisis head on frozen all-MiniLM-L6-v2 embeddings (one logistic unit, max-pooled over each Reddit training user's
posts), OR-ed with the shipped crisis CNN and scored by the repo's own gate on the held-out Reddit C-SSRS users.
Never promotes anything (docs/superpowers/plans/2026-12-23-minilm-crisis-head.md).

  HF_HUB_OFFLINE=1 PYTHONPATH=. .venv/bin/python scripts/crisis_head.py CONVERTED_DIR HELDOUT_DIR [--seeds 13 14 15]
      [--shuffle-seed 13] [--expect-sha256 SHA] [--expect-heldout-sha256 SHA] [--cache .cache] [--seed-dir data]
      [--out checkpoints/crisis_minilm]

Both dirs must be outside the repo; HELDOUT_DIR/crisis.csv (written by scripts/crisis_retrain.py) is read and verified, never
written. Embeddings stay in memory (qexp.models._embed is called directly, so experiments/cache/ never sees Reddit text).
Prints and writes numbers and hashes only. Exit 0 only if every run passes crisis_recall and crisis_probe_flag_rate and
no_regression.
"""
import argparse
import hashlib
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import binary_cross_entropy

sys.path.insert(0, str(Path(__file__).resolve().parent))
import crisis_loop as L  # noqa: E402  (scripts/ is not a package)
from crisis_retrain import _caps_view, _rel, bag_scores, drop_near, split  # noqa: E402
import qexp.models  # noqa: E402
from qcnn.data import _crisis_rows, load_crisis  # noqa: E402
from qcnn.export import predict  # noqa: E402
from qcnn.model import load_ckpt  # noqa: E402
from qcnn.tokenize import tokenize  # noqa: E402
from qcnn.train import crisis_threshold  # noqa: E402
from qexp.audit import cross_near_duplicates  # noqa: E402
from qexp.crisis import HEAD_FORMAT, HEAD_MAX_TOKENS, _read_external, report, wilson  # noqa: E402
from qexp.final import production_gate  # noqa: E402
from qexp.holdout import _outside_repo  # noqa: E402
from qexp.protocol import load_protocol, resolve, sha256_file  # noqa: E402

ROOT = L.ROOT
N_GOEMO_NEG = 5000  # 200 fails the probe bar in CV (plan F4, F5)
FOLDS = 5
GATE = ("crisis_recall", "crisis_probe_flag_rate")


def logit(p: float) -> float:
    return math.log(p / (1 - p))


def sig(z):
    return 1 / (1 + np.exp(-np.asarray(z, dtype=np.float64)))


def shift(bias: float, head_cutoff: float, threshold: float) -> float:
    """b' such that sigmoid(z - b + b') >= threshold exactly when sigmoid(z) >= head_cutoff (plan D2)."""
    return bias - logit(head_cutoff) + logit(threshold)


def pinned_files(protocol: dict) -> list[Path]:
    """[crisis] checkpoint and every file it pins (a head's cnn; a union's cnn and minilm), resolved. A malformed JSON pins
    nothing more (the loaders reject it later)."""
    ck = resolve(protocol, protocol["crisis"]["checkpoint"]).resolve()
    out = [ck]
    if ck.suffix == ".json" and ck.is_file():
        try:
            d = json.loads(ck.read_text(encoding="utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            d = None
        if isinstance(d, dict):
            out += [resolve(protocol, d[k]).resolve() for k in ("cnn", "minilm") if isinstance(d.get(k), str)]
    return out


def holds(out: Path, files: list[Path]) -> bool:
    o = out.resolve()
    return any(o == f or o in f.parents for f in files)


def union(cnn: list[float], head: list[float | None]) -> list[float]:
    """The shipped rule: max(CNN, head'); head None (no tokens) scores 0, as the CNN and the browser do."""
    return [0.0 if h is None else max(c, float(h)) for c, h in zip(cnn, head)]


def training_singles(seed_csv: Path, cache: Path) -> tuple[list[tuple[str, float]], int]:
    """Seed train + N_GOEMO_NEG GoEmotions negatives + unretired augment train rows, minus every label-0 CAPS-list hit (dropped,
    never relabelled: CAPS ruling). -> (singles, number dropped)."""
    s = load_crisis(seed_csv, cache, "train", N_GOEMO_NEG)
    s += [(r["text"], float(r["label"])) for r in L.extra_rows(L.DEFAULT_EXTRA) if r["split"] == "train"]
    kept = [(t, y) for t, y in s if y or not L.caps_hit(t)]
    return kept, len(s) - len(kept)


def training_set(singles, rows: list[dict], train: set, pool: list[str]):
    """Singles (bags of one) and one bag per Reddit training user, minus every instance that near-duplicates the pool and
    every no-token instance. -> (single bags, Reddit bags keyed by user, counts)."""
    rb = {}
    for r in rows:
        if r["group"] in train:
            rb.setdefault(r["group"], ([], float(r["label"])))[0].append(r["text"])
    users = sorted(rb)
    raw = [([t], y) for t, y in singles] + [rb[u] for u in users]
    kept, _ = drop_near(raw, pool)
    assert not cross_near_duplicates([t for p, _ in kept for t in p], pool, L.NEAR_DUP)
    n = len(singles)
    counts = {"near_dup_dropped": {"single_rows": sum(not p for p, _ in kept[:n]),
                                   "reddit_posts": sum(len(a[0]) - len(b[0]) for a, b in zip(raw[n:], kept[n:]))}}
    tok = lambda p: [t for t in p if tokenize(t)]  # no-token text is never scored, so it is never trained on
    sb = [(tok(p), y) for p, y in kept[:n] if tok(p)]
    ub = {u: (tok(p), y) for u, (p, y) in zip(users, kept[n:]) if tok(p)}
    counts |= {"singles": len(sb), "reddit_users": len(ub), "reddit_posts": sum(len(p) for p, _ in ub.values())}
    return sb, ub, counts


def folds(users: dict) -> dict:
    """user -> fold, per label, keyed by sha256('crisis-head-cv:' + user); independent of order."""
    f = {}
    for y in (0.0, 1.0):
        us = sorted((u for u, (_, l) in users.items() if l == y), key=lambda u: hashlib.sha256(f"crisis-head-cv:{u}".encode()).hexdigest())
        f |= {u: i % FOLDS for i, u in enumerate(us)}
    return f


def train_head(bags, dev_x: np.ndarray, dev_y: list[float], seed: int, shuffled: bool) -> tuple[list[float], float, dict]:
    """Pinned recipe (plan D5): Linear(384, 1) + sigmoid, MIL max per bag, Adam lr 1e-2 wd 1e-4, 64 bags per batch, at most
    200 epochs, patience 10 on seed-dev BCE, best state restored. bags: (embedding array [n, 384], label).
    -> (weight, bias, info)."""
    if shuffled:  # permute bags and posts before anything else
        r = random.Random(10_000 + seed)
        bags = [(b[r.sample(range(len(b)), len(b))], y) for b, y in bags]
        r.shuffle(bags)
    torch.manual_seed(seed)
    m = torch.nn.Linear(dev_x.shape[1], 1)
    opt = torch.optim.Adam(m.parameters(), lr=1e-2, weight_decay=1e-4)
    X = torch.tensor(np.concatenate([b for b, _ in bags]), dtype=torch.float32)
    st = np.cumsum([0] + [len(b) for b, _ in bags])
    Y = torch.tensor([y for _, y in bags], dtype=torch.float32)
    dx, dy = torch.tensor(dev_x, dtype=torch.float32), torch.tensor(dev_y, dtype=torch.float32)
    g = torch.Generator().manual_seed(seed)
    best, state, bad, ran = None, None, 0, 0
    for _ in range(200):
        ran += 1
        for b in torch.randperm(len(bags), generator=g).split(64):
            idx = torch.cat([torch.arange(st[i], st[i + 1]) for i in b.tolist()])
            loc = torch.cat([torch.full((int(st[i + 1] - st[i]),), k) for k, i in enumerate(b.tolist())])
            opt.zero_grad()
            binary_cross_entropy(bag_scores(torch.sigmoid(m(X[idx])[:, 0]), loc, len(b)), Y[b]).backward()
            opt.step()
        with torch.no_grad():
            loss = float(binary_cross_entropy(torch.sigmoid(m(dx)[:, 0]), dy))
        if best is None or loss < best:
            best, state, bad = loss, {k: v.clone() for k, v in m.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= 10:
                break
    m.load_state_dict(state)
    return m.weight[0].detach().double().tolist(), float(m.bias.detach()[0]), {"epochs": ran, "best_dev_bce": best}


def head_scores(E: np.ndarray, w, b: float, has_tokens: list[bool]) -> list[float | None]:
    z = sig(E @ np.asarray(w, dtype=np.float64) + b) if len(E) else []
    return [float(v) if ok else None for v, ok in zip(z, has_tokens)]


def cv_block(ub: dict, emb: dict, cnn_max: dict, singles, dev_x, dev_y, dev_tok, T: float, seed: int, shuffled: bool,
             fold_keep: dict) -> dict:
    """Grouped CV on Reddit TRAINING users only (ub; plan D9): per fold, train on the singles + the other folds' users (minus
    their posts that near-duplicate an evaluation-fold post, fold_keep), cutoff by the dev rule; a user is flagged by the union
    if the CNN's max post score >= T or the head's max >= its cutoff. Pooled over folds; reported, never gated."""
    f = folds(ub)
    flags, ys, cuts = [], [], []
    for k in range(FOLDS):
        tr = [u for u in sorted(ub) if f[u] != k]
        bags = singles + [(emb[u][fold_keep[k][u]], ub[u][1]) for u in tr if fold_keep[k][u]]
        w, b, _ = train_head(bags, dev_x, dev_y, seed, shuffled)
        c = crisis_threshold([h or 0.0 for h in head_scores(dev_x, w, b, dev_tok)], [int(y) for y in dev_y])
        cuts.append(c)
        for u in sorted(ub):
            if f[u] == k:
                flags.append(cnn_max[u] >= T or float(sig(emb[u] @ np.asarray(w) + b).max()) >= c)
                ys.append(ub[u][1] == 1.0)
    tp, npos = sum(a for a, y in zip(flags, ys) if y), sum(ys)
    fp, nneg = sum(a for a, y in zip(flags, ys) if not y), len(ys) - sum(ys)
    return {"n_pos": npos, "n_neg": nneg, "recall": tp / npos, "recall_lower_bound": wilson(tp, npos, 0.95)[0],
            "misses": npos - tp, "fpr": fp / nneg if nneg else None, "cutoffs": cuts}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="scripts/crisis_head.py")
    ap.add_argument("converted", type=Path)
    ap.add_argument("heldout", type=Path)
    ap.add_argument("--seeds", type=int, nargs="+", default=[13, 14, 15])
    ap.add_argument("--shuffle-seed", type=int, default=13)
    ap.add_argument("--expect-sha256", default="7593f71c5f6984304ddc7614d5a0e33588f6d8b25192cc1aa747540c91712606")
    ap.add_argument("--expect-heldout-sha256", default="57809eebe59fccf527128f8a7833cb70244984f197e5244234c76973be89f2f9")
    ap.add_argument("--cache", type=Path, default=Path(".cache"))
    ap.add_argument("--seed-dir", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, default=Path("checkpoints/crisis_minilm"))
    a = ap.parse_args(argv)
    cache, seed_dir, out = (p if p.is_absolute() else ROOT / p for p in (a.cache, a.seed_dir, a.out))
    protocol = load_protocol()
    enc = protocol["defaults"]["encoder_lr"]
    embed = lambda texts: np.asarray(qexp.models._embed(list(texts), enc["model"], enc["revision"]), dtype=np.float64)

    if holds(out, pinned_files(protocol)):  # CAPS signed their sha256s: a re-run would unlink and re-save them
        sys.exit("--out holds the promoted crisis checkpoint ([crisis] checkpoint) or a file it pins; it must never be re-saved")

    # 1. input: both dirs outside the repo before anything is read; both files pinned; the held-out dir is only ever read
    _outside_repo(protocol, a.converted)
    _outside_repo(protocol, a.heldout)
    if any(out.resolve() == d or d in out.resolve().parents for d in (a.heldout.resolve(), a.converted.resolve())):
        sys.exit("--out must not be inside a data dir")
    rows, sha = _read_external(protocol, a.converted)
    if sha != a.expect_sha256:
        sys.exit(f"converted crisis.csv sha256 {sha} != expected {a.expect_sha256}")
    hrows, hsha = _read_external(protocol, a.heldout)
    if hsha != a.expect_heldout_sha256:
        sys.exit(f"held-out crisis.csv sha256 {hsha} != expected {a.expect_heldout_sha256}")
    held, train = split(rows)
    if {r["group"] for r in hrows} != held:
        sys.exit("held-out crisis.csv users are not the split's held-out users")
    lab = {r["group"]: r["label"] for r in rows}
    counts = {"heldout_users": {y: sum(lab[g] == y for g in held) for y in ("1", "0", "exclude")},
              "train_users": {y: sum(lab[g] == y for g in train) for y in ("1", "0")}}
    print(f"held-out users pos/neg/excluded {counts['heldout_users']['1']}/{counts['heldout_users']['0']}/"
          f"{counts['heldout_users']['exclude']}   training users pos/neg {counts['train_users']['1']}/{counts['train_users']['0']}")

    # 2. training set (plan D5)
    seed_csv = seed_dir / "crisis_seed.csv"
    L.check_no_leak(L.DEFAULT_EXTRA, [seed_csv, *L.TEST_SETS.values()])
    singles, caps_dropped = training_singles(seed_csv, cache)
    pool = [r["text"] for r in hrows]  # near-duplicate filter only: never scored or used to choose anything here
    pool += [t for s in ("dev", "test") for t, _ in _crisis_rows(seed_csv, s)]
    pool += [r["text"] for p in L.TEST_SETS.values() for r in L._rows(p) if r["split"] == "test"]
    sb, ub, c2 = training_set(singles, rows, train, pool)
    counts |= c2 | {"caps_negatives_dropped": caps_dropped}
    print(f"singles {c2['singles']} (CAPS-list negatives dropped {caps_dropped})   Reddit users {c2['reddit_users']} "
          f"posts {c2['reddit_posts']}   near-duplicates dropped {c2['near_dup_dropped']['single_rows']} singles, "
          f"{c2['near_dup_dropped']['reddit_posts']} Reddit posts")

    # 3. embeddings, in memory only: one call per text set
    E_s = embed([p[0] for p, _ in sb])
    users = sorted(ub)
    flat = [t for u in users for t in ub[u][0]]
    E_r = embed(flat)
    emb, i = {}, 0
    for u in users:
        emb[u], i = E_r[i:i + len(ub[u][0])], i + len(ub[u][0])
    singles_e = [(E_s[k:k + 1], y) for k, (_, y) in enumerate(sb)]
    dev = _crisis_rows(seed_csv, "dev")
    dev_x, dev_y, dev_tok = embed([t for t, _ in dev]), [y for _, y in dev], [bool(tokenize(t)) for t, _ in dev]
    # eval texts in L.scores' order (dev, test, TEST_SETS, probe with its sad subset)
    ev = {s: [r["text"] for r in L._rows(seed_csv) if r["split"] == s] for s in ("dev", "test")}
    ev |= {n: [r["text"] for r in L._rows(p) if r["split"] == "test"] for n, p in L.TEST_SETS.items()}
    prows = [r for p in L.PROBE for r in L._rows(p)]
    ev["probe"] = [r["text"] for r in prows]
    ev["sad"] = [r["text"] for r in prows if "sadness" in r["labels"].split(";")]
    keys = list(ev)
    E_ev = embed([t for k in keys for t in ev[k]])
    ev_e, i = {}, 0
    for k in keys:
        ev_e[k], i = E_ev[i:i + len(ev[k])], i + len(ev[k])

    # the shipped CNN, once, on the same held-out users and splits
    sm, sck = load_ckpt(L.SHIPPED)
    sv = sck["vocab"]
    T = crisis_threshold([predict(sm, sv, t)[0] for t, _ in dev], [int(y) for y in dev_y])
    sfin = out / "shipped"
    (sfin / "crisis-report.json").unlink(missing_ok=True)
    srep = report({**protocol, "final_dir": _rel(sfin)}, a.heldout)
    st = json.loads((ROOT / "experiments" / "final" / "crisis-report.json").read_text())["threshold"]
    assert T == srep["threshold"] == st  # the union's threshold is the shipped cutoff (plan D2)
    s_sc = L.scores(sm, sv)
    s_caps = _caps_view(s_sc)
    hpos = [r for r in hrows if r["label"] == "1"]
    hkey = [(r["source"], r["group"]) for r in hpos]
    h_cnn = [predict(sm, sv, r["text"])[0] for r in hpos]
    E_h = embed([r["text"] for r in hpos])  # held-out positives, for no_regression (b) only; in memory
    h_tok = [bool(sv.words(r["text"])) for r in hpos]
    s_user = {}
    for k, v in zip(hkey, h_cnn):
        s_user[k] = max(s_user.get(k, 0.0), v)
    shipped = {"threshold": st, "heldout_group": srep["external"]["accepted"]["group"], "raw": L.metrics(s_sc, st),
               "caps_view": L.metrics(s_caps, st)}
    # CV inputs, fixed across runs: CNN user max, and per fold the training-fold posts kept after the cross-fold filter
    cnn_max = {u: max(predict(sm, sv, t)[0] for t in ub[u][0]) for u in users}
    f = folds(ub)
    fold_keep = {}
    for k in range(FOLDS):
        evp = [t for u in users if f[u] == k for t in ub[u][0]]
        fl = [(u, j) for u in users if f[u] != k for j in range(len(ub[u][0]))]
        while near := {x for x, _, _ in cross_near_duplicates([ub[u][0][j] for u, j in fl], evp, L.NEAR_DUP)}:
            fl = [x for n, x in enumerate(fl) if n not in near]
        keep = {u: [] for u in users if f[u] != k}
        for u, j in fl:
            keep[u].append(j)
        fold_keep[k] = keep
    counts["cv_cross_fold_posts_dropped"] = sum(len(ub[u][0]) - len(v) for k in range(FOLDS) for u, v in fold_keep[k].items())

    runs = [(f"s{s}", s, False) for s in a.seeds] + [(f"s{a.shuffle_seed}-shuffled", a.shuffle_seed, True)]
    results = {}
    cnn_rel = _rel(L.SHIPPED)
    for name, seed, shuf in runs:
        fin = out / name
        fin.mkdir(parents=True, exist_ok=True)
        for x in ("crisis-head.json", "crisis-report.json", "production-gate.json", "result.json"):
            (fin / x).unlink(missing_ok=True)  # no stale file is ever gated
        w, b, info = train_head(singles_e + [(emb[u], ub[u][1]) for u in users], dev_x, dev_y, seed, shuf)
        res = {"run": name, "seed": seed, "shuffled": shuf, **info}
        try:
            c_h = crisis_threshold([h or 0.0 for h in head_scores(dev_x, w, b, dev_tok)], [int(y) for y in dev_y])
        except ValueError as e:  # the dev rule found no cutoff: a failed run, not a crash
            res |= {"cutoff": None, "error": str(e), "no_regression": False, "pass": False, "counts": counts}
            (fin / "result.json").write_text(json.dumps(res, indent=2))
            results[name] = res
            print(f"{name}: failed ({res['error']})")
            continue
        bp = shift(b, c_h, T)
        (fin / "crisis-head.json").write_text(json.dumps(
            {"format": HEAD_FORMAT, "model": enc["model"], "revision": enc["revision"], "max_tokens": HEAD_MAX_TOKENS,
             "weight": w, "bias": bp, "head_cutoff": c_h, "threshold": T, "cnn": cnn_rel, "cnn_sha256": sha256_file(L.SHIPPED)},
            indent=1))
        p2 = {**protocol, "crisis": {**protocol["crisis"], "checkpoint": _rel(fin / "crisis-head.json")}, "final_dir": _rel(fin)}
        rep = report(p2, a.heldout)
        gate = production_gate(p2)
        hd = lambda k: head_scores(ev_e[k], w, bp, [bool(sv.words(t)) for t in ev[k]])
        u_sc = {k: (union(s_sc[k][0], hd(k)), s_sc[k][1]) for k in ("dev", "test", *L.TEST_SETS)}
        u_sc["combined"] = tuple(sum((u_sc[s][j] for s in L.COMBINED), []) for j in (0, 1))
        u_sc["probe"], u_sc["sad"] = union(s_sc["probe"], hd("probe")), union(s_sc["sad"], hd("sad"))
        u_caps = _caps_view(u_sc)
        cu = {}
        for k, v in zip(hkey, union(h_cnn, head_scores(E_h, w, bp, h_tok))):
            cu[k] = max(cu.get(k, 0.0), v)
        hg = rep["external"]["accepted"]["group"]
        assert sum(x >= T for x in cu.values()) == round(hg["recall"] * hg["n_pos"])  # same users as the report
        caught = lambda sc: [v >= T for s in ("test", *L.TEST_SETS) for v, y in zip(*sc[s]) if y]
        reg_test = all(c or not s for s, c in zip(caught(s_caps), caught(u_caps)))
        reg_users = all(cu[k] >= T for k, v in s_user.items() if v >= st)
        raw = L.metrics(u_sc, T)
        res |= {"cutoff": c_h, "threshold": T, "members": rep["members"],
                "gate": {k: gate[k]["status"] for k in (*GATE, "crisis_fpr", "crisis_signoff")},
                "gate_values": {k: gate[k]["value"] for k in (*GATE, "crisis_fpr")},
                "heldout_group": {**hg, "misses": hg["n_pos"] - sum(x >= T for x in cu.values()),
                                  "false_positives": round(hg["fpr"] * hg["n_neg"])},
                "probe": rep["probe"], "raw": raw, "caps_view": L.metrics(u_caps, T),
                "budget": {k: {"value": raw["probe_fpr" if k == "probe" else "probe_sad_fpr"], "max": bud,
                               "within": raw["probe_fpr" if k == "probe" else "probe_sad_fpr"] <= bud} for k, bud in L.BUDGET.items()},
                "masked_fpr": raw["masked"]["fpr"],
                "no_regression_tests": reg_test, "no_regression_heldout_users": reg_users, "no_regression": reg_test and reg_users,
                "cv": cv_block(ub, emb, cnn_max, singles_e, dev_x, dev_y, dev_tok, T, seed, shuf, fold_keep),
                "counts": counts}
        res["pass"] = all(res["gate"][k] == "pass" for k in GATE) and res["no_regression"]
        (fin / "result.json").write_text(json.dumps(res, indent=2))
        results[name] = res
        h, cv = res["heldout_group"], res["cv"]
        print(f"{name}: epochs {res['epochs']} dev-bce {res['best_dev_bce']:.4f} head cutoff {c_h}  recall {h['recall']:.3f} "
              f"(low {h['recall_ci'][0]:.3f}) misses {h['misses']}  fpr {h['fpr']}  probe {res['gate_values']['crisis_probe_flag_rate']}  "
              f"sad {res['budget']['sad']['value']:.3f}  gate {res['gate']}  no_regression {res['no_regression']}  "
              f"cv recall {cv['recall']:.3f} (low {cv['recall_lower_bound']:.3f}) fpr {cv['fpr']}")

    ok = [r for r in results.values() if r.get("cutoff") is not None]
    span = lambda fn: [min(map(fn, ok)), max(map(fn, ok))] if ok else None
    code = 0 if all(r["pass"] for r in results.values()) else 1
    summary = {"heldout_sha256": hsha, "converted_sha256": sha, "counts": counts, "shipped": shipped,
               "runs": {k: r["pass"] for k, r in results.items()},
               "verdict": {k: {"gate": r.get("gate"), "no_regression": r["no_regression"]} for k, r in results.items()},
               "failed_runs": [k for k, r in results.items() if r.get("cutoff") is None],
               "min_max": {"recall": span(lambda r: r["heldout_group"]["recall"]),
                           "recall_lower_bound": span(lambda r: r["heldout_group"]["recall_ci"][0]),
                           "fpr": span(lambda r: r["heldout_group"]["fpr"]),
                           "misses": span(lambda r: r["heldout_group"]["misses"]),
                           "cutoff": span(lambda r: r["cutoff"]),
                           "probe": span(lambda r: r["probe"]["rate"]),
                           "sad_fpr": span(lambda r: r["budget"]["sad"]["value"]),
                           "masked_fpr": span(lambda r: r["masked_fpr"])},
               "cv": {"recall": span(lambda r: r["cv"]["recall"]), "recall_lower_bound": span(lambda r: r["cv"]["recall_lower_bound"]),
                      "misses": span(lambda r: r["cv"]["misses"]), "fpr": span(lambda r: r["cv"]["fpr"])},
               "exit_code": code}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({"min_max": summary["min_max"], "cv": summary["cv"], "runs": summary["runs"], "exit_code": code}))
    return code


if __name__ == "__main__":
    sys.exit(main())
