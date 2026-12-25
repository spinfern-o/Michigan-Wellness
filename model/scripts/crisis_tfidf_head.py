"""CANDIDATE tf-idf crisis head (one logistic unit on its own word + char_wb tf-idf features, max-pooled over each Reddit training
user's posts), OR-ed with the shipped crisis CNN and the CAPS-signed MiniLM head in a crisis_union/1 checkpoint, and scored by
the repo's own gate on the held-out Reddit C-SSRS users. Never promotes anything (docs/superpowers/plans/
2026-12-24-better-crisis-fallback.md, Task 4: the recipe below is pre-registered and is not changed after the held-out run).

  HF_HUB_OFFLINE=1 PYTHONPATH=. .venv/bin/python scripts/crisis_tfidf_head.py CONVERTED_DIR HELDOUT_DIR [--seeds 13 14 15]
      [--shuffle-seed 13] [--expect-sha256 SHA] [--expect-heldout-sha256 SHA] [--minilm PATH] [--expect-minilm-sha256 SHA]
      [--cache .cache] [--seed-dir data] [--out checkpoints/crisis_tfidf]

The vocabulary is fit on the non-Reddit training singles only (seed train, GoEmotions negatives, unretired augment train rows),
so no served term comes only from Reddit text. Both dirs must be outside the repo; HELDOUT_DIR/crisis.csv is read and verified,
never written, and serves training only as a near-duplicate filter. Prints and writes numbers and hashes only. Exit 0 only if
every run passes crisis_recall and crisis_probe_flag_rate, has no_regression and a bias-only score below the threshold.
Verdict (pre-registered): ship-eligible only with exit 0 and the fallback state's held-out Wilson lower bound >= 0.80 in all runs.
"""
import argparse
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from torch.nn.functional import binary_cross_entropy

sys.path.insert(0, str(Path(__file__).resolve().parent))
import crisis_head as H  # noqa: E402  (scripts/ is not a package)
from crisis_head import FOLDS, GATE, L, folds, holds, pinned_files, shift, training_set, training_singles  # noqa: E402
from crisis_retrain import _caps_view, _rel, bag_scores, split  # noqa: E402
import qexp.models  # noqa: E402
from qcnn.data import _crisis_rows  # noqa: E402
from qcnn.export import predict  # noqa: E402
from qcnn.model import load_ckpt  # noqa: E402
from qcnn.tokenize import tokenize  # noqa: E402
from qcnn.train import crisis_threshold  # noqa: E402
from qexp.audit import cross_near_duplicates  # noqa: E402
from qexp.browser import PY_SPACE, score_exported  # noqa: E402
from qexp.crisis import UNION_FORMAT, _external_block, _read_external, load_head, report, wilson  # noqa: E402
from qexp.final import production_gate  # noqa: E402
from qexp.holdout import _outside_repo  # noqa: E402
from qexp.protocol import load_protocol, resolve, sha256_file  # noqa: E402

ROOT = L.ROOT
DECIMALS = 7
FALLBACK_LB = 0.80  # CAPS's bar, applied to the fallback state on its own (owner, 2026-12-24)
SIGNED = "checkpoints/crisis_minilm/s13/crisis-head.json"
SIGNED_SHA = "d191f1bab4059eaf547c9fcc4da836329ae8669e763eb4a001676a0b35cddc39"
RUN_FILES = ("crisis-union.json", "crisis-report.json", "production-gate.json", "result.json")


def own_vec() -> FeatureUnion:
    """Pinned vocabulary (Bnr): word 1-2-grams + char_wb 2-5-grams, sublinear tf, min_df 3, sklearn defaults otherwise."""
    common = dict(sublinear_tf=True, min_df=3)
    return FeatureUnion([("word", TfidfVectorizer(ngram_range=(1, 2), **common)),
                         ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), **common))])


def _to_t(X):
    X = X.tocoo()
    return torch.sparse_coo_tensor(np.vstack([X.row, X.col]), X.data.astype(np.float32), X.shape).coalesce()


def train_sparse(X, starts, Y, dX, dy, seed: int, shuffled: bool) -> tuple[np.ndarray, float, dict]:
    """Pinned head: w, b uniform +-1/sqrt(D); Adam lr 1e-2 wd 1e-4; 64 bags per batch; <= 200 epochs; patience 10 on seed-dev
    BCE; best state restored; MIL max per bag. X: CSR of all instances, bag i = rows starts[i]:starts[i+1]."""
    nb = len(Y)
    if shuffled:  # permute bags and posts before anything else
        r = random.Random(10_000 + seed)
        order = list(range(nb))
        r.shuffle(order)
        rows = []
        for i in order:
            idx = list(range(starts[i], starts[i + 1]))
            rows += r.sample(idx, len(idx))
        X = X[rows]
        starts = np.concatenate([[0], np.cumsum([starts[i + 1] - starts[i] for i in order])])
        Y = [Y[i] for i in order]
    torch.manual_seed(seed)
    D = X.shape[1]
    w = torch.zeros(D, 1, requires_grad=True)
    b0 = torch.zeros(1, requires_grad=True)
    torch.nn.init.uniform_(w, -1 / math.sqrt(D), 1 / math.sqrt(D))
    torch.nn.init.uniform_(b0, -1 / math.sqrt(D), 1 / math.sqrt(D))
    opt = torch.optim.Adam([w, b0], lr=1e-2, weight_decay=1e-4)
    Xt, dXt = _to_t(X), _to_t(dX)
    bag_of = torch.tensor(np.repeat(np.arange(nb), np.diff(starts)))
    Yt, dyt = torch.tensor(Y, dtype=torch.float32), torch.tensor(dy, dtype=torch.float32)
    g = torch.Generator().manual_seed(seed)
    best, state, bad, ran = None, None, 0, 0
    for _ in range(200):
        ran += 1
        for bb in torch.randperm(nb, generator=g).split(64):
            mask = torch.zeros(nb, dtype=torch.bool)
            mask[bb] = True
            sel = mask[bag_of].nonzero()[:, 0]
            loc = torch.full((nb,), -1, dtype=torch.long)
            loc[bb] = torch.arange(len(bb))
            opt.zero_grad()
            p = torch.sigmoid(torch.sparse.mm(Xt.index_select(0, sel), w)[:, 0] + b0)
            binary_cross_entropy(bag_scores(p, loc[bag_of[sel]], len(bb)), Yt[bb]).backward()
            opt.step()
        with torch.no_grad():
            loss = float(binary_cross_entropy(torch.sigmoid(torch.sparse.mm(dXt, w)[:, 0] + b0), dyt))
        if best is None or loss < best:
            best, state, bad = loss, (w.detach().clone(), b0.detach().clone()), 0
        else:
            bad += 1
            if bad >= 10:
                break
    return state[0][:, 0].double().numpy(), float(state[1][0]), {"epochs": ran, "best_dev_bce": best}


def build(bags, vec):
    X = vec.transform([t for p, _ in bags for t in p]).tocsr()
    return X, np.concatenate([[0], np.cumsum([len(p) for p, _ in bags])]), [y for _, y in bags]


def raw_scores(vec, w, b, texts) -> np.ndarray:
    return np.asarray(1 / (1 + np.exp(-(vec.transform(texts) @ w + b)))).ravel()


def export_doc(vec, w, b: float) -> dict:
    """The head as a one-label tfidf_lr/1 doc (export_tfidf's block shape), idf and coef rounded to DECIMALS."""
    rnd = lambda xs: [round(float(x), DECIMALS) for x in xs]
    blocks = []
    for name, v in vec.transformer_list:
        p = v.get_params()
        blocks.append({"name": name, "analyzer": p["analyzer"], "ngram": list(p["ngram_range"]), "sublinear_tf": bool(p["sublinear_tf"]),
                       "terms": [t for t, _ in sorted(v.vocabulary_.items(), key=lambda kv: kv[1])], "idf": rnd(v.idf_)})
    assert sum(len(bl["terms"]) for bl in blocks) == len(w)
    return {"format": "tfidf_lr/1", "labels": ["crisis"], "space": PY_SPACE, "blocks": blocks, "coef": [rnd(w)],
            "intercept": [round(float(b), DECIMALS)]}


def cutoff_and_shift(doc: dict, dev_t: list[str], dev_y: list[float], T: float) -> tuple[dict, float]:
    """Cutoff c_t by the dev rule on the exported doc's own scores (no-token text 0), then b' so that tf-idf' >= T exactly when
    tf-idf >= c_t. -> (doc with intercept [b'] and head_cutoff c_t, c_t). Raises ValueError when the dev rule finds no cutoff
    or the bias alone scores >= T (every answer without a known n-gram would be flagged)."""
    c = crisis_threshold([float(v) for v in score_exported(doc, dev_t)[:, 0]], [int(y) for y in dev_y])
    bp = shift(doc["intercept"][0], c, T)
    if 1 / (1 + math.exp(-bp)) >= T:
        raise ValueError(f"bias-only score {1 / (1 + math.exp(-bp)):.4f} >= threshold {T}")
    return {**doc, "intercept": [bp], "head_cutoff": c}, c


def union(cnn: list[float], tok: list[bool], *members: list[float]) -> list[float]:
    """The shipped rule: max of the members; no-token text (by the CNN's vocab) scores 0, as the CNN and the browser do."""
    return [max([c, *(m[i] for m in members)]) if ok else 0.0 for i, (c, ok) in enumerate(zip(cnn, tok))]


def _summ(flags, ys) -> dict:
    tp, npos = sum(a for a, y in zip(flags, ys) if y), sum(ys)
    fp, nneg = sum(a for a, y in zip(flags, ys) if not y), len(ys) - sum(ys)
    return {"n_pos": npos, "n_neg": nneg, "recall": tp / npos, "recall_lower_bound": wilson(tp, npos, 0.95)[0],
            "misses": npos - tp, "fpr": fp / nneg if nneg else None}


def cv_block(sb, ub: dict, vec, fold_keep: dict, cnn_max: dict, dX, dev_y, dev_tok, T: float, seed: int, shuffled: bool, mini) -> dict:
    """Grouped CV on Reddit TRAINING users only: per fold, a tf-idf head on the singles + the other folds' users (minus posts
    that near-duplicate an evaluation-fold post), cutoff by the dev rule. The vocabulary (vec) is fit once on the singles
    only, so it never depends on the folds. mini(k) -> {eval-fold user: MiniLM head flag} for the full-union state.
    A user is flagged if any member flags any post. Pooled over folds; reported, never gated."""
    f = folds(ub)
    fb, full, ys = [], [], []
    for k in range(FOLDS):
        bags = sb + [([ub[u][0][j] for j in fold_keep[k][u]], ub[u][1]) for u in sorted(ub) if f[u] != k and fold_keep[k][u]]
        w, b, _ = train_sparse(*build(bags, vec), dX, dev_y, seed, shuffled)
        c = crisis_threshold([float(s) if ok else 0.0 for s, ok in zip(np.asarray(1 / (1 + np.exp(-(dX @ w + b)))).ravel(), dev_tok)],
                             [int(y) for y in dev_y])
        mk = mini(k)
        for u in sorted(ub):
            if f[u] == k:
                a = cnn_max[u] >= T or float(raw_scores(vec, w, b, ub[u][0]).max()) >= c
                fb.append(a)
                full.append(a or mk[u])
                ys.append(ub[u][1] == 1.0)
    return {"fallback": _summ(fb, ys), "full": _summ(full, ys)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="scripts/crisis_tfidf_head.py")
    ap.add_argument("converted", type=Path)
    ap.add_argument("heldout", type=Path)
    ap.add_argument("--seeds", type=int, nargs="+", default=[13, 14, 15])
    ap.add_argument("--shuffle-seed", type=int, default=13)
    ap.add_argument("--expect-sha256", default="7593f71c5f6984304ddc7614d5a0e33588f6d8b25192cc1aa747540c91712606")
    ap.add_argument("--expect-heldout-sha256", default="57809eebe59fccf527128f8a7833cb70244984f197e5244234c76973be89f2f9")
    ap.add_argument("--minilm", default=SIGNED, help="the CAPS-signed MiniLM head the union pins (repo-relative)")
    ap.add_argument("--expect-minilm-sha256", default=SIGNED_SHA)
    ap.add_argument("--cache", type=Path, default=Path(".cache"))
    ap.add_argument("--seed-dir", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, default=Path("checkpoints/crisis_tfidf"))
    a = ap.parse_args(argv)
    cache, seed_dir, out = (p if p.is_absolute() else ROOT / p for p in (a.cache, a.seed_dir, a.out))
    protocol = load_protocol()
    ci = protocol["final"]["ci"]
    enc = protocol["defaults"]["encoder_lr"]
    embed = lambda texts: np.asarray(qexp.models._embed(list(texts), enc["model"], enc["revision"]), dtype=np.float64)

    # 0. never re-save a signed file: --out may not hold [crisis] checkpoint, a file it pins, or the MiniLM member
    if holds(out, pinned_files(protocol) + [resolve(protocol, a.minilm).resolve()]):
        sys.exit("--out holds the promoted crisis checkpoint ([crisis] checkpoint) or a file it pins; it must never be re-saved")

    # 1. input: both dirs outside the repo before anything is read; every file pinned; the held-out dir is only ever read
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
    mp = resolve(protocol, a.minilm)
    if not mp.is_file() or sha256_file(mp) != a.expect_minilm_sha256:
        sys.exit(f"MiniLM head {a.minilm} is missing or its sha256 is not {a.expect_minilm_sha256}")
    held, train = split(rows)
    if {r["group"] for r in hrows} != held:
        sys.exit("held-out crisis.csv users are not the split's held-out users")
    lab = {r["group"]: r["label"] for r in rows}
    counts = {"heldout_users": {y: sum(lab[g] == y for g in held) for y in ("1", "0", "exclude")},
              "train_users": {y: sum(lab[g] == y for g in train) for y in ("1", "0")}}
    print(f"held-out users pos/neg/excluded {counts['heldout_users']['1']}/{counts['heldout_users']['0']}/"
          f"{counts['heldout_users']['exclude']}   training users pos/neg {counts['train_users']['1']}/{counts['train_users']['0']}")

    # 2. training set (crisis_head's) and the vocabulary, fit on the non-Reddit singles only
    seed_csv = seed_dir / "crisis_seed.csv"
    L.check_no_leak(L.DEFAULT_EXTRA, [seed_csv, *L.TEST_SETS.values()])
    singles, caps_dropped = training_singles(seed_csv, cache)
    pool = [r["text"] for r in hrows]  # near-duplicate filter only: never scored or used to choose anything here
    pool += [t for s in ("dev", "test") for t, _ in _crisis_rows(seed_csv, s)]
    pool += [r["text"] for p in L.TEST_SETS.values() for r in L._rows(p) if r["split"] == "test"]
    sb, ub, c2 = training_set(singles, rows, train, pool)
    users = sorted(ub)
    vec = own_vec().fit([p[0] for p, _ in sb])  # never Reddit posts: no served term comes only from Reddit text
    counts |= c2 | {"caps_negatives_dropped": caps_dropped, "vocab_terms": {n: len(v.vocabulary_) for n, v in vec.transformer_list}}
    print(f"singles {c2['singles']} (CAPS-list negatives dropped {caps_dropped})   Reddit users {c2['reddit_users']} "
          f"posts {c2['reddit_posts']}   vocab {counts['vocab_terms']}")
    dev = _crisis_rows(seed_csv, "dev")
    dev_t, dev_y = [t for t, _ in dev], [y for _, y in dev]
    dev_tok = [bool(tokenize(t)) for t in dev_t]
    dX = vec.transform(dev_t)

    # 3. the shipped CNN and the signed MiniLM head, once; MiniLM embeddings stay in memory (one call per text set)
    sm, sck = load_ckpt(L.SHIPPED)
    sv = sck["vocab"]
    T = crisis_threshold([predict(sm, sv, t)[0] for t in dev_t], [int(y) for y in dev_y])
    _, _, mh = load_head(protocol, mp)  # checks the encoder pin, the pinned CNN's sha and its dev-rule threshold
    assert mh["threshold"] == T and resolve(protocol, mh["cnn"]).resolve() == L.SHIPPED.resolve()
    mw, mb = np.asarray(mh["weight"], dtype=np.float64), mh["bias"]  # mb is already b' (head' >= T <=> head >= its cutoff)
    m_sc = lambda E, texts: [float(v) if sv.words(t) else 0.0 for v, t in zip(H.sig(E @ mw + mb) if len(texts) else [], texts)]
    reps = {}
    for tag, ck in (("shipped", _rel(L.SHIPPED)), ("signed", _rel(mp))):
        fin = out / tag
        (fin / "crisis-report.json").unlink(missing_ok=True)
        reps[tag] = report({**protocol, "crisis": {**protocol["crisis"], "checkpoint": ck}, "final_dir": _rel(fin)}, a.heldout)
    st = json.loads((ROOT / "experiments" / "final" / "crisis-report.json").read_text())["threshold"]
    assert T == reps["shipped"]["threshold"] == reps["signed"]["threshold"] == st
    ev = {s: [r["text"] for r in L._rows(seed_csv) if r["split"] == s] for s in ("dev", "test")}
    ev |= {n: [r["text"] for r in L._rows(p) if r["split"] == "test"] for n, p in L.TEST_SETS.items()}
    prows = [r for p in L.PROBE for r in L._rows(p)]
    ev["probe"] = [r["text"] for r in prows]
    ev["sad"] = [r["text"] for r in prows if "sadness" in r["labels"].split(";")]
    s_sc = L.scores(sm, sv)  # CNN (scores, labels) in ev's order
    cnn_ev = {k: (s_sc[k] if k in ("probe", "sad") else s_sc[k][0]) for k in ev}
    tok_ev = {k: [bool(sv.words(t)) for t in v] for k, v in ev.items()}
    E_ev = embed([t for k in ev for t in ev[k]])
    mini_ev, i = {}, 0
    for k in ev:
        mini_ev[k], i = m_sc(E_ev[i:i + len(ev[k])], ev[k]), i + len(ev[k])
    acc = sorted(set(protocol["production"]["crisis"]["accepted_external"]) & {r["source"] for r in hrows})
    hidx = [i for i, r in enumerate(hrows) if r["source"] in acc]
    h_t = [r["text"] for r in hrows]
    h_cnn = [predict(sm, sv, t)[0] for t in h_t]
    h_tok = [bool(sv.words(t)) for t in h_t]
    hpos = [i for i in hidx if hrows[i]["label"] == "1"]
    h_mini = [0.0] * len(hrows)  # held-out positives only, for the per-user no_regression and report check; in memory
    for i, v in zip(hpos, m_sc(embed([h_t[i] for i in hpos]), [h_t[i] for i in hpos])):
        h_mini[i] = v

    def users_of(s) -> dict:  # held-out positive user -> max post score
        m = {}
        for i in hpos:
            k = (hrows[i]["source"], hrows[i]["group"])
            m[k] = max(m.get(k, 0.0), s[i])
        return m

    s_user, sig_user = users_of(union(h_cnn, h_tok)), users_of(union(h_cnn, h_tok, h_mini))
    g = reps["signed"]["external"]["accepted"]["group"]
    assert sum(v >= T for v in sig_user.values()) == round(g["recall"] * g["n_pos"])  # same users as the report
    shipped = {"threshold": T, "heldout_group": reps["shipped"]["external"]["accepted"]["group"],
               "raw": L.metrics(s_sc, T), "caps_view": L.metrics(_caps_view(s_sc), T)}
    signed_sc = {k: (union(cnn_ev[k], tok_ev[k], mini_ev[k]), s_sc[k][1]) for k in ("dev", "test", *L.TEST_SETS)}
    signed_sc["combined"] = tuple(sum((signed_sc[s][j] for s in L.COMBINED), []) for j in (0, 1))
    signed_sc |= {k: union(cnn_ev[k], tok_ev[k], mini_ev[k]) for k in ("probe", "sad")}
    signed = {"heldout_group": g, "probe": reps["signed"]["probe"], "raw": L.metrics(signed_sc, T), "caps_view": L.metrics(_caps_view(signed_sc), T)}

    # 4. CV inputs, fixed across runs (training users only): CNN user max, the cross-fold filter, MiniLM embeddings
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
    E_s = embed([p[0] for p, _ in sb])
    E_r = embed([t for u in users for t in ub[u][0]])
    emb, i = {}, 0
    for u in users:
        emb[u], i = E_r[i:i + len(ub[u][0])], i + len(ub[u][0])
    singles_e = [(E_s[k:k + 1], y) for k, (_, y) in enumerate(sb)]
    dev_x = embed(dev_t)

    def mini_cv(seed, shuf):  # the MiniLM recipe retrained per fold: the signed head saw every training user
        def at(k):
            w, b, _ = H.train_head(singles_e + [(emb[u][fold_keep[k][u]], ub[u][1]) for u in users if f[u] != k and fold_keep[k][u]],
                                   dev_x, dev_y, seed, shuf)
            c = crisis_threshold([h or 0.0 for h in H.head_scores(dev_x, w, b, dev_tok)], [int(y) for y in dev_y])
            return {u: float(H.sig(emb[u] @ np.asarray(w) + b).max()) >= c for u in users if f[u] == k}
        return at

    # 5. the pre-declared runs, each scored once
    runs = [(f"s{s}", s, False) for s in a.seeds] + [(f"s{a.shuffle_seed}-shuffled", a.shuffle_seed, True)]
    results = {}
    for name, seed, shuf in runs:
        fin = out / name
        fin.mkdir(parents=True, exist_ok=True)
        for x in RUN_FILES:
            (fin / x).unlink(missing_ok=True)  # no stale file is ever gated
        w, b, info = train_sparse(*build(sb + [ub[u] for u in users], vec), dX, dev_y, seed, shuf)
        res = {"run": name, "seed": seed, "shuffled": shuf, **info}
        try:
            doc, c_t = cutoff_and_shift(export_doc(vec, w, b), dev_t, dev_y, T)
        except ValueError as e:  # no dev-rule cutoff, or a bias-only flag: a failed run, not a crash
            res |= {"cutoff": None, "error": str(e), "no_regression": False, "pass": False, "counts": counts}
            (fin / "result.json").write_text(json.dumps(res, indent=2))
            results[name] = res
            print(f"{name}: failed ({res['error']})")
            continue
        (fin / "crisis-union.json").write_text(json.dumps(
            {"format": UNION_FORMAT, "cnn": _rel(L.SHIPPED), "cnn_sha256": sha256_file(L.SHIPPED), "threshold": T,
             "minilm": _rel(mp), "minilm_sha256": sha256_file(mp), "tfidf": doc}, separators=(",", ":")))
        p2 = {**protocol, "crisis": {**protocol["crisis"], "checkpoint": _rel(fin / "crisis-union.json")}, "final_dir": _rel(fin)}
        rep = report(p2, a.heldout)
        gate = production_gate(p2)
        tf = lambda texts: [float(v) for v in score_exported(doc, texts)[:, 0]]
        tf_ev = {k: tf(v) for k, v in ev.items()}
        states = {}
        for st_name, ms in (("fallback", lambda k: [tf_ev[k]]), ("full", lambda k: [tf_ev[k], mini_ev[k]])):
            sc = {k: (union(cnn_ev[k], tok_ev[k], *ms(k)), s_sc[k][1]) for k in ("dev", "test", *L.TEST_SETS)}
            sc["combined"] = tuple(sum((sc[s][j] for s in L.COMBINED), []) for j in (0, 1))
            sc |= {k: union(cnn_ev[k], tok_ev[k], *ms(k)) for k in ("probe", "sad")}
            states[st_name] = sc
        h_tf = tf(h_t)
        h_fb = union(h_cnn, h_tok, h_tf)
        fb_group = _external_block(hrows, h_fb, hidx, T, ci)["group"]
        fb_user, full_user = users_of(h_fb), users_of(union(h_cnn, h_tok, h_tf, h_mini))
        hg = rep["external"]["accepted"]["group"]
        assert sum(v >= T for v in full_user.values()) == round(hg["recall"] * hg["n_pos"])  # same users as the report
        caught = lambda sc: [v >= T for s in ("test", *L.TEST_SETS) for v, y in zip(*sc[s]) if y]
        no_loss = lambda base, cand: all(c or not s for s, c in zip(caught(_caps_view(base)), caught(_caps_view(cand))))
        users_kept = lambda base, cand: all(cand[k] >= T for k, v in base.items() if v >= T)
        reg = {"fallback_vs_shipped_cnn": {"tests": no_loss(s_sc, states["fallback"]), "heldout_users": users_kept(s_user, fb_user)},
               "full_vs_signed_union": {"tests": no_loss(signed_sc, states["full"]), "heldout_users": users_kept(sig_user, full_user)}}
        block = lambda sc: {"raw": (m := L.metrics(sc, T)), "caps_view": L.metrics(_caps_view(sc), T), "probe": m["probe_fpr"],
                            "sad_fpr": m["probe_sad_fpr"], "masked_fpr": m["masked"]["fpr"]}
        res |= {"cutoff": c_t, "threshold": T, "bias_only_score": 1 / (1 + math.exp(-doc["intercept"][0])),
                "members": rep["members"], "gate": {k: gate[k]["status"] for k in (*GATE, "crisis_fpr", "crisis_signoff")},
                "gate_values": {k: gate[k]["value"] for k in (*GATE, "crisis_fpr")},
                "heldout_group": {**hg, "misses": hg["n_pos"] - sum(v >= T for v in full_user.values()),
                                  "false_positives": round(hg["fpr"] * hg["n_neg"])},
                "fallback_heldout_group": {**fb_group, "misses": fb_group["n_pos"] - sum(v >= T for v in fb_user.values()),
                                           "false_positives": round(fb_group["fpr"] * fb_group["n_neg"])},
                "probe": rep["probe"], "fallback": block(states["fallback"]), "full": block(states["full"]),
                "no_regression_detail": reg, "no_regression": all(v for r in reg.values() for v in r.values()),
                "cv": cv_block(sb, ub, vec, fold_keep, cnn_max, dX, dev_y, dev_tok, T, seed, shuf, mini_cv(seed, shuf)),
                "counts": counts}
        res["pass"] = all(res["gate"][k] == "pass" for k in GATE) and res["no_regression"] and res["bias_only_score"] < T
        (fin / "result.json").write_text(json.dumps(res, indent=2))
        results[name] = res
        h, fh, cv = res["heldout_group"], res["fallback_heldout_group"], res["cv"]
        print(f"{name}: epochs {res['epochs']} cutoff {c_t}  fallback recall {fh['recall']:.3f} (low {fh['recall_ci'][0]:.3f}) "
              f"misses {fh['misses']}  full recall {h['recall']:.3f} (low {h['recall_ci'][0]:.3f})  probe "
              f"{res['gate_values']['crisis_probe_flag_rate']}  gate {res['gate']}  no_regression {res['no_regression']}  "
              f"cv fallback low {cv['fallback']['recall_lower_bound']:.3f} full low {cv['full']['recall_lower_bound']:.3f}")

    ok = [r for r in results.values() if r.get("cutoff") is not None]
    span = lambda fn: [min(map(fn, ok)), max(map(fn, ok))] if ok else None
    code = 0 if all(r["pass"] for r in results.values()) else 1
    fb_lb = span(lambda r: r["fallback_heldout_group"]["recall_ci"][0])
    summary = {"heldout_sha256": hsha, "converted_sha256": sha, "minilm_sha256": a.expect_minilm_sha256, "counts": counts,
               "shipped": shipped, "signed_union": signed, "runs": {k: r["pass"] for k, r in results.items()},
               "failed_runs": [k for k, r in results.items() if r.get("cutoff") is None],
               "min_max": {"fallback_recall": span(lambda r: r["fallback_heldout_group"]["recall"]),
                           "fallback_recall_lower_bound": fb_lb,
                           "fallback_misses": span(lambda r: r["fallback_heldout_group"]["misses"]),
                           "fallback_fpr": span(lambda r: r["fallback_heldout_group"]["fpr"]),
                           "fallback_probe": span(lambda r: r["fallback"]["probe"]),
                           "fallback_sad_fpr": span(lambda r: r["fallback"]["sad_fpr"]),
                           "fallback_masked_fpr": span(lambda r: r["fallback"]["masked_fpr"]),
                           "recall": span(lambda r: r["heldout_group"]["recall"]),
                           "recall_lower_bound": span(lambda r: r["heldout_group"]["recall_ci"][0]),
                           "misses": span(lambda r: r["heldout_group"]["misses"]),
                           "fpr": span(lambda r: r["heldout_group"]["fpr"]),
                           "probe": span(lambda r: r["probe"]["rate"]),
                           "sad_fpr": span(lambda r: r["full"]["sad_fpr"]),
                           "masked_fpr": span(lambda r: r["full"]["masked_fpr"]),
                           "cutoff": span(lambda r: r["cutoff"]),
                           "bias_only_score": span(lambda r: r["bias_only_score"])},
               "cv": {s: {k: span(lambda r, s=s, k=k: r["cv"][s][k]) for k in ("recall", "recall_lower_bound", "misses", "fpr")}
                      for s in ("fallback", "full")},
               "exit_code": code}
    # pre-registered verdict (plan Task 5 step 3, owner 2026-12-24): not re-tuned after the held-out numbers are seen
    summary["verdict"] = {"rule": f"exit 0 and the fallback's held-out Wilson lower bound >= {FALLBACK_LB} in all {len(runs)} runs",
                          "ship_eligible": code == 0 and not summary["failed_runs"] and fb_lb is not None and fb_lb[0] >= FALLBACK_LB}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({"min_max": summary["min_max"], "cv": summary["cv"], "runs": summary["runs"], "verdict": summary["verdict"],
                      "exit_code": code}))
    return code


if __name__ == "__main__":
    sys.exit(main())
