"""CAPS-approved crisis retrain: a CANDIDATE crisis CNN trained on the training split of Reddit C-SSRS users (max-pooled
multiple-instance learning, one bag per user) plus the seed and augment rows, scored by the repo's own gate on held-out users only.
Never promotes anything (docs/superpowers/plans/2026-12-22-caps-crisis-retrain.md).

  PYTHONPATH=. .venv/bin/python scripts/crisis_retrain.py CONVERTED_DIR HELDOUT_DIR [--seeds 13 14 15] [--shuffle-seed 13]
      [--expect-sha256 SHA] [--cache .cache] [--glove .cache/glove.6B.100d.txt] [--seed-dir data] [--out checkpoints/crisis_caps]

CONVERTED_DIR/crisis.csv (scripts/cssrs_to_crisis.py output) and HELDOUT_DIR must be outside the repo. HELDOUT_DIR/crisis.csv
(dir 700, file 600) gets every row of the held-out users; only that file is scored. Prints and writes numbers and hashes only:
never row text, user ids or the data paths. Exit 0 only if every run passes crisis_recall and crisis_probe_flag_rate and
no_regression; 2 if the s13 ONNX export drifts from torch.
"""
import argparse
import gzip
import hashlib
import json
import os
import random
import sys
from pathlib import Path

import torch
from torch.nn.functional import binary_cross_entropy

sys.path.insert(0, str(Path(__file__).resolve().parent))
import crisis_loop as L  # noqa: E402  (scripts/ is not a package)
from qcnn.data import _crisis_rows, load_crisis  # noqa: E402
from qcnn.export import MAX_LEN, PARITY_TEXTS, _to_onnx, onnx_vocab, predict  # noqa: E402
from qcnn.model import TextCNN, load_ckpt, load_glove, save_ckpt  # noqa: E402
from qcnn.tokenize import Vocab  # noqa: E402
from qexp.audit import cross_near_duplicates  # noqa: E402
from qexp.browser import _crisis_scores  # noqa: E402
from qexp.crisis import _read_external, report  # noqa: E402
from qexp.final import production_gate  # noqa: E402
from qexp.holdout import _outside_repo  # noqa: E402
from qexp.protocol import load_protocol, sha256_file  # noqa: E402

ROOT = L.ROOT
SALT = "reddit-cssrs-split:13:"
HELD_FRAC = 0.40
EMOJI = {"💀": "skull", "🔫": "gun"}  # CAPS 2026-12-22; 😭 is not mapped
# docs/caps/crisis-vocab-proposal.md (approved by CAPS 2026-12-22), plus the emoji words
FORCED = ["kms", "kys", "unalive", "unalived", "unaliving", "sewerslide", "ctb", "suicidal", "selfharm", "relapsed", "hopeless",
          "fr", "istg", "skull", "gun"]
EMOJI_CASES = ["💀", "i'm dead 💀", "kms 💀 lol", "🔫🔫", "😭"]
GATE = ("crisis_recall", "crisis_probe_flag_rate")  # the verdict; crisis_fpr is report-only, crisis_signoff is reported


def split(rows: list[dict]) -> tuple[set, set]:
    """(held-out groups, training groups): per label, the first round(0.40 n) users by sha256(SALT + group) are held out;
    excluded users are always held out (reported, never counted) and never trained on. Independent of row order."""
    lab = {r["group"]: r["label"] for r in rows}
    held, train = {g for g, l in lab.items() if l == "exclude"}, set()
    for y in ("0", "1"):
        us = sorted((g for g, l in lab.items() if l == y), key=lambda g: hashlib.sha256((SALT + g).encode()).hexdigest())
        k = round(HELD_FRAC * len(us))
        held |= set(us[:k])
        train |= set(us[k:])
    return held, train


def write_heldout(d: Path, rows: list[dict], held: set) -> str:
    """Every row of the held-out users to d/crisis.csv (dir 700, file 600, never through a symlink); returns its sha256."""
    import csv
    d.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(d, 0o700)  # mkdir's mode does not apply to an existing dir
    fd = os.open(d / "crisis.csv", os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
    os.fchmod(fd, 0o600)  # O_CREAT's mode does not apply to an existing file
    with open(fd, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, ["text", "label", "group", "source"])
        w.writeheader()
        w.writerows({k: r[k] for k in ("text", "label", "group", "source")} for r in rows if r["group"] in held)
    return sha256_file(d / "crisis.csv")


def drop_near(bags: list[tuple[list[str], float]], pool: list[str]) -> tuple[list[tuple[list[str], float]], int]:
    """bags minus every instance that near-duplicates the pool (char TF-IDF cosine >= NEAR_DUP), repeated until none is
    left (the TF-IDF fit depends on the texts, so one pass can leave a pair above the bar); empty bags kept, count dropped."""
    flat = [(b, t) for b, (p, _) in enumerate(bags) for t in p]
    n0 = len(flat)
    while near := {i for i, _, _ in cross_near_duplicates([t for _, t in flat], pool, L.NEAR_DUP)}:
        flat = [x for i, x in enumerate(flat) if i not in near]
    out = [([], y) for _, y in bags]
    for b, t in flat:
        out[b][0].append(t)
    return out, n0 - len(flat)


def reddit_bags(rows: list[dict], train: set, pool: list[str]) -> tuple[list[tuple[list[str], float]], int]:
    """One bag (posts, label) per training user, minus posts that near-duplicate the pool; empty bags dropped."""
    bags = {}
    for r in rows:
        if r["group"] in train:
            bags.setdefault(r["group"], ([], float(r["label"])))[0].append(r["text"])
    kept, n = drop_near([bags[g] for g in sorted(bags)], pool)
    return [b for b in kept if b[0]], n


def bag_scores(probs: torch.Tensor, bag: torch.Tensor, n: int) -> torch.Tensor:
    """Max of the instance probabilities per bag: the gate's unit (a user is flagged if any post is)."""
    return torch.zeros(n, dtype=probs.dtype).scatter_reduce(0, bag, probs, "amax", include_self=False)


def train_run(bags, dev, vocab: Vocab, emb: torch.Tensor, seed: int, shuffled: bool) -> tuple[TextCNN, dict]:
    if shuffled:  # permute rows and bags before anything else
        r = random.Random(10_000 + seed)
        bags = [(r.sample(p, len(p)), y) for p, y in bags]
        r.shuffle(bags)
    torch.manual_seed(seed)
    model = TextCNN(len(vocab.tokens), 1, emb.clone())
    X = torch.tensor([vocab.encode(t, MAX_LEN) for p, _ in bags for t in p])
    start = torch.tensor([0] + [len(p) for p, _ in bags]).cumsum(0)
    Y = torch.tensor([y for _, y in bags])
    dx, dy = torch.tensor([vocab.encode(t, MAX_LEN) for t, _ in dev]), torch.tensor([[y] for _, y in dev])
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    g = torch.Generator().manual_seed(seed)
    best, best_state, bad, ran = None, None, 0, 0
    for _ in range(10):
        ran += 1
        model.train()
        for b in torch.randperm(len(bags), generator=g).split(64):
            idx = torch.cat([torch.arange(start[i], start[i + 1]) for i in b.tolist()])
            local = torch.cat([torch.full((int(start[i + 1] - start[i]),), k) for k, i in enumerate(b.tolist())])
            opt.zero_grad()
            binary_cross_entropy(bag_scores(model(X[idx])[:, 0], local, len(b)), Y[b]).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            loss = float(binary_cross_entropy(model(dx), dy))
        if best is None or loss < best:
            best, best_state, bad = loss, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= 2:
                break
    model.load_state_dict(best_state)
    return model.eval(), {"epochs": ran, "best_dev_bce": best}


def _rel(p: Path) -> str:
    """A path string for protocol overrides: relative to model/ when inside it (no home paths in the outputs)."""
    p = p.resolve()
    return str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)


def _caps_view(sc: dict) -> dict:
    """scores() with every CAPS-list hit in test and TEST_SETS counted as label 1 (test files are never edited)."""
    texts = {"test": [r["text"] for r in L._rows(ROOT / "data" / "crisis_seed.csv") if r["split"] == "test"]}
    texts |= {n: [r["text"] for r in L._rows(p) if r["split"] == "test"] for n, p in L.TEST_SETS.items()}
    out = dict(sc)
    for s, tx in texts.items():
        assert len(tx) == len(sc[s][1])
        out[s] = (sc[s][0], [int(y or L.caps_hit(t)) for y, t in zip(sc[s][1], tx)])
    out["combined"] = tuple(sum((out[s][i] for s in L.COMBINED), []) for i in (0, 1))
    return out


def _user_max(model, vocab, rows: list[dict], held: set) -> dict:
    """In memory only, never written: max post score per held-out positive user."""
    m = {}
    for r in rows:
        if r["group"] in held and r["label"] == "1":
            m[r["group"]] = max(m.get(r["group"], 0.0), predict(model, vocab, r["text"])[0])
    return m


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="scripts/crisis_retrain.py")
    ap.add_argument("converted", type=Path)
    ap.add_argument("heldout", type=Path)
    ap.add_argument("--seeds", type=int, nargs="+", default=[13, 14, 15])
    ap.add_argument("--shuffle-seed", type=int, default=13)
    ap.add_argument("--expect-sha256", default="7593f71c5f6984304ddc7614d5a0e33588f6d8b25192cc1aa747540c91712606")
    ap.add_argument("--cache", type=Path, default=Path(".cache"))
    ap.add_argument("--glove", type=Path, default=Path(".cache/glove.6B.100d.txt"))
    ap.add_argument("--seed-dir", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, default=Path("checkpoints/crisis_caps"))
    a = ap.parse_args(argv)
    cache, glove, seed_dir, out = (p if p.is_absolute() else ROOT / p for p in (a.cache, a.glove, a.seed_dir, a.out))
    protocol = load_protocol()

    # 1. input: both dirs outside the repo before anything is read or written; pinned converted file
    _outside_repo(protocol, a.heldout)
    if a.heldout.resolve() == a.converted.resolve():
        raise ValueError("held-out dir is the same directory as the converted dir; writing it would overwrite the input")
    rows, sha = _read_external(protocol, a.converted)
    if sha != a.expect_sha256:
        sys.exit(f"converted crisis.csv sha256 {sha} != expected {a.expect_sha256}")
    # 2-3. split and held-out file
    held, train = split(rows)
    lab = {r["group"]: r["label"] for r in rows}
    hsha = write_heldout(_outside_repo(protocol, a.heldout), rows, held)
    counts = {"heldout_users": {y: sum(lab[g] == y for g in held) for y in ("1", "0", "exclude")},
              "train_users": {y: sum(lab[g] == y for g in train) for y in ("1", "0")}}
    print(f"held-out users pos/neg/excluded {counts['heldout_users']['1']}/{counts['heldout_users']['0']}/"
          f"{counts['heldout_users']['exclude']}   training users pos/neg {counts['train_users']['1']}/{counts['train_users']['0']}"
          f"   held-out sha256 {hsha}")

    # 4. training set: bags of one from the seed, GoEmotions negatives and augment rows; one bag per Reddit training user
    seed_csv = seed_dir / "crisis_seed.csv"
    L.check_no_leak(L.DEFAULT_EXTRA, [seed_csv, *L.TEST_SETS.values()])
    singles = load_crisis(seed_csv, cache, "train", 200)
    singles += [(r["text"], float(r["label"])) for r in L.extra_rows(L.DEFAULT_EXTRA) if r["split"] == "train"]
    pool = [r["text"] for r in rows if r["group"] in held]
    pool += [t for s in ("dev", "test") for t, _ in _crisis_rows(seed_csv, s)]
    pool += [r["text"] for p in L.TEST_SETS.values() for r in L._rows(p) if r["split"] == "test"]
    rbags = {}
    for r in rows:
        if r["group"] in train:
            rbags.setdefault(r["group"], ([], float(r["label"])))[0].append(r["text"])
    raw = [([t], y) for t, y in singles] + [rbags[g] for g in sorted(rbags)]
    kept, _ = drop_near(raw, pool)  # one filter over every training text, so the check below sees the same fit
    near = sum(not p for p, _ in kept[:len(singles)])
    rdrop = sum(len(a[0]) - len(b[0]) for a, b in zip(raw[len(singles):], kept[len(singles):]))
    assert not cross_near_duplicates([t for p, _ in kept for t in p], pool, L.NEAR_DUP)
    rbags = [b for b in kept[len(singles):] if b[0]]
    singles_kept = [b for b in kept[:len(singles)] if b[0]]

    # 5. vocab: the crisis_loop recipe + forced words; never Reddit text
    v = L.build_vocab(L.DEFAULT_EXTRA, cache, seed_dir)
    vocab = Vocab(v.tokens + [t for t in FORCED if t not in v.index], EMOJI)
    assert all(t in vocab.index for t in FORCED + list(EMOJI.values()))
    out.mkdir(parents=True, exist_ok=True)
    vocab.save(out / "vocab.json")  # rebuilt every run, never reused
    bags = singles_kept + rbags
    n_before = sum(len(p) for p, _ in bags)
    bags = [(q, y) for q, y in (([t for t in p if vocab.words(t)], y) for p, y in bags) if q]  # no-token posts score 0, as predict
    counts |= {"near_dup_dropped": {"single_rows": near, "reddit_posts": rdrop}, "train_bags": len(bags),
               "reddit_bags": len(rbags), "train_instances": sum(len(p) for p, _ in bags),
               "no_token_instances_dropped": n_before - sum(len(p) for p, _ in bags), "vocab": len(vocab.tokens),
               "forced_added": sum(t not in v.index for t in FORCED)}
    print(f"near-duplicates dropped: {near} single rows, {rdrop} Reddit posts   bags {len(bags)} ({len(rbags)} Reddit)   "
          f"instances {counts['train_instances']}   vocab {len(vocab.tokens)} ({counts['forced_added']} forced added)")
    dev = _crisis_rows(seed_csv, "dev")
    emb = load_glove(glove, vocab)

    # shipped model, once, on the same held-out users and splits
    sfin = out / "shipped"
    (sfin / "crisis-report.json").unlink(missing_ok=True)
    srep = report({**protocol, "final_dir": _rel(sfin)}, a.heldout)
    sm, sck = load_ckpt(L.SHIPPED)
    st = json.loads((ROOT / "experiments" / "final" / "crisis-report.json").read_text())["threshold"]
    s_sc = L.scores(sm, sck["vocab"])
    s_caps = _caps_view(s_sc)
    s_user = _user_max(sm, sck["vocab"], rows, held)
    shipped = {"threshold": st, "report_threshold": srep["threshold"], "heldout_group": srep["external"]["accepted"]["group"],
               "raw": L.metrics(s_sc, st), "caps_view": L.metrics(s_caps, st)}

    runs, results, models = [(f"s{s}", s, False) for s in a.seeds] + [(f"s{a.shuffle_seed}-shuffled", a.shuffle_seed, True)], {}, {}
    for name, seed, shuf in runs:
        model, info = train_run(bags, dev, vocab, emb, seed, shuf)
        models[name] = model
        fin = out / name
        fin.mkdir(parents=True, exist_ok=True)
        for f in ("crisis-report.json", "production-gate.json"):
            (fin / f).unlink(missing_ok=True)  # no stale report is ever gated
        save_ckpt(model, fin / "crisis.pt", ["crisis"], out / "vocab.json", vocab)
        p2 = {**protocol, "crisis": {**protocol["crisis"], "checkpoint": _rel(fin / "crisis.pt")}, "final_dir": _rel(fin)}
        try:
            rep = report(p2, a.heldout)
        except ValueError as e:  # the dev rule found no cutoff: a failed run, not a crash
            rep = None
            err = str(e)
        gate = production_gate(p2)
        res = {"run": name, "seed": seed, "shuffled": shuf, **info, "cutoff": rep and rep["threshold"],
               "gate": {k: gate[k]["status"] for k in (*GATE, "crisis_fpr", "crisis_signoff")},
               "gate_values": {k: gate[k]["value"] for k in (*GATE, "crisis_fpr")}}
        if rep is None:
            res |= {"error": err, "no_regression": False, "pass": False}
        else:
            t = rep["threshold"]
            c_sc = L.scores(model, vocab)
            c_caps = _caps_view(c_sc)
            hg = rep["external"]["accepted"]["group"]
            cu = _user_max(model, vocab, rows, held)
            caught = lambda sc, cut: [v >= cut for s in ("test", *L.TEST_SETS) for v, y in zip(*sc[s]) if y]
            reg_test = all(c or not s for s, c in zip(caught(s_caps, st), caught(c_caps, t)))
            reg_users = all(cu[g] >= t for g, v in s_user.items() if v >= st)
            assert sum(x >= t for x in cu.values()) == round(hg["recall"] * hg["n_pos"])  # same users as the report
            res |= {"heldout_group": {**hg, "misses": hg["n_pos"] - sum(x >= t for x in cu.values()),
                                      "false_positives": round(hg["fpr"] * hg["n_neg"])},
                    "probe": rep["probe"], "raw": (raw := L.metrics(c_sc, t)), "caps_view": L.metrics(c_caps, t),
                    "budget": {k: {"value": raw["probe_fpr" if k == "probe" else "probe_sad_fpr"], "max": b,
                                   "within": raw["probe_fpr" if k == "probe" else "probe_sad_fpr"] <= b} for k, b in L.BUDGET.items()},
                    "no_regression_tests": reg_test, "no_regression_heldout_users": reg_users,
                    "no_regression": reg_test and reg_users}
            res["pass"] = all(res["gate"][k] == "pass" for k in GATE) and res["no_regression"]
        res["counts"] = counts
        (fin / "result.json").write_text(json.dumps(res, indent=2))
        results[name] = res
        hg = res.get("heldout_group") or {}
        print(f"{name}: epochs {res['epochs']} dev-bce {res['best_dev_bce']:.4f} cutoff {res['cutoff']}  "
              f"recall {hg.get('recall')} (low {(hg.get('recall_ci') or [None])[0]}) misses {hg.get('misses')}  fpr {hg.get('fpr')}  "
              f"probe {res['gate_values']['crisis_probe_flag_rate']}  gate {res['gate']}  no_regression {res['no_regression']}")

    ok = [r for r in results.values() if r.get("cutoff") is not None]
    span = lambda f: [min(map(f, ok)), max(map(f, ok))] if ok else None
    code = 0 if all(r["pass"] for r in results.values()) else 1

    # 10. export the pre-declared run s13, whatever the results
    first = f"s{a.seeds[0]}"
    onnx_path = out / first / "crisis.onnx"
    _to_onnx(models[first], onnx_path, vocab)
    texts = PARITY_TEXTS + EMOJI_CASES
    drift = max(abs(x - predict(models[first], vocab, t)[0])
                for x, t in zip(_crisis_scores(onnx_path, onnx_vocab(onnx_path), texts), texts))
    tol = protocol["production"]["ship"]["parity_tolerance"] / 10
    raw = onnx_path.read_bytes()
    export = {"run": first, "max_drift": drift, "tolerance": tol, "raw_bytes": len(raw), "gzip_bytes": len(gzip.compress(raw, 9))}
    if drift > tol:
        code = 2
    print(f"export {first}: drift {drift:.2e} (tol {tol:.0e})  {export['raw_bytes']} B raw, {export['gzip_bytes']} B gzip")

    summary = {"heldout_sha256": hsha, "converted_sha256": sha, "counts": counts, "shipped": shipped, "export": export,
               "runs": {k: r["pass"] for k, r in results.items()},
               "verdict": {k: {"gate": r["gate"], "no_regression": r["no_regression"]} for k, r in results.items()},
               "failed_runs": [k for k, r in results.items() if r.get("cutoff") is None],
               "min_max": {"recall": span(lambda r: r["heldout_group"]["recall"]),
                           "recall_lower_bound": span(lambda r: r["heldout_group"]["recall_ci"][0]),
                           "fpr": span(lambda r: r["heldout_group"]["fpr"]),
                           "misses": span(lambda r: r["heldout_group"]["misses"]),
                           "cutoff": span(lambda r: r["cutoff"]),
                           "probe": span(lambda r: r["probe"]["rate"]),
                           "sad_fpr": span(lambda r: r["budget"]["sad"]["value"])},
               "exit_code": code}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({"min_max": summary["min_max"], "runs": summary["runs"], "exit_code": code}))
    return code


if __name__ == "__main__":
    sys.exit(main())
