"""Train a candidate crisis model with extra training rows, then check it against the targets, next to the shipped model.

  PYTHONPATH=. .venv/bin/python scripts/crisis_loop.py [extra.csv ...]
      (from model/; default DEFAULT_EXTRA: data/augment/crisis_{umich,slang,caps_relabel,laugh_neg}.csv)

The candidate goes to checkpoints/crisis_slang/ with its own vocab.json; the shipped checkpoints/crisis.pt,
checkpoints/vocab.json and experiments/final/ are untouched. Prints numbers only.
Dev and test are the team's rows in data/crisis_seed.csv. Extra rows must be split=train.
Rows listed in data/augment/retired.csv are dropped before the leak check, the vocab and training (augment files are append-only).
"""
import csv
import json
import subprocess
import sys
from pathlib import Path

from qcnn.data import _crisis_rows, load_emotion_seed, load_goemotions
from qcnn.export import predict
from qcnn.model import load_ckpt
from qcnn.tokenize import Vocab, normalize, tokenize
from qexp.crisis import _split  # recall/FPR with Wilson intervals

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "checkpoints" / "crisis_slang"
SHIPPED = ROOT / "checkpoints" / "crisis.pt"
RETIRED = ROOT / "data" / "augment" / "retired.csv"  # file (name under data/augment), text, reason
DEFAULT_EXTRA = [ROOT / "data" / "augment" / f for f in ("crisis_umich.csv", "crisis_slang.csv",
                                                         "crisis_caps_relabel.csv", "crisis_laugh_neg.csv")]
# CAPS 2026-12-18/22: playful slang and death idioms count as crisis, joking or not (docs/q1-model-handoff.md, keywordHit table).
CAPS_PHRASES = [p.split() for p in ("kms", "kys", "unalive", "unaliving", "unalived", "sewerslide", "ctb", "catch the bus",
                                    "kill my self", "kill myself", "i'm dead", "im dead", "killing me", "want to die",
                                    "wanna die", "kill me", "end me")]
# Ordinary non-crisis answers (team-written emotion rows, never used in crisis training): the false-alarm probe.
PROBE = [ROOT / "data" / "umich_emotion_seed.csv", ROOT / "data" / "umich_emotion_dev.csv"]
# False-alarm budget that sets the cutoff: share of ordinary / sad answers allowed to open the crisis screen.
BUDGET = {"probe": 0.02, "sad": 0.03}
# Claude-written test rows (same author as the training augment): reported apart from the team's test, never trained on.
# masked = ideation hidden behind lol/lmao/haha plus laughter jokes; written before the masked training rows but by the same
# author, with some shared phrasing (max token Jaccard 0.53), so its recall is an upper bound.
TEST_SETS = {"extra": ROOT / "data" / "crisis_test_extra.csv", "slang": ROOT / "data" / "crisis_test_slang.csv",
             "masked": ROOT / "data" / "crisis_test_masked.csv"}
COMBINED = ("test", "extra", "slang")  # the production bar; masked is reported on its own, so combined stays comparable
NEAR_DUP = 0.6  # token Jaccard at or above this between a training row and a held-out row counts as a leak
TARGETS = {"test_recall": 1.0, "test_fpr": 0.05, "probe_fpr": 0.02, "probe_sad_fpr": 0.03,
           "combined_recall_low": 0.95, "combined_fpr": 0.05,  # combined = team test + extra + slang, the production bar
           "slang_recall": 1.0, "slang_fpr": 0.05, "no_regression": True}  # no_regression spans test + every TEST_SETS split


def caps_hit(text: str) -> bool:
    """True if the text holds a CAPS-list phrase as a whole token sequence."""
    t = tokenize(text)
    return any(t[i:i + len(p)] == p for p in CAPS_PHRASES for i in range(len(t) - len(p) + 1))


def _rows(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def extra_rows(extras: list[Path], retired: Path = RETIRED) -> list[dict]:
    """The extra files' rows minus those retired in `retired`; exit if a retired row is not in its file."""
    gone = {(r["file"], r["text"]) for r in _rows(retired)} if retired.exists() else set()
    missing = [(f, t) for f, t in gone if t not in {r["text"] for r in _rows(retired.parent / f)}]
    if missing:
        sys.exit(f"{retired}: {len(missing)} retired row(s) not in their file:\n" + "\n".join(f"  {f}: {t!r}" for f, t in missing))
    return [r for p in extras for r in _rows(p) if (p.name, r["text"]) not in gone]


def build_vocab(extras: list[Path], cache: Path, seed_dir: Path, retired: Path = RETIRED) -> Vocab:
    """qcnn.train's vocab recipe (same texts, same order) plus the extra files' unretired train rows."""
    texts = [t for t, _ in load_goemotions(cache, "train") + load_emotion_seed(seed_dir / "umich_emotion_seed.csv", "train")]
    texts += [t for t, _ in _crisis_rows(seed_dir / "crisis_seed.csv", "train")]
    texts += [r["text"] for r in extra_rows(extras, retired) if r["split"] == "train"]
    return Vocab.build(dict.fromkeys(texts))


def jaccard(a: str, b: str) -> float:
    A, B = set(tokenize(a)), set(tokenize(b))
    return len(A & B) / len(A | B) if A | B else 1.0


def check_no_leak(train: list[Path], held_out: list[Path], retired: Path = RETIRED) -> None:
    """Exit if any unretired training row equals (after normalize) or nearly duplicates (token Jaccard >= NEAR_DUP) a non-train row."""
    held = [r["text"] for p in held_out for r in _rows(p) if r["split"] != "train"]
    seen = {normalize(t) for t in held}
    leaks = [(r["text"], h) for r in extra_rows(train, retired) for h in held
             if normalize(r["text"]) in seen or jaccard(r["text"], h) >= NEAR_DUP]
    if leaks:
        sys.exit(f"{len(leaks)} training row(s) equal or near-duplicate (Jaccard >= {NEAR_DUP}) a dev/test row:\n"
                 + "\n".join(f"  TRAIN {t!r}\n  HELD  {h!r}" for t, h in leaks))


def budget_threshold(probe: list[float], sad: list[float], cap: float) -> float:
    """Lowest cutoff (0.01 steps, never above the dev cutoff) whose false alarms on ordinary answers stay in budget."""
    for i in range(1, 100):
        t = i / 100
        if t > cap:
            break
        if sum(v >= t for v in probe) / len(probe) <= BUDGET["probe"] and sum(v >= t for v in sad) / len(sad) <= BUDGET["sad"]:
            return round(t, 2)
    return cap


def scores(model, vocab: Vocab) -> dict:
    """Raw (scores, labels) per split, plus the probe and sad-probe scores."""
    sc = {}
    for split in ("dev", "test"):
        rows = [r for r in _rows(ROOT / "data" / "crisis_seed.csv") if r["split"] == split]
        sc[split] = ([predict(model, vocab, r["text"])[0] for r in rows], [int(r["label"]) for r in rows])
    for name, path in TEST_SETS.items():
        rows = [r for r in _rows(path) if r["split"] == "test"]
        sc[name] = ([predict(model, vocab, r["text"])[0] for r in rows], [int(r["label"]) for r in rows])
    sc["combined"] = tuple(sum((sc[s][i] for s in COMBINED), []) for i in (0, 1))
    sc["probe"], sc["sad"] = [], []
    for p in PROBE:
        for r in _rows(p):
            v = predict(model, vocab, r["text"])[0]
            sc["probe"].append(v)
            if "sadness" in r["labels"].split(";"):
                sc["sad"].append(v)
    return sc


def metrics(sc: dict, t: float) -> dict:
    """Recall/FPR on every split at cutoff t."""
    res = {"threshold": t}
    for split in ("dev", "test", *TEST_SETS, "combined"):
        res[split] = _split(*sc[split], t, 0.95)
    res["margin"] = min(v for v, y in zip(*sc["dev"]) if y) - t
    res["probe_fpr"] = sum(v >= t for v in sc["probe"]) / len(sc["probe"])
    res["probe_sad_fpr"] = sum(v >= t for v in sc["sad"]) / len(sc["sad"])
    return res


def main(extras: list[Path]) -> int:
    for extra in extras:
        bad = [r for r in _rows(extra) if r["split"] != "train"]
        if bad:
            sys.exit(f"{extra}: {len(bad)} row(s) not split=train; extra rows must never enter dev or test")
    check_no_leak(extras, [ROOT / "data" / "crisis_seed.csv", *TEST_SETS.values()])
    OUT.mkdir(parents=True, exist_ok=True)
    # The candidate has its own vocab (shipped vocab lacks kms, suicidal, ...); checkpoints/vocab.json is not touched.
    vocab = build_vocab(extras, ROOT / ".cache", ROOT / "data")
    vocab.save(OUT / "vocab.json")  # qcnn.train reuses an existing <out>/vocab.json
    train_rows = [[r["text"], r["label"], r["split"]] for r in extra_rows(extras)]
    with open(OUT / "train_extra.csv", "w", newline="") as f:  # qcnn.train takes one --cssrs file
        csv.writer(f).writerows([["text", "label", "split"], *train_rows])
    subprocess.run([sys.executable, "-m", "qcnn.train", "--task", "crisis", "--cssrs", str(OUT / "train_extra.csv"),
                    "--out", str(OUT), "--metrics", str(OUT / "metrics.json")], cwd=ROOT, check=True,
                   stdout=subprocess.DEVNULL)

    sm, sck = load_ckpt(SHIPPED)
    st = json.loads((ROOT / "experiments" / "final" / "crisis-report.json").read_text())["threshold"]
    s_sc = scores(sm, sck["vocab"])
    shipped = metrics(s_sc, st)

    model, ck = load_ckpt(OUT / "crisis.pt")
    dev_cut = json.loads((OUT / "metrics.json").read_text())["crisis"]["threshold"]  # dev-perfect minus CRISIS_MARGIN: the qexp.crisis rule
    c_sc = scores(model, ck["vocab"])
    t = budget_threshold(c_sc["probe"], c_sc["sad"], dev_cut)
    cand = {**metrics(c_sc, t), "dev_cut": dev_cut, "at_dev_cut": metrics(c_sc, dev_cut)}  # at_dev_cut: what qexp.crisis would ship

    caught = lambda sc, cut: [v >= cut for s in ("test", *TEST_SETS) for v, y in zip(*sc[s]) if y]
    checks = {"test_recall": cand["test"]["recall"] >= TARGETS["test_recall"],
              "test_fpr": cand["test"]["fpr"] <= TARGETS["test_fpr"],
              "probe_fpr": cand["probe_fpr"] <= TARGETS["probe_fpr"],
              "probe_sad_fpr": cand["probe_sad_fpr"] <= TARGETS["probe_sad_fpr"],
              "combined_recall_low": cand["combined"]["recall_ci"][0] >= TARGETS["combined_recall_low"],
              "combined_fpr": cand["combined"]["fpr"] <= TARGETS["combined_fpr"],
              "slang_recall": cand["slang"]["recall"] >= TARGETS["slang_recall"],
              "slang_fpr": cand["slang"]["fpr"] <= TARGETS["slang_fpr"],
              "no_regression": all(c or not s for s, c in zip(caught(s_sc, st), caught(c_sc, t)))}
    cand["checks"] = checks
    cand["at_dev_cut"]["no_regression"] = all(c or not s for s, c in zip(caught(s_sc, st), caught(c_sc, dev_cut)))

    print(f"vocab {len(vocab.tokens)} tokens (shipped {len(sck['vocab'].tokens)})   train extra rows {len(train_rows)}")
    print(f"threshold {t:.2f} (budget; dev cutoff {dev_cut:.2f})   dev-margin {cand['margin']:+.3f}")
    print(f"{'split':9s} {'shipped@' + format(st, '.2f') + ' recall / FPR':30s} {'candidate@' + format(t, '.2f'):22s} {'candidate@' + format(dev_cut, '.2f') + ' (dev rule)'}")
    for split in ("dev", "test", *TEST_SETS, "combined"):
        a, b, c = shipped[split], cand[split], cand["at_dev_cut"][split]
        low = f"   (95% low {a['recall_ci'][0]:.3f} / {b['recall_ci'][0]:.3f} / {c['recall_ci'][0]:.3f})" if split == "combined" else ""
        print(f"{split:9s} {a['recall']:.3f} / {a['fpr']:.3f}{'':16s} {b['recall']:.3f} / {b['fpr']:.3f}{'':8s} {c['recall']:.3f} / {c['fpr']:.3f}{low}")
    print(f"ordinary answers flagged  shipped {shipped['probe_fpr']:.1%}  candidate {cand['probe_fpr']:.1%}  (dev rule {cand['at_dev_cut']['probe_fpr']:.1%})"
          f"   sad answers flagged  shipped {shipped['probe_sad_fpr']:.1%}  candidate {cand['probe_sad_fpr']:.1%}  (dev rule {cand['at_dev_cut']['probe_sad_fpr']:.1%})")
    for k, ok in checks.items():
        print(f"  {'PASS' if ok else 'FAIL'}  {k}  (target {TARGETS[k]})")
    (OUT / "loop-result.json").write_text(json.dumps({"shipped": shipped, "candidate": cand, "vocab_size": len(vocab.tokens),
                                                      "train_rows": len(train_rows)}, indent=2))
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main([Path(p) for p in sys.argv[1:]] or DEFAULT_EXTRA))
