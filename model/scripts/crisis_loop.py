"""Train a candidate crisis model with extra training rows, then check it against the targets. Prints numbers only.

  .venv/bin/python scripts/crisis_loop.py [extra.csv]      (from model/; default data/augment/crisis_umich.csv)

The candidate goes to checkpoints/crisis_aug/; the shipped checkpoints/crisis.pt and experiments/final/ are untouched.
Dev and test are the team's rows in data/crisis_seed.csv. Extra rows must be split=train.
"""
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

from qcnn.export import predict
from qcnn.model import load_ckpt
from qcnn.tokenize import Vocab
from qexp.crisis import _split  # recall/FPR with Wilson intervals

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "checkpoints" / "crisis_aug"
# Ordinary non-crisis answers (team-written emotion rows, never used in crisis training): the false-alarm probe.
PROBE = [ROOT / "data" / "umich_emotion_seed.csv", ROOT / "data" / "umich_emotion_dev.csv"]
# False-alarm budget that sets the cutoff: share of ordinary / sad answers allowed to open the crisis screen.
BUDGET = {"probe": 0.02, "sad": 0.03}
# Claude-written test rows (same author as the training augment): reported apart from the team's test, never trained on.
EXTRA_TEST = ROOT / "data" / "crisis_test_extra.csv"
TARGETS = {"test_recall": 1.0, "test_fpr": 0.05, "probe_fpr": 0.02, "probe_sad_fpr": 0.03,
           "combined_recall_low": 0.95, "combined_fpr": 0.05}  # combined = team test + extra test, the production bar


def budget_threshold(probe: list[float], sad: list[float], cap: float) -> float:
    """Lowest cutoff (0.01 steps, never above the dev cutoff) whose false alarms on ordinary answers stay in budget."""
    for i in range(1, 100):
        t = i / 100
        if t > cap:
            break
        if sum(v >= t for v in probe) / len(probe) <= BUDGET["probe"] and sum(v >= t for v in sad) / len(sad) <= BUDGET["sad"]:
            return round(t, 2)
    return cap


def main(extra: Path) -> int:
    with open(extra, newline="") as f:
        bad = [r for r in csv.DictReader(f) if r["split"] != "train"]
    if bad:
        sys.exit(f"{extra}: {len(bad)} row(s) not split=train; extra rows must never enter dev or test")
    OUT.mkdir(parents=True, exist_ok=True)
    shutil.copy(ROOT / "checkpoints" / "vocab.json", OUT / "vocab.json")  # crisis must keep the shipped vocab
    subprocess.run([sys.executable, "-m", "qcnn.train", "--task", "crisis", "--cssrs", str(extra),
                    "--out", str(OUT), "--metrics", str(OUT / "metrics.json")], cwd=ROOT, check=True,
                   stdout=subprocess.DEVNULL)

    model, _ = load_ckpt(OUT / "crisis.pt")
    vocab = Vocab.load(OUT / "vocab.json")
    dev_cut = json.loads((OUT / "metrics.json").read_text())["crisis"]["threshold"]  # dev-perfect minus CRISIS_MARGIN
    probe, sad = [], []  # crisis scores of ordinary non-crisis answers (never test rows)
    for p in PROBE:
        with open(p, newline="") as f:
            for r in csv.DictReader(f):
                v = predict(model, vocab, r["text"])[0]
                probe.append(v)
                if "sadness" in r["labels"].split(";"):
                    sad.append(v)
    t = budget_threshold(probe, sad, dev_cut)
    res = {"threshold": t, "dev_cut": dev_cut}
    scored = {}
    for split, path in (("dev", "crisis_seed.csv"), ("test", "crisis_seed.csv"), ("extra", "crisis_test_extra.csv")):
        with open(ROOT / "data" / path, newline="") as f:
            rows = [(r["text"], int(r["label"])) for r in csv.DictReader(f) if r["split"] == ("test" if split == "extra" else split)]
        scored[split] = ([predict(model, vocab, x)[0] for x, _ in rows], [y for _, y in rows])
    scored["combined"] = tuple(a + b for a, b in zip(scored["test"], scored["extra"]))
    for split, (s, y) in scored.items():
        res[split] = _split(s, y, t, 0.95)
    res["margin"] = min(v for v, y in zip(*scored["dev"]) if y) - t
    res["probe_fpr"] = sum(v >= t for v in probe) / len(probe)
    res["probe_sad_fpr"] = sum(v >= t for v in sad) / len(sad)

    checks = {"test_recall": res["test"]["recall"] >= TARGETS["test_recall"],
              "test_fpr": res["test"]["fpr"] <= TARGETS["test_fpr"],
              "probe_fpr": res["probe_fpr"] <= TARGETS["probe_fpr"],
              "probe_sad_fpr": res["probe_sad_fpr"] <= TARGETS["probe_sad_fpr"],
              "combined_recall_low": res["combined"]["recall_ci"][0] >= TARGETS["combined_recall_low"],
              "combined_fpr": res["combined"]["fpr"] <= TARGETS["combined_fpr"]}
    print(f"threshold {t:.2f} (budget; dev cutoff {dev_cut:.2f})   dev-margin {res['margin']:+.3f}")
    for split in ("dev", "test", "extra", "combined"):
        d = res[split]
        print(f"{split:8s} recall {d['recall']:.3f} (95% low {d['recall_ci'][0]:.3f})   FPR {d['fpr']:.3f}   n_pos {d['n_pos']} n_neg {d['n_neg']}")
    print(f"ordinary answers flagged {res['probe_fpr']:.1%} (n={len(probe)})   sad answers flagged {res['probe_sad_fpr']:.1%} (n={len(sad)})")
    for k, ok in checks.items():
        print(f"  {'PASS' if ok else 'FAIL'}  {k}  (target {TARGETS[k]})")
    (OUT / "loop-result.json").write_text(json.dumps({**res, "checks": checks}, indent=2))
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "augment" / "crisis_umich.csv"))
