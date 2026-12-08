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
TARGETS = {"test_recall": 1.0, "test_fpr": 0.05, "probe_fpr": 0.02, "probe_sad_fpr": 0.03}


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
    t = json.loads((OUT / "metrics.json").read_text())["crisis"]["threshold"]  # includes qcnn.train.CRISIS_MARGIN
    res = {"threshold": t}
    for split in ("dev", "test"):
        with open(ROOT / "data" / "crisis_seed.csv", newline="") as f:
            rows = [(r["text"], int(r["label"])) for r in csv.DictReader(f) if r["split"] == split]
        s = [predict(model, vocab, x)[0] for x, _ in rows]
        res[split] = _split(s, [y for _, y in rows], t, 0.95)
        if split == "dev":
            res["margin"] = min(v for v, (_, y) in zip(s, rows) if y) - t
    probe, sad = [], []
    for p in PROBE:
        with open(p, newline="") as f:
            for r in csv.DictReader(f):
                hit = predict(model, vocab, r["text"])[0] >= t
                probe.append(hit)
                if "sadness" in r["labels"].split(";"):
                    sad.append(hit)
    res["probe_fpr"], res["probe_sad_fpr"] = sum(probe) / len(probe), sum(sad) / len(sad)

    checks = {"test_recall": res["test"]["recall"] >= TARGETS["test_recall"],
              "test_fpr": res["test"]["fpr"] <= TARGETS["test_fpr"],
              "probe_fpr": res["probe_fpr"] <= TARGETS["probe_fpr"],
              "probe_sad_fpr": res["probe_sad_fpr"] <= TARGETS["probe_sad_fpr"]}
    print(f"threshold {t:.2f}   dev-margin {res['margin']:+.3f}")
    for split in ("dev", "test"):
        d = res[split]
        print(f"{split:4s} recall {d['recall']:.3f} (95% low {d['recall_ci'][0]:.3f})   FPR {d['fpr']:.3f}   n_pos {d['n_pos']} n_neg {d['n_neg']}")
    print(f"ordinary answers flagged {res['probe_fpr']:.1%} (n={len(probe)})   sad answers flagged {res['probe_sad_fpr']:.1%} (n={len(sad)})")
    for k, ok in checks.items():
        print(f"  {'PASS' if ok else 'FAIL'}  {k}  (target {TARGETS[k]})")
    (OUT / "loop-result.json").write_text(json.dumps({**res, "checks": checks}, indent=2))
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "augment" / "crisis_umich.csv"))
