"""The crisis classifier under its own protocol: threshold from dev positives (qcnn.train.crisis_threshold: highest all-positive cutoff minus a 0.10 margin),
recall and false-positive rate on dev and test with Wilson intervals."""
import argparse
import json
from pathlib import Path

from scipy.stats import norm

from qcnn.data import _crisis_rows
from qcnn.export import predict
from qcnn.model import load_ckpt
from qcnn.tokenize import Vocab
from qcnn.train import crisis_threshold
from qexp.protocol import load_protocol, resolve, sha256_file


def wilson(k: int, n: int, ci: float) -> tuple[float, float]:
    if n <= 0:
        raise ValueError("wilson interval needs n > 0")
    z = float(norm.ppf((1 + ci) / 2))
    p, z2 = k / n, z * z
    center = (p + z2 / (2 * n)) / (1 + z2 / n)
    half = z * ((p * (1 - p) / n + z2 / (4 * n * n)) ** 0.5) / (1 + z2 / n)
    return max(0.0, center - half), min(1.0, center + half)


def _split(scores, labels, t, ci) -> dict:
    pos = [s for s, y in zip(scores, labels) if y]
    neg = [s for s, y in zip(scores, labels) if not y]
    tp, fp = sum(s >= t for s in pos), sum(s >= t for s in neg)
    return {"n_pos": len(pos), "n_neg": len(neg), "recall": tp / len(pos), "recall_ci": list(wilson(tp, len(pos), ci)),
            "fpr": fp / len(neg) if neg else None, "fpr_ci": list(wilson(fp, len(neg), ci)) if neg else None}


def report(protocol: dict) -> dict:
    c, ci = protocol["crisis"], protocol["final"]["ci"]
    ck = resolve(protocol, c["checkpoint"])
    model, meta = load_ckpt(ck)
    vp = Path(meta["vocab_path"])
    vocab = Vocab.load(vp if vp.is_absolute() else resolve(protocol, str(vp)))
    seed = resolve(protocol, c["seed_csv"])
    out = {"checkpoint": str(ck), "checkpoint_sha256": sha256_file(ck),
           "negatives_note": "dev/test negatives are the seed's hand-written hard negatives only (qcnn/train.py takes no "
                             "GoEmotions negatives for dev/test), so FPR says nothing about ordinary answers"}
    scored = {}
    for split in ("dev", "test"):
        rows = _crisis_rows(seed, split)
        scored[split] = ([predict(model, vocab, t)[0] for t, _ in rows], [int(y) for _, y in rows])
    t = crisis_threshold(*scored["dev"])
    out["threshold"] = t
    out["min_dev_positive"] = min(s for s, y in zip(*scored["dev"]) if y)
    for split, (s, y) in scored.items():
        out[split] = _split(s, y, t, ci)
    path = resolve(protocol, protocol["final_dir"]) / "crisis-report.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2))
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m qexp.crisis")
    ap.add_argument("--protocol", type=Path, default=None)
    a = ap.parse_args(argv)
    p = load_protocol(a.protocol) if a.protocol else load_protocol()
    print(json.dumps(report(p), indent=2))


if __name__ == "__main__":
    main()
