import argparse
import copy
import json
import random
from pathlib import Path
from typing import Literal

import torch
from sklearn.metrics import f1_score
from torch.nn.functional import binary_cross_entropy

from qcnn.data import LABELS, _crisis_rows, load_crisis, load_emotion_seed, load_goemotions
from qcnn.model import TextCNN, load_glove, save_ckpt
from qcnn.tokenize import Vocab


def _np(x):
    return x.detach().cpu().numpy() if torch.is_tensor(x) else x


def macro_f1(probs, targets, threshold: float = 0.5) -> float:
    return float(f1_score(_np(targets) > 0.5, _np(probs) >= threshold, average="macro", zero_division=0))


def pick_threshold(scores: list[float], labels: list[int]) -> float:
    pos = [s for s, y in zip(scores, labels) if y]
    if len(pos) < 20:
        raise ValueError(f"need at least 20 positives to pick a crisis threshold, got {len(pos)}")
    # highest t in 0.01..0.99 such that every positive scores >= t
    for i in range(99, 0, -1):
        if min(pos) >= i / 100:
            return round(i / 100, 2)
    raise ValueError("no threshold in 0.01..0.99 gives recall 1.0")


CRISIS_MARGIN = 0.10  # safety margin below the lowest-scoring dev positive, for wording the model hasn't seen


def crisis_threshold(scores: list[float], labels: list[int]) -> float:
    return round(max(0.01, pick_threshold(scores, labels) - CRISIS_MARGIN), 2)


def fit(model, train, dev, *, lr: float, epochs: int, patience: int,
        monitor: Literal["macro_f1", "bce"], batch: int = 64, device: str | None = None) -> dict:
    """train/dev are (ids LongTensor [N,L], targets FloatTensor [N,K]). Restores the best state."""
    dev_ = device or ("mps" if torch.backends.mps.is_available() else "cpu")
    model.to(dev_)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    g = torch.Generator().manual_seed(13)
    sign = 1 if monitor == "macro_f1" else -1
    best, best_state, bad, ran = None, None, 0, 0
    for _ in range(epochs):
        ran += 1
        model.train()
        for idx in torch.randperm(len(train[0]), generator=g).split(batch):
            x, y = train[0][idx].to(dev_), train[1][idx].to(dev_)
            opt.zero_grad()
            binary_cross_entropy(model(x), y).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            p = model(dev[0].to(dev_)).cpu()
        score = macro_f1(p, dev[1]) if monitor == "macro_f1" else binary_cross_entropy(p, dev[1]).item()
        if best is None or sign * score > sign * best:
            best, best_state, bad = score, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    model.to("cpu").eval()
    return {"best": best, "epochs": ran}


def _tensors(rows, vocab):
    return torch.tensor([vocab.encode(t) for t, _ in rows]), torch.tensor([[*y] if isinstance(y, list) else [y] for _, y in rows])


def _predict(model, x):
    with torch.no_grad():
        return model(x)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["emotion", "crisis"], required=True)
    ap.add_argument("--cssrs", type=Path)
    ap.add_argument("--cache", type=Path, default=Path(".cache"))
    ap.add_argument("--seed-dir", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, default=Path("checkpoints"))
    ap.add_argument("--metrics", type=Path, default=Path("export/metrics.json"))
    ap.add_argument("--glove", type=Path, default=Path(".cache/glove.6B.100d.txt"))
    ap.add_argument("--device", default=None)
    a = ap.parse_args(argv)
    torch.manual_seed(13)
    random.seed(13)
    a.out.mkdir(parents=True, exist_ok=True)
    emo_seed, cri_seed = a.seed_dir / "umich_emotion_seed.csv", a.seed_dir / "crisis_seed.csv"

    if a.task == "emotion":
        rows = {s: load_goemotions(a.cache, s) + load_emotion_seed(emo_seed, s) for s in ("train", "dev", "test")}
    else:
        rows = {s: load_crisis(cri_seed, a.cache, s, n, a.cssrs) for s, n in (("train", 200), ("dev", 0), ("test", 0))}
        for split in ("dev", "test"):
            n_pos = sum(y for _, y in rows[split] if y)
            if n_pos < 20:  # fail before training: header-only / too small seed
                raise ValueError(f"need at least 20 {split} positives for the crisis task, got {int(n_pos)}")
            if not any(not y for _, y in rows[split]):  # FPR is undefined without negatives (dev/test take no GoEmotions negatives)
                raise ValueError(f"need at least 1 {split} negative for the crisis task, got 0")

    vpath = a.out / "vocab.json"  # one vocab is shared by both models and the browser
    if vpath.exists():
        vocab = Vocab.load(vpath)
    else:
        texts = [t for t, _ in load_goemotions(a.cache, "train") + load_emotion_seed(emo_seed, "train")]
        texts += [t for t, _ in _crisis_rows(cri_seed, "train")]
        vocab = Vocab.build(dict.fromkeys(texts))
        vocab.save(vpath)

    labels = LABELS if a.task == "emotion" else ["crisis"]
    model = TextCNN(len(vocab.tokens), len(labels), load_glove(a.glove, vocab))
    tr, dv, te = (_tensors(rows[s], vocab) for s in ("train", "dev", "test"))
    monitor = "macro_f1" if a.task == "emotion" else "bce"
    res = fit(model, tr, dv, lr=1e-3, epochs=10, patience=2, monitor=monitor, device=a.device)
    save_ckpt(model, a.out / f"{a.task}.pt", labels, vpath)

    p = _predict(model, te[0])
    if a.task == "emotion":
        per = f1_score(_np(te[1]) > 0.5, _np(p) >= 0.5, average=None, zero_division=0)
        out = {"test_macro_f1": macro_f1(p, te[1]), "per_label_f1": dict(zip(LABELS, map(float, per))),
               "best_dev": res["best"], "epochs": res["epochs"]}
    else:
        ds, dy = _predict(model, dv[0])[:, 0].tolist(), [int(v) for v in dv[1][:, 0].tolist()]
        t = crisis_threshold(ds, dy)  # chosen on dev only; test numbers below are measured, not guaranteed
        s, y = p[:, 0].tolist(), [int(v) for v in te[1][:, 0].tolist()]
        negs = [v for v, l in zip(s, y) if not l]
        out = {"threshold": t, "dev_recall": sum(v >= t for v, l in zip(ds, dy) if l) / sum(dy), "n_dev_pos": sum(dy),
               "test_recall": sum(v >= t for v, l in zip(s, y) if l) / sum(y),
               "test_fpr": sum(v >= t for v in negs) / len(negs), "n_test_pos": sum(y)}
    m = json.loads(a.metrics.read_text()) if a.metrics.exists() else {}
    m[a.task] = out
    a.metrics.parent.mkdir(parents=True, exist_ok=True)
    a.metrics.write_text(json.dumps(m, indent=2))
    print(a.task, json.dumps(out), "dev", res)


if __name__ == "__main__":
    main()
