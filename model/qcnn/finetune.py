import argparse
import json
from pathlib import Path

import torch

from qcnn.data import load_emotion_seed
from qcnn.model import load_ckpt, save_ckpt
from qcnn.tokenize import Vocab
from qcnn.train import _predict, _tensors, fit, macro_f1


def finetune(ckpt_in: Path, seed_csv: Path, ckpt_out: Path, device: str | None = None) -> dict:
    """Fine-tune on U-M seed rows. The vocab is never rebuilt: unseen words stay UNK."""
    rows = {s: load_emotion_seed(seed_csv, s) for s in ("train", "dev", "test")}
    for s in ("train", "dev"):
        if not rows[s]:
            raise SystemExit(f"{Path(seed_csv).name} has no {s} rows; nothing to fine-tune on")
    torch.manual_seed(13)
    model, ck = load_ckpt(ckpt_in)
    vocab = Vocab.load(ck["vocab_path"])
    tr, dv = (_tensors(rows[s], vocab) for s in ("train", "dev"))
    res = fit(model, tr, dv, lr=1e-4, epochs=5, patience=2, monitor="macro_f1", device=device)
    save_ckpt(model, ckpt_out, ck["labels"], ck["vocab_path"])
    out = {"best_dev": res["best"], "epochs": res["epochs"]}
    if rows["test"]:
        te = _tensors(rows["test"], vocab)
        out["test_macro_f1"] = macro_f1(_predict(model, te[0]), te[1])
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-in", type=Path, default=Path("checkpoints/emotion.pt"))
    ap.add_argument("--seed", type=Path, default=Path("data/umich_emotion_seed.csv"))
    ap.add_argument("--ckpt-out", type=Path, default=Path("checkpoints/emotion_ft.pt"))
    ap.add_argument("--metrics", type=Path, default=Path("export/metrics.json"))
    ap.add_argument("--device", default=None)
    a = ap.parse_args(argv)
    out = finetune(a.ckpt_in, a.seed, a.ckpt_out, device=a.device)
    m = json.loads(a.metrics.read_text()) if a.metrics.exists() else {}
    m["emotion_ft"] = out
    a.metrics.write_text(json.dumps(m, indent=2))
    print("emotion_ft", json.dumps(out))


if __name__ == "__main__":
    main()
