import warnings
from pathlib import Path

import torch
from torch import nn

from qcnn.tokenize import Vocab

ROOT = Path(__file__).resolve().parent.parent  # model/: relative vocab paths are stored against it


def load_glove(path: Path, vocab: Vocab, dim: int = 100) -> torch.Tensor:
    idx = {t: i for i, t in enumerate(vocab.tokens) if i > 1}
    g = torch.Generator().manual_seed(13)
    emb = torch.rand(len(vocab.tokens), dim, generator=g) * 0.5 - 0.25
    emb[0] = 0
    with open(path, encoding="utf8") as f:
        for line in f:  # stream: the real file is 347 MB
            w, _, rest = line.partition(" ")
            if w in idx:
                emb[idx[w]] = torch.tensor([float(x) for x in rest.split()])
    return emb


class TextCNN(nn.Module):
    def __init__(self, vocab_size: int, n_labels: int, emb: torch.Tensor | None = None, dim: int = 100):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, dim, padding_idx=0)
        if emb is not None:
            self.emb.weight.data.copy_(emb)
        self.convs = nn.ModuleList(nn.Conv1d(dim, 100, k) for k in (3, 4, 5))
        self.drop = nn.Dropout(0.5)
        self.fc = nn.Linear(300, n_labels)

    def forward(self, ids):
        x = self.emb(ids).transpose(1, 2)
        h = torch.cat([torch.relu(c(x)).amax(dim=2) for c in self.convs], dim=1)
        return torch.sigmoid(self.fc(self.drop(h)))


def _check_size(path, vocab: Vocab, cfg: dict) -> Vocab:
    if len(vocab.tokens) != cfg["vocab_size"]:
        raise ValueError(f"{path}: vocab has {len(vocab.tokens)} tokens, model expects {cfg['vocab_size']}")
    return vocab


def save_ckpt(model: TextCNN, path, labels, vocab_path, vocab: Vocab | None = None) -> None:
    """The checkpoint carries its own token list, so it can never be paired with another vocab.
    vocab_path is informational; the tokens come from `vocab` when given, otherwise from that file."""
    cfg = {"vocab_size": model.emb.num_embeddings, "n_labels": model.fc.out_features, "dim": model.emb.embedding_dim}
    vocab = _check_size(path, vocab or Vocab.load(vocab_path), cfg)
    vp = Path(vocab_path)
    if vp.is_absolute() and vp.is_relative_to(ROOT):
        vp = vp.relative_to(ROOT)  # no user home paths inside checkpoints
    torch.save({"state_dict": model.state_dict(), "config": cfg, "labels": list(labels), "vocab_path": str(vp),
                "vocab": vocab.tokens, **({"emoji": vocab.emoji} if vocab.emoji else {})}, path)


def load_ckpt(path, vocab_path=None):
    """-> (model, ck) with ck["vocab"] a Vocab. An embedded vocab always wins over vocab_path."""
    ck = torch.load(path, weights_only=False)
    if "vocab" in ck:
        ck["vocab"] = Vocab(ck["vocab"], ck.get("emoji"))
    else:
        # legacy: checkpoints saved before 2026-12-15 (shipped crisis.pt, emotion*.pt, frozen 'shipped'); their bytes are pinned, so size-check only
        vp = Path(vocab_path or ck["vocab_path"])
        ck["vocab"] = Vocab.load(vp if vp.is_absolute() else ROOT / vp)
        warnings.warn(f"{path}: legacy checkpoint without embedded vocab; using {vp} (size-checked only)", stacklevel=2)
    _check_size(path, ck["vocab"], ck["config"])
    m = TextCNN(**ck["config"])
    m.load_state_dict(ck["state_dict"])
    return m.eval(), ck
