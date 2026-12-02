from pathlib import Path

import torch
from torch import nn

from qcnn.tokenize import Vocab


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


def save_ckpt(model: TextCNN, path, labels, vocab_path) -> None:
    cfg = {"vocab_size": model.emb.num_embeddings, "n_labels": model.fc.out_features, "dim": model.emb.embedding_dim}
    torch.save({"state_dict": model.state_dict(), "config": cfg, "labels": list(labels), "vocab_path": str(vocab_path)}, path)


def load_ckpt(path):
    ck = torch.load(path, weights_only=False)
    m = TextCNN(**ck["config"])
    m.load_state_dict(ck["state_dict"])
    return m.eval(), ck
