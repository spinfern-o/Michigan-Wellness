from pathlib import Path

import torch

from qcnn.model import TextCNN, load_ckpt, load_glove, save_ckpt
from qcnn.tokenize import Vocab

FIX = Path(__file__).parent / "fixtures" / "glove_tiny.txt"
VOCAB = Vocab(["<pad>", "<unk>", "happy", "the", "zzzoov"])


def test_forward_shape_and_range():
    out = TextCNN(5, 7)(torch.zeros(2, 64, dtype=torch.long))
    assert out.shape == (2, 7) and ((out > 0) & (out < 1)).all()


def test_glove_rows():
    emb = load_glove(FIX, VOCAB)
    assert emb.shape == (5, 100)
    assert torch.allclose(emb[2], torch.tensor([(100 + j) / 1000 for j in range(100)]))
    assert (emb[0] == 0).all()
    assert emb[4].abs().max() <= 0.25 and emb[4].abs().max() > 0


def test_ckpt_roundtrip(tmp_path):
    m = TextCNN(5, 7, load_glove(FIX, VOCAB)).eval()
    x = torch.randint(0, 5, (3, 64))
    save_ckpt(m, tmp_path / "c.pt", ["a"] * 7, tmp_path / "v.json")
    m2, ck = load_ckpt(tmp_path / "c.pt")
    assert torch.equal(m(x), m2(x)) and ck["config"] == {"vocab_size": 5, "n_labels": 7, "dim": 100}
    assert ck["vocab_path"] == str(tmp_path / "v.json")
