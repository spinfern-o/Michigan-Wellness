import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from qcnn.data import LABELS, load_emotion_seed
from qcnn.finetune import finetune
from qcnn.model import TextCNN, load_ckpt, save_ckpt
from qcnn.tokenize import Vocab
from qcnn.train import _tensors

SEED = Path(__file__).parent / "fixtures" / "umich_emotion_seed.csv"


@pytest.fixture
def ckpt(tmp_path):
    torch.manual_seed(13)
    vocab = Vocab.build(t for t, _ in load_emotion_seed(SEED, "train"))
    vocab.save(tmp_path / "vocab.json")
    save_ckpt(TextCNN(len(vocab.tokens), len(LABELS)), tmp_path / "in.pt", LABELS, tmp_path / "vocab.json")
    return tmp_path


def test_finetune_writes_ckpt_with_same_vocab(ckpt):
    out = ckpt / "out.pt"
    finetune(ckpt / "in.pt", SEED, out)
    assert load_ckpt(out)[1]["vocab_path"] == load_ckpt(ckpt / "in.pt")[1]["vocab_path"]


def test_dev_loss_not_worse(ckpt):
    out = ckpt / "out.pt"
    finetune(ckpt / "in.pt", SEED, out)
    vocab = Vocab.load(ckpt / "vocab.json")
    x, y = _tensors(load_emotion_seed(SEED, "dev"), vocab)
    loss = lambda p: torch.nn.functional.binary_cross_entropy(load_ckpt(p)[0](x), y).item()
    assert loss(out) <= loss(ckpt / "in.pt")


def test_header_only_seed_exits_without_ckpt(ckpt):
    empty = ckpt / "empty.csv"
    empty.write_text("text,labels,split\n")
    with pytest.raises(SystemExit, match="no train rows"):
        finetune(ckpt / "in.pt", empty, ckpt / "out.pt")
    assert not (ckpt / "out.pt").exists()
