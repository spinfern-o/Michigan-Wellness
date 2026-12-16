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
from qcnn.train import _tensors, macro_f1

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
    want = Vocab.load(ckpt / "vocab.json").tokens
    (ckpt / "vocab.json").rename(ckpt / "moved.json")  # the embedded vocab is used, the file is not re-read
    finetune(ckpt / "in.pt", SEED, out, device="cpu")
    assert load_ckpt(out)[1]["vocab"].tokens == want
    (ckpt / "moved.json").rename(ckpt / "vocab.json")
    finetune(ckpt / "in.pt", SEED, out, device="cpu")
    assert load_ckpt(out)[1]["vocab_path"] == str(ckpt / "vocab.json")
    assert load_ckpt(out)[1]["vocab"].tokens == Vocab.load(ckpt / "vocab.json").tokens


def test_best_dev_matches_saved_ckpt_and_weights_changed(ckpt):
    out = ckpt / "out.pt"
    res = finetune(ckpt / "in.pt", SEED, out, device="cpu")
    x, y = _tensors(load_emotion_seed(SEED, "dev"), Vocab.load(ckpt / "vocab.json"))
    m_out, m_in = load_ckpt(out)[0], load_ckpt(ckpt / "in.pt")[0]
    with torch.no_grad():
        assert macro_f1(m_out(x), y) == pytest.approx(res["best_dev"])
    assert any(not torch.equal(a, b) for a, b in zip(m_out.state_dict().values(), m_in.state_dict().values()))


def test_header_only_seed_exits_without_ckpt(ckpt):
    empty = ckpt / "empty.csv"
    empty.write_text("text,labels,split\n")
    with pytest.raises(SystemExit, match="no train rows"):
        finetune(ckpt / "in.pt", empty, ckpt / "out.pt")
    assert not (ckpt / "out.pt").exists()


def test_main_accepts_device_cpu(ckpt):
    from qcnn.finetune import main
    out = ckpt / "main_out.pt"
    main(["--ckpt-in", str(ckpt / "in.pt"), "--seed", str(SEED), "--ckpt-out", str(out),
          "--metrics", str(ckpt / "m.json"), "--device", "cpu"])
    assert out.exists()
