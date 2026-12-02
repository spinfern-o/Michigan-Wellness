import shutil
from pathlib import Path

import pytest

from qexp.protocol import load_protocol

FIX = Path(__file__).parent / "fixtures"


@pytest.fixture
def fixture_protocol(tmp_path):
    """The repo protocol, rooted in tmp_path, with tiny fixture data under the repo's file names."""
    p = load_protocol()
    data = tmp_path / "data"
    data.mkdir()
    for src, key in ((FIX / "umich_emotion_seed.csv", "seed_csv"), (FIX / "qexp" / "dev.csv", "dev_csv"),
                     (FIX / "qexp" / "bench.csv", "benchmark_csv")):
        shutil.copy(src, tmp_path / p["data"][key])
    p["_root"] = tmp_path
    p["dev_protocol"]["folds"] = 3
    p["final"]["bootstrap_resamples"] = 200
    p["search"]["max_trials"] = 8
    return p


@pytest.fixture
def cnn_ckpt(tmp_path):
    """A tiny untrained TextCNN checkpoint plus vocab, saved the way tests/test_finetune.py::ckpt does."""
    import torch
    from qcnn.data import LABELS, load_emotion_seed
    from qcnn.model import TextCNN, save_ckpt
    from qcnn.tokenize import Vocab
    d = tmp_path / "ck"
    d.mkdir()
    torch.manual_seed(13)
    vocab = Vocab.build((t for t, _ in load_emotion_seed(FIX / "umich_emotion_seed.csv", "train")), min_count=1)
    vocab.save(d / "vocab.json")
    save_ckpt(TextCNN(len(vocab.tokens), len(LABELS)), d / "emotion_ft.pt", LABELS, d / "vocab.json")
    return d / "emotion_ft.pt"
