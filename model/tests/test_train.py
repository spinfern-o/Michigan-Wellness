import json
from pathlib import Path

import pytest
import torch

from qcnn.model import TextCNN
from qcnn.train import crisis_threshold, fit, macro_f1, main, pick_threshold

FIX = Path(__file__).parent / "fixtures"


def test_pick_threshold_highest_with_full_recall():
    with pytest.raises(ValueError):
        pick_threshold([0.9, 0.6, 0.3] + [0.5] * 20, [1, 1, 1] + [0] * 20)
    assert pick_threshold([0.31] * 20 + [0.2, 0.9], [1] * 20 + [0, 0]) == 0.31


def test_macro_f1_perfect():
    t = torch.tensor([[1.0, 0], [0, 1.0], [1.0, 1.0]])
    assert macro_f1(t, t) == 1.0


def test_fit_reduces_loss_on_tiny_fixture():
    torch.manual_seed(13)
    x = torch.randint(2, 30, (64, 16))
    y = (x[:, :1] > 15).float()
    m = TextCNN(30, 1)
    bce = lambda: torch.nn.functional.binary_cross_entropy(m.eval()(x), y).item()
    before = bce()
    fit(m, (x, y), (x, y), lr=1e-2, epochs=3, patience=2, monitor="bce")
    assert bce() < before


def _args(tmp_path, task):
    return ["--task", task, "--cache", str(FIX / "goemotions_tiny"), "--seed-dir", str(tmp_path / "seed"),
            "--out", str(tmp_path / "ck"), "--metrics", str(tmp_path / "m.json"), "--glove", str(FIX / "glove_tiny.txt")]


def _seed(tmp_path, crisis=None):
    d = tmp_path / "seed"
    d.mkdir()
    (d / "umich_emotion_seed.csv").write_text("text,labels,split\n")
    (d / "crisis_seed.csv").write_text(crisis or "text,label,split\n")


def test_cli_emotion_and_crisis_keep_both_metrics(tmp_path):
    _seed(tmp_path, (FIX / "crisis_seed.csv").read_text())
    main(_args(tmp_path, "emotion"))
    main(_args(tmp_path, "crisis"))
    m = json.loads((tmp_path / "m.json").read_text())
    assert set(m["emotion"]["per_label_f1"]) >= {"anger", "neutral"}
    assert m["crisis"]["n_test_pos"] == 22 and 0 < m["crisis"]["threshold"] < 1
    assert set(m["crisis"]) == {"threshold", "dev_recall", "n_dev_pos", "test_recall", "test_fpr", "n_test_pos"}
    assert m["crisis"]["dev_recall"] == 1.0 and m["crisis"]["n_dev_pos"] >= 20
    assert 0 <= m["crisis"]["test_recall"] <= 1 and 0 <= m["crisis"]["test_fpr"] <= 1  # measured, not asserted to be 1.0
    assert (tmp_path / "ck" / "vocab.json").exists() and (tmp_path / "ck" / "crisis.pt").exists()


def test_cli_crisis_fails_on_header_only_seed(tmp_path):
    _seed(tmp_path)
    with pytest.raises(ValueError, match="positives"):
        main(_args(tmp_path, "crisis"))


def test_crisis_split_without_negatives_raises(tmp_path):
    rows = [f"pos {i},1,{s}" for s in ("dev", "test") for i in range(20)] + ["calm,0,test", "pos t,1,train", "calm t,0,train"]
    _seed(tmp_path, "text,label,split\n" + "\n".join(rows) + "\n")
    with pytest.raises(ValueError, match="negative"):
        main(_args(tmp_path, "crisis"))
    assert not (tmp_path / "ck" / "crisis.pt").exists()


def test_crisis_threshold_sits_margin_below_lowest_positive():
    assert crisis_threshold([0.31] * 20 + [0.2, 0.9], [1] * 20 + [0, 0]) == 0.21
    assert crisis_threshold([0.05] * 20, [1] * 20) == 0.01  # never below 0.01
