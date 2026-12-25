from pathlib import Path

import pytest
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
    VOCAB.save(tmp_path / "v.json")
    save_ckpt(m, tmp_path / "c.pt", ["a"] * 7, tmp_path / "v.json")
    m2, ck = load_ckpt(tmp_path / "c.pt")
    assert torch.equal(m(x), m2(x)) and ck["config"] == {"vocab_size": 5, "n_labels": 7, "dim": 100}
    assert ck["vocab_path"] == str(tmp_path / "v.json")
    assert ck["vocab"].tokens == Vocab.load(tmp_path / "v.json").tokens


def test_embedded_vocab_wins_over_replaced_file(tmp_path):
    VOCAB.save(tmp_path / "v.json")
    save_ckpt(TextCNN(5, 1), tmp_path / "c.pt", ["crisis"], tmp_path / "v.json")
    Vocab(["<pad>", "<unk>", "a", "b", "c"]).save(tmp_path / "v.json")
    assert load_ckpt(tmp_path / "c.pt")[1]["vocab"].tokens == VOCAB.tokens
    assert load_ckpt(tmp_path / "c.pt", tmp_path / "v.json")[1]["vocab"].tokens == VOCAB.tokens


def test_save_ckpt_rejects_wrong_size_vocab(tmp_path):
    Vocab(VOCAB.tokens + ["extra"]).save(tmp_path / "v.json")
    with pytest.raises(ValueError, match="vocab"):
        save_ckpt(TextCNN(5, 1), tmp_path / "c.pt", ["crisis"], tmp_path / "v.json")


def test_legacy_ckpt_size_check(tmp_path):
    m = TextCNN(5, 1)
    VOCAB.save(tmp_path / "v.json")
    Vocab(VOCAB.tokens + ["extra"]).save(tmp_path / "v6.json")
    torch.save({"state_dict": m.state_dict(), "config": {"vocab_size": 5, "n_labels": 1, "dim": 100},
                "labels": ["crisis"], "vocab_path": str(tmp_path / "v.json")}, tmp_path / "old.pt")  # pre-2026-12-15 format
    with pytest.warns(UserWarning, match="legacy"):
        assert load_ckpt(tmp_path / "old.pt")[1]["vocab"].tokens == VOCAB.tokens
    with pytest.raises(ValueError, match="vocab"):
        load_ckpt(tmp_path / "old.pt", tmp_path / "v6.json")


CKPTS = Path(__file__).parent.parent / "checkpoints"


@pytest.mark.skipif(not (CKPTS / "crisis_slang" / "crisis.pt").exists(), reason="local checkpoints only (gitignored)")
def test_real_slang_and_shipped_vocabs_cannot_be_swapped(recwarn):
    slang = Vocab.load(CKPTS / "crisis_slang" / "vocab.json").tokens
    assert load_ckpt(CKPTS / "crisis_slang" / "crisis.pt", CKPTS / "vocab.json")[1]["vocab"].tokens == slang  # embedded wins
    assert not [w for w in recwarn if "legacy" in str(w.message)]
    with pytest.warns(UserWarning, match="legacy"), pytest.raises(ValueError, match=f"{len(slang)} tokens, model expects 13582"):
        load_ckpt(CKPTS / "crisis.pt", CKPTS / "crisis_slang" / "vocab.json")


def test_save_ckpt_takes_a_vocab_without_reading_the_file(tmp_path):
    save_ckpt(TextCNN(5, 1), tmp_path / "c.pt", ["crisis"], tmp_path / "missing.json", VOCAB)
    assert load_ckpt(tmp_path / "c.pt")[1]["vocab"].tokens == VOCAB.tokens
    with pytest.raises(ValueError, match="vocab"):
        save_ckpt(TextCNN(6, 1), tmp_path / "c.pt", ["crisis"], tmp_path / "missing.json", VOCAB)


def test_ckpt_round_trips_emoji(tmp_path):
    v = Vocab(["<pad>", "<unk>", "skull", "gun", "x"], {"💀": "skull", "🔫": "gun"})
    save_ckpt(TextCNN(5, 1), tmp_path / "c.pt", ["crisis"], tmp_path / "missing.json", v)
    assert torch.load(tmp_path / "c.pt", weights_only=False)["emoji"] == v.emoji
    assert load_ckpt(tmp_path / "c.pt")[1]["vocab"].emoji == v.emoji


def test_legacy_ckpt_has_no_emoji(tmp_path):
    save_ckpt(TextCNN(5, 1), tmp_path / "c.pt", ["crisis"], tmp_path / "missing.json", VOCAB)
    assert "emoji" not in torch.load(tmp_path / "c.pt", weights_only=False)
    assert load_ckpt(tmp_path / "c.pt")[1]["vocab"].emoji == {}
