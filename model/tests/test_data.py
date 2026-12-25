from pathlib import Path

from qcnn.data import LABELS, load_crisis, load_emotion_seed, load_goemotions

FIX = Path(__file__).parent / "fixtures" / "goemotions_tiny"
FIX_SEED = Path(__file__).parent / "fixtures" / "crisis_seed.csv"


def test_labels():
    assert LABELS == ["anger", "disgust", "fear", "joy", "sadness", "surprise", "neutral"]


def test_ekman_multihot():
    rows = load_goemotions(FIX, "train")
    assert rows[0][1] == [0, 0, 0, 1, 0, 0, 0]


def test_neutral_and_multilabel():
    rows = load_goemotions(FIX, "train")
    assert rows[1][1] == [0, 0, 0, 0, 0, 0, 1] and rows[2][1] == [1, 0, 0, 0, 1, 0, 0]


def test_crisis_negatives_exclude_sadness_and_fear():
    rows = load_crisis(FIX_SEED, FIX, "train", n_neg=100)
    negs = {t for t, y in rows if y == 0}
    assert not negs & {"ugh and sad", "so scared", "i miss her"} and "lol nice" in negs
    assert {t for t, y in rows if y == 1} == {"zzpos 1", "zzpos 2", "zzpos 3"}
    assert "zzneg 1" in negs


def test_crisis_negatives_seeded():
    assert load_crisis(FIX_SEED, FIX, "train", 3) == load_crisis(FIX_SEED, FIX, "train", 3)


def test_crisis_test_split_has_22_positives():
    assert sum(y for _, y in load_crisis(FIX_SEED, FIX, "test", 5)) == 22


def test_emotion_seed(tmp_path):
    p = tmp_path / "s.csv"
    p.write_text("text,labels,split\nhello,joy;sadness,train\nbye,anger,dev\n")
    assert load_emotion_seed(p, "train") == [("hello", [0, 0, 0, 1, 1, 0, 0])]


def test_emotion_seed_unknown_label_raises(tmp_path):
    import pytest

    p = tmp_path / "s.csv"
    p.write_text("text,labels,split\nhello there,joyy,train\n")
    with pytest.raises(ValueError, match="joyy"):
        load_emotion_seed(p, "train")


def test_load_crisis_refuses_external_test_file(tmp_path):
    import pytest
    ext = tmp_path / "crisis.csv"
    ext.write_text("text,label,group,source\nsynthetic post,1,g1,a\n")
    with pytest.raises(ValueError, match="test-only"):
        load_crisis(FIX_SEED, FIX, "train", 3, cssrs=ext)
