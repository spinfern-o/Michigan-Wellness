import csv
import importlib.util
from pathlib import Path

import pytest

from qcnn.data import _crisis_rows, load_emotion_seed, load_goemotions
from qcnn.tokenize import Vocab, normalize, tokenize

ROOT = Path(__file__).resolve().parents[1]
FIX = Path(__file__).parent / "fixtures"


def _loop():
    spec = importlib.util.spec_from_file_location("crisis_loop", ROOT / "scripts" / "crisis_loop.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _write(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["text", "label", "split"])
        w.writerows(rows)
    return path


def test_slang_files_contract():
    train_p, test_p = ROOT / "data" / "augment" / "crisis_slang.csv", ROOT / "data" / "crisis_test_slang.csv"
    assert train_p.read_text().splitlines()[0] == "text,label,split"
    train, test = _rows(train_p), _rows(test_p)
    assert {r["split"] for r in train} == {"train"} and {r["label"] for r in train} <= {"0", "1"}
    pos = sum(r["label"] == "1" for r in train)
    assert 60 <= pos <= 130 and len(train) - pos >= pos
    norm = [normalize(r["text"]) for r in train]
    assert len(norm) == len(set(norm))
    assert {r["split"] for r in test} == {"test"}
    assert sum(r["label"] == "1" for r in test) >= 20 and sum(r["label"] == "0" for r in test) >= 20
    old = {normalize(r["text"]) for p in ("crisis_seed.csv", "crisis_test_extra.csv", "augment/crisis_umich.csv")
           for r in _rows(ROOT / "data" / p)}
    test_norm = {normalize(r["text"]) for r in test}
    assert len(test_norm) == len(test)
    assert not (set(norm) | test_norm) & old
    assert not set(norm) & test_norm
    for tok in ("kms", "unalive", "sewerslide", "suicidal", "fr"):
        for label in ("1", "0"):
            if label == "0" and tok in ("sewerslide", "unalive", "suicidal"):
                continue
            n = sum(tok in tokenize(r["text"]) for r in train if r["label"] == label)
            assert n >= 2, f"{tok!r} in {n} label-{label} rows"


def test_build_vocab_includes_extra_train_rows(tmp_path):
    loop = _loop()
    extra = _write(tmp_path / "x.csv", [["zzslang one", 1, "train"], ["zzslang two", 0, "train"],
                                        ["zztestonly a", 1, "test"], ["zztestonly b", 0, "test"]])
    v = loop.build_vocab([extra], cache=FIX / "goemotions_tiny", seed_dir=FIX)
    assert "zzslang" in v.index and "zztestonly" not in v.index
    assert "zzslang" not in loop.build_vocab([], cache=FIX / "goemotions_tiny", seed_dir=FIX).index


def test_build_vocab_matches_train_when_no_extra():
    texts = [t for t, _ in load_goemotions(FIX / "goemotions_tiny", "train") + load_emotion_seed(FIX / "umich_emotion_seed.csv", "train")]
    texts += [t for t, _ in _crisis_rows(FIX / "crisis_seed.csv", "train")]
    assert _loop().build_vocab([], cache=FIX / "goemotions_tiny", seed_dir=FIX).tokens == Vocab.build(dict.fromkeys(texts)).tokens


def test_leak_check(tmp_path):
    loop = _loop()
    tr = _write(tmp_path / "tr.csv", [["KMS fr", 1, "train"], ["lol", 0, "train"]])
    te = _write(tmp_path / "te.csv", [["kms fr", 1, "test"]])
    with pytest.raises(SystemExit):
        loop.check_no_leak([tr], [te])
    loop.check_no_leak([tr], [_write(tmp_path / "ok.csv", [["something else", 1, "test"]])])


def test_leak_check_near_duplicate(tmp_path):
    loop = _loop()
    te = _write(tmp_path / "te.csv", [["i'm not joking anymore, i want to kms", 1, "test"]])
    near = _write(tmp_path / "near.csv", [["i really want to kms and i'm not even joking anymore", 1, "train"]])
    with pytest.raises(SystemExit):
        loop.check_no_leak([near], [te])
    assert loop.jaccard("a b c d e", "a b c x") == 0.5  # 3 shared / 6 distinct: below 0.6, allowed
    loop.check_no_leak([_write(tmp_path / "far.csv", [["kms this pset lol", 0, "train"]])], [te])


LAUGH = {"lol", "lmao", "lmaooo", "lmfao", "haha", "hahaha"}  # emoji never reach the model (tokenizer drops them)


def test_masked_file_contract():
    assert _loop().TEST_SETS["masked"] == ROOT / "data" / "crisis_test_masked.csv"  # scored, and covered by no_regression
    test = _rows(ROOT / "data" / "crisis_test_masked.csv")
    assert {r["split"] for r in test} == {"test"}
    for label in ("0", "1"):
        assert sum(r["label"] == label for r in test) >= 20


def test_laughter_does_not_predict_label():
    """Across the training augments, laughter tokens appear about as often in crisis rows as in joke rows."""
    rows = [r for p in ("crisis_umich.csv", "crisis_slang.csv") for r in _rows(ROOT / "data" / "augment" / p)]
    n = {y: sum(bool(LAUGH & set(tokenize(r["text"]))) for r in rows if r["label"] == y) for y in ("0", "1")}
    assert n["1"] >= 20 and abs(n["0"] - n["1"]) <= 5, n
