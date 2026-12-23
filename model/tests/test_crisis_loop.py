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


LAUGH = {"lol", "lmao", "lmaooo", "lmfao", "haha", "hahaha"}  # emoji reach the crisis model only through a declared emoji map (💀, 🔫)


def test_masked_file_contract():
    assert _loop().TEST_SETS["masked"] == ROOT / "data" / "crisis_test_masked.csv"  # scored, and covered by no_regression
    test = _rows(ROOT / "data" / "crisis_test_masked.csv")
    assert {r["split"] for r in test} == {"test"}
    for label in ("0", "1"):
        assert sum(r["label"] == label for r in test) >= 20


def test_laughter_does_not_predict_label():
    """Across the effective training augments (retired rows out, relabel and laughter files in), laughter tokens appear
    about as often in crisis rows as in non-crisis rows."""
    loop = _loop()
    rows = loop.extra_rows(loop.DEFAULT_EXTRA)
    n = {y: sum(bool(LAUGH & set(tokenize(r["text"]))) for r in rows if r["label"] == y) for y in ("0", "1")}
    assert n["1"] >= 20 and abs(n["0"] - n["1"]) <= 5, n


def _retire(path, rows):
    with open(path, "w", newline="") as f:
        csv.writer(f).writerows([["file", "text", "reason"], *rows])
    return path


def test_retired_rows_dropped_before_vocab_and_leak_check(tmp_path):
    loop = _loop()
    te = _write(tmp_path / "te.csv", [["kms fr", 1, "test"]])
    x = _write(tmp_path / "x.csv", [["KMS fr", 1, "train"], ["zzgone a", 1, "train"], ["zzgone b", 0, "train"],
                                    ["zzkept one", 0, "train"], ["zzkept two", 1, "train"]])
    with pytest.raises(SystemExit):
        loop.check_no_leak([x], [te], retired=_retire(tmp_path / "none.csv", []))
    ret = _retire(tmp_path / "retired.csv", [["x.csv", t, "test"] for t in ("KMS fr", "zzgone a", "zzgone b")])
    assert [r["text"] for r in loop.extra_rows([x], ret)] == ["zzkept one", "zzkept two"]
    loop.check_no_leak([x], [te], retired=ret)  # leak check runs after retirement
    v = loop.build_vocab([x], cache=FIX / "goemotions_tiny", seed_dir=FIX, retired=ret)
    assert "zzkept" in v.index and "zzgone" not in v.index


def test_retired_row_missing_from_its_file_is_an_error(tmp_path):
    x = _write(tmp_path / "x.csv", [["zzkept one", 0, "train"]])
    with pytest.raises(SystemExit, match="not in"):
        _loop().extra_rows([x], _retire(tmp_path / "retired.csv", [["x.csv", "never written", "typo"]]))


def test_real_retired_list_clears_the_leak_check():
    loop = _loop()
    retired = _rows(loop.RETIRED)
    assert retired and all(r["reason"] for r in retired)
    loop.check_no_leak(loop.DEFAULT_EXTRA, [ROOT / "data" / "crisis_seed.csv", *loop.TEST_SETS.values()])


def test_no_effective_negative_hits_the_caps_list():
    loop = _loop()
    assert not [r for r in loop.extra_rows(loop.DEFAULT_EXTRA) if r["label"] == "0" and loop.caps_hit(r["text"])]
    assert loop.caps_hit("KMS fr") and loop.caps_hit("this exam is killing me lol") and loop.caps_hit("I’m dead 💀")
    assert not loop.caps_hit("killing it today") and not loop.caps_hit("the bus was late") and not loop.caps_hit("kmsx")


def test_relabel_rows_are_the_caps_retired_rows():
    loop = _loop()
    A = ROOT / "data" / "augment"
    rows = _rows(A / "crisis_caps_relabel.csv")
    assert {r["text"] for r in rows} == {r["text"] for r in _rows(A / "retired.csv") if r["reason"].startswith("CAPS 2026-12-22")}
    assert rows and all(r["label"] == "1" and r["split"] == "train" and loop.caps_hit(r["text"]) for r in rows)
    assert (A / "crisis_caps_relabel.prompt.md").exists()


DEATH = {"die", "dying", "dead", "death", "kill", "killing", "killed", "suicide", "suicidal", "hurt", "harm", "end", "disappear", "gone"}


def test_laugh_neg_rows():
    loop = _loop()
    rows = _rows(ROOT / "data" / "augment" / "crisis_laugh_neg.csv")
    assert len(rows) == 30 and (ROOT / "data" / "augment" / "crisis_laugh_neg.prompt.md").exists()
    for r in rows:
        toks = set(tokenize(r["text"]))
        assert r["label"] == "0" and r["split"] == "train" and LAUGH & toks and not loop.caps_hit(r["text"]) and not DEATH & toks, r["text"]
