"""scripts/crisis_retrain.py on synthetic Reddit-style rows only (written under tmp_path, outside the repo)."""
import csv
import hashlib
import importlib.util
import json
import random
import stat
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
FIX = Path(__file__).parent / "fixtures"


def _rt():
    spec = importlib.util.spec_from_file_location("crisis_retrain", ROOT / "scripts" / "crisis_retrain.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


WORDS = "the a i my class exam today week dorm sleep tired friends talk help feel bad good night long".split()


def _rows(n_pos=50, n_neg=20, n_exc=5, seed=0):
    r = random.Random(seed)
    rows = []
    for lab, n, tag in (("1", n_pos, "p"), ("0", n_neg, "n"), ("exclude", n_exc, "x")):
        for u in range(n):
            for k in range(r.randint(1, 4)):
                words = r.sample(WORDS, 4) + ["".join(r.choices("bcdfghjklmnpqrstvwxz", k=7)) for _ in range(6)]
                words += ["hopeless", "alone"] if lab == "1" else []
                # zqmarker repeats in every post: it would enter a vocab built from Reddit text
                rows.append({"text": f"zqmarker zqmarker{tag}{u} " + " ".join(words), "label": lab, "group": f"zqUSER{tag}{u}",
                             "source": "reddit-cssrs"})
    return rows


def _write(d: Path, rows) -> str:
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "crisis.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, ["text", "label", "group", "source"])
        w.writeheader()
        w.writerows(rows)
    return hashlib.sha256((d / "crisis.csv").read_bytes()).hexdigest()


def test_split_deterministic_stratified_disjoint():
    m = _rt()
    rows = _rows()
    held, train = m.split(rows)
    sh = rows[:]
    random.Random(1).shuffle(sh)
    assert m.split(sh) == (held, train)
    lab = {r["group"]: r["label"] for r in rows}
    assert sum(lab[g] == "1" for g in held) == 20 and sum(lab[g] == "0" for g in held) == 8
    assert not held & train and {g for g, l in lab.items() if l == "exclude"} <= held
    assert not any(lab[g] == "exclude" for g in train) and held | train == set(lab)


def test_refuses_dirs_inside_the_repo(tmp_path):
    m = _rt()
    sha = _write(tmp_path / "conv", _rows())
    inside = ROOT / "tests" / "zq_should_not_exist"
    for conv, held in ((inside, tmp_path / "held"), (tmp_path / "conv", inside)):
        with pytest.raises(ValueError, match="inside the repo"):
            m.main([str(conv), str(held), "--expect-sha256", sha, "--out", str(tmp_path / "out")])
    assert not inside.exists() and not (tmp_path / "held").exists() and not (tmp_path / "out").exists()


def test_refuses_a_changed_converted_file(tmp_path):
    m = _rt()
    _write(tmp_path / "conv", _rows())
    with pytest.raises(SystemExit) as e:
        m.main([str(tmp_path / "conv"), str(tmp_path / "held"), "--expect-sha256", "0" * 64, "--out", str(tmp_path / "out")])
    assert "zqmarker" not in str(e.value.code) and "zqUSER" not in str(e.value.code) and "0" * 64 in str(e.value.code)
    assert not (tmp_path / "held").exists()


def test_refuses_heldout_dir_equal_to_converted_dir(tmp_path):
    m = _rt()
    sha = _write(tmp_path / "conv", _rows())
    before = (tmp_path / "conv" / "crisis.csv").read_bytes()
    with pytest.raises(ValueError, match="same directory"):
        m.main([str(tmp_path / "conv"), str(tmp_path / "conv" / "."), "--expect-sha256", sha, "--out", str(tmp_path / "out")])
    assert (tmp_path / "conv" / "crisis.csv").read_bytes() == before


def test_heldout_file_mode_and_users(tmp_path):
    m = _rt()
    rows = _rows()
    held, _ = m.split(rows)
    sha = m.write_heldout(tmp_path / "held", rows, held)
    f = tmp_path / "held" / "crisis.csv"
    assert stat.S_IMODE(f.stat().st_mode) == 0o600 and stat.S_IMODE((tmp_path / "held").stat().st_mode) == 0o700
    with open(f, newline="", encoding="utf-8") as fh:
        got = list(csv.DictReader(fh))
    assert {r["group"] for r in got} == held and len(got) == sum(r["group"] in held for r in rows)
    assert sha == hashlib.sha256(f.read_bytes()).hexdigest()


def test_bag_score_is_max_and_grad_hits_only_max():
    m = _rt()
    p = torch.tensor([0.2, 0.7, 0.4, 0.1], requires_grad=True)
    s = m.bag_scores(p, torch.tensor([0, 0, 1, 1]), 2)
    assert torch.equal(s, torch.tensor([0.7, 0.4]))
    s.sum().backward()
    assert p.grad.tolist() == [0.0, 1.0, 1.0, 0.0]


def test_drops_training_posts_that_near_duplicate_heldout():
    m = _rt()
    rows = _rows()
    held, train = m.split(rows)
    h = next(r for r in rows if r["group"] in held and r["label"] != "exclude")
    t = next(r for r in rows if r["group"] in train)
    rows.append({**t, "text": h["text"]})  # a training user's post copied from a held-out post
    bags, dropped = m.reddit_bags(rows, train, [r["text"] for r in rows if r["group"] in held])
    assert dropped == 1 and all(h["text"] != x for b, _ in bags for x in b)


@pytest.mark.skipif(not (ROOT / "checkpoints" / "crisis.pt").exists(), reason="shipped crisis.pt is local only (gitignored)")
def test_end_to_end_numbers_only(tmp_path):
    from qcnn.export import onnx_vocab
    from qcnn.model import load_ckpt
    m = _rt()
    sha = _write(tmp_path / "conv", _rows())
    out = tmp_path / "out"
    code = m.main([str(tmp_path / "conv"), str(tmp_path / "held"), "--seeds", "13", "--shuffle-seed", "13", "--expect-sha256", sha,
                   "--cache", "tests/fixtures/goemotions_tiny", "--glove", "tests/fixtures/glove_tiny.txt", "--out", str(out)])
    assert code in (0, 1)
    summary = json.loads((out / "summary.json").read_text())
    assert summary["exit_code"] == code and len(summary["runs"]) == 2
    for run in ("s13", "s13-shuffled"):
        res = json.loads((out / run / "result.json").read_text())
        gate = json.loads((out / run / "production-gate.json").read_text())
        assert {"crisis_recall", "crisis_fpr", "crisis_probe_flag_rate"} <= set(gate)
        assert res["gate"]["crisis_signoff"] == "blocked" and res["gate"]["crisis_fpr"] == "report"
    # data-dir paths must never be written; `out` itself may appear when --out is outside the repo
    leaks = [str(Path.home()).encode()] + [s.encode() for p in (tmp_path / "held", tmp_path / "conv") for s in (str(p), str(p.resolve()))]
    for f in out.rglob("*"):
        if f.is_file() and f.suffix not in (".pt", ".onnx"):
            b = f.read_bytes()
            assert b"zqmarker" not in b and b"zqUSER" not in b and not any(x in b for x in leaks), f
    for run in ("s13", "s13-shuffled"):
        toks = load_ckpt(out / run / "crisis.pt")[1]["vocab"].tokens
        assert not any("zq" in t for t in toks)
    v = onnx_vocab(out / "s13" / "crisis.onnx")
    assert not any("zq" in t for t in v.tokens) and v.emoji == m.EMOJI
    assert all(t in v.index for t in m.FORCED)
    raw = (out / "s13" / "crisis.onnx").read_bytes()
    assert b"zqmarker" not in raw and b"zqUSER" not in raw and not any(x in raw for x in leaks)
