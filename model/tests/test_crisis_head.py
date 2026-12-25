"""scripts/crisis_head.py on synthetic Reddit-style rows only (written under tmp_path, outside the repo), with a stubbed encoder."""
import hashlib
import importlib.util
import json
import math
import os
import random
from pathlib import Path

import numpy as np
import pytest

from test_crisis_retrain import _rows, _rt, _write

ROOT = Path(__file__).resolve().parents[1]
SHIPPED = ROOT / "checkpoints" / "crisis.pt"


def _ch():
    spec = importlib.util.spec_from_file_location("crisis_head", ROOT / "scripts" / "crisis_head.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _hash_embed(texts, model, revision):
    out = []
    for t in texts:
        v = np.frombuffer(b"".join(hashlib.sha256(f"{k}:{t}".encode()).digest() for k in range(12)), dtype=np.uint8)[:384]
        v = v.astype(np.float32) - 127.5
        out.append(v / np.linalg.norm(v))
    return np.array(out).reshape(len(texts), 384)


@pytest.fixture
def stub(monkeypatch):
    import qexp.models
    calls = []
    monkeypatch.setattr(qexp.models, "_embed", lambda t, m, r: (calls.append(list(t)), _hash_embed(t, m, r))[1])
    return calls


def _data(tmp_path):
    """converted dir + held-out dir written the way crisis_retrain.py writes it; -> (rows, conv sha, held sha)."""
    rows = _rows()
    sha = _write(tmp_path / "conv", rows)
    held, _ = _rt().split(rows)
    hsha = _rt().write_heldout(tmp_path / "held", rows, held)
    return rows, sha, hsha


def _args(tmp_path, sha, hsha, *extra):
    return [str(tmp_path / "conv"), str(tmp_path / "held"), "--expect-sha256", sha, "--expect-heldout-sha256", hsha,
            "--seeds", "13", "--shuffle-seed", "13", "--cache", "tests/fixtures/goemotions_tiny", "--out", str(tmp_path / "out"), *extra]


def test_refuses_dirs_inside_the_repo(tmp_path, stub):
    m = _ch()
    _, sha, hsha = _data(tmp_path)
    inside = ROOT / "tests" / "zq_should_not_exist"
    for conv, held in ((inside, tmp_path / "held"), (tmp_path / "conv", inside)):
        with pytest.raises(ValueError, match="inside the repo") as e:
            m.main([str(conv), str(held), "--expect-sha256", sha, "--expect-heldout-sha256", hsha, "--out", str(tmp_path / "out")])
        assert "zqmarker" not in str(e.value) and "zqUSER" not in str(e.value)
    assert not inside.exists() and not (tmp_path / "out").exists() and not stub


def test_refuses_out_inside_a_data_dir(tmp_path, stub):
    m = _ch()
    _, sha, hsha = _data(tmp_path)
    before = sorted(os.listdir(tmp_path / "held"))
    for d in (tmp_path / "held", tmp_path / "held" / "run", tmp_path / "conv"):
        with pytest.raises(SystemExit, match="data dir"):
            m.main([*_args(tmp_path, sha, hsha)[:-2], "--out", str(d)])
    assert sorted(os.listdir(tmp_path / "held")) == before and not stub


def test_refuses_out_holding_the_promoted_checkpoint(tmp_path, stub, monkeypatch):
    from qexp.protocol import load_protocol
    m = _ch()
    _, sha, hsha = _data(tmp_path)
    signed = tmp_path / "out" / "s13" / "crisis-head.json"
    signed.parent.mkdir(parents=True)
    signed.write_bytes(b'{"signed": true}')
    p = load_protocol()
    p["crisis"]["checkpoint"] = str(signed)
    monkeypatch.setattr(m, "load_protocol", lambda *a: p)
    with pytest.raises(SystemExit, match="promoted crisis checkpoint"):
        m.main(_args(tmp_path, sha, hsha))
    assert signed.read_bytes() == b'{"signed": true}' and not stub
    assert [x for x in (tmp_path / "out").rglob("*") if x.is_file()] == [signed]


@pytest.mark.parametrize("which", ["converted", "heldout"])
def test_refuses_changed_converted_or_heldout_file(tmp_path, stub, which):
    m = _ch()
    _, sha, hsha = _data(tmp_path)
    bad = (("0" * 64, hsha) if which == "converted" else (sha, "0" * 64))
    with pytest.raises(SystemExit) as e:
        m.main(_args(tmp_path, *bad))
    msg = str(e.value.code)
    assert "0" * 64 in msg and "zqmarker" not in msg and "zqUSER" not in msg
    assert not (tmp_path / "out").exists() and not stub


def test_training_drops_caps_negatives():
    m = _ch()
    L = m.L
    seed = ROOT / "data" / "crisis_seed.csv"
    raw = _rt().load_crisis(seed, ROOT / "tests/fixtures/goemotions_tiny", "train", m.N_GOEMO_NEG)
    assert any(not y and L.caps_hit(t) for t, y in raw)  # the filter has something to drop
    singles, dropped = m.training_singles(seed, ROOT / "tests/fixtures/goemotions_tiny")
    assert dropped > 0 and not any(not y and L.caps_hit(t) for t, y in singles)
    assert any(y and L.caps_hit(t) for t, y in singles)  # positives with CAPS phrases stay


def test_drops_training_posts_that_near_duplicate_heldout():
    m = _ch()
    rows = _rows()
    held, train = m.split(rows)
    h = next(r for r in rows if r["group"] in held and r["label"] != "exclude")
    t = next(r for r in rows if r["group"] in train)
    rows.append({**t, "text": h["text"]})  # a training user's post copied from a held-out post
    _, ub, counts = m.training_set([], rows, train, [r["text"] for r in rows if r["group"] in held])
    assert counts["near_dup_dropped"]["reddit_posts"] == 1 and all(h["text"] not in p for p, _ in ub.values())
    assert set(ub) <= train


def test_union_never_loses_a_cnn_catch():
    m = _ch()
    r = random.Random(0)
    T = 0.44
    for _ in range(200):
        cnn = [r.random() for _ in range(50)]
        head = [None if r.random() < 0.1 else r.random() for _ in range(50)]
        u = m.union(cnn, head)
        assert all(v >= T for v, c, h in zip(u, cnn, head) if c >= T and h is not None)
        assert all(v >= c for v, c, h in zip(u, cnn, head) if h is not None)
        assert all(v == 0.0 for v, h in zip(u, head) if h is None)


def test_shift_maps_head_cutoff_to_threshold():
    m = _ch()
    for c_h, T in ((0.29, 0.44), (0.3, 0.44), (0.05, 0.9), (0.8, 0.2)):
        b = 0.37
        bp = m.shift(b, c_h, T)
        z = np.linspace(-12, 12, 10_000)
        head, headp = m.sig(z + b), m.sig(z + bp)
        far = np.abs(head - c_h) > 1e-6
        assert np.array_equal((headp >= T)[far], (head >= c_h)[far])


def test_cv_uses_training_users_only(tmp_path, stub, monkeypatch):
    if not SHIPPED.exists():
        pytest.skip("shipped crisis.pt is local only (gitignored)")
    m = _ch()
    rows, sha, hsha = _data(tmp_path)
    held, train = m.split(rows)
    seen = []
    real = m.cv_block
    monkeypatch.setattr(m, "cv_block", lambda ub, *a, **k: (seen.append(set(ub)), real(ub, *a, **k))[1])
    m.main(_args(tmp_path, sha, hsha))
    assert seen and all(s <= train and not s & held for s in seen)
    held_text = {r["text"] for r in rows if r["group"] in held}
    train_text = {r["text"] for r in rows if r["group"] in train}
    for c in stub:
        assert not (set(c) & held_text and set(c) & train_text)  # no embedding call mixes held-out and training users
    assert any(set(c) & train_text for c in stub)
    assert all(not set(c) & held_text for c in stub if set(c) & train_text)


def _tree(d: Path) -> dict:
    return {str(p.relative_to(d)): (hashlib.sha256(p.read_bytes()).hexdigest(), p.stat().st_mtime_ns)
            for p in sorted(d.rglob("*")) if p.is_file()}


@pytest.mark.skipif(not SHIPPED.exists(), reason="shipped crisis.pt is local only (gitignored)")
def test_end_to_end_numbers_only_and_never_writes_heldout(tmp_path, stub):
    m = _ch()
    _, sha, hsha = _data(tmp_path)
    cache = ROOT / "experiments" / "cache"
    cache_before = _tree(cache) if cache.exists() else {}
    held_before = (sorted(os.listdir(tmp_path / "held")), _tree(tmp_path / "held"))
    out = tmp_path / "out"
    code = m.main(_args(tmp_path, sha, hsha))
    assert code in (0, 1)
    assert (sorted(os.listdir(tmp_path / "held")), _tree(tmp_path / "held")) == held_before
    assert (_tree(cache) if cache.exists() else {}) == cache_before
    summary = json.loads((out / "summary.json").read_text())
    assert summary["exit_code"] == code and len(summary["runs"]) == 2 and summary["heldout_sha256"] == hsha
    # at least one run must reach the checks below, or this test passes vacuously
    assert any(json.loads((out / r / "result.json").read_text())["cutoff"] is not None for r in ("s13", "s13-shuffled"))
    for run in ("s13", "s13-shuffled"):
        res = json.loads((out / run / "result.json").read_text())
        if res["cutoff"] is None:
            continue
        head = json.loads((out / run / "crisis-head.json").read_text())
        assert head["cnn"] == "checkpoints/crisis.pt" and head["threshold"] == res["threshold"]
        gate = json.loads((out / run / "production-gate.json").read_text())
        assert {"crisis_recall", "crisis_fpr", "crisis_probe_flag_rate"} <= set(gate)
        assert res["gate"]["crisis_signoff"] == "blocked" and res["gate"]["crisis_fpr"] == "report"
        assert set(res["cv"]) >= {"recall", "recall_lower_bound", "fpr", "misses"}
    leaks = [str(Path.home()).encode()] + [s.encode() for p in (tmp_path / "held", tmp_path / "conv") for s in (str(p), str(p.resolve()))]
    for f in out.rglob("*"):
        if f.is_file():
            b = f.read_bytes()
            assert b"zqmarker" not in b and b"zqUSER" not in b and not any(x in b for x in leaks), f


def test_refuses_out_holding_the_union_minilm_member(tmp_path, stub, monkeypatch):
    from qexp.protocol import load_protocol
    m = _ch()
    _, sha, hsha = _data(tmp_path)
    member = tmp_path / "out" / "s13" / "crisis-head.json"  # a re-run would unlink and re-save it
    member.parent.mkdir(parents=True)
    member.write_bytes(b'{"signed": true}')
    union = tmp_path / "u" / "crisis-union.json"
    union.parent.mkdir()
    union.write_text(json.dumps({"format": "crisis_union/1", "cnn": "checkpoints/crisis.pt", "minilm": str(member)}))
    p = load_protocol()
    p["crisis"]["checkpoint"] = str(union)
    monkeypatch.setattr(m, "load_protocol", lambda *a: p)
    with pytest.raises(SystemExit, match="promoted crisis checkpoint"):
        m.main(_args(tmp_path, sha, hsha))
    assert member.read_bytes() == b'{"signed": true}' and not stub
