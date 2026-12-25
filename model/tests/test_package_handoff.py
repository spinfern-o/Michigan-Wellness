import hashlib
import importlib.util
import json
import tarfile
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _pk():
    spec = importlib.util.spec_from_file_location("package_handoff", ROOT / "scripts" / "package_handoff.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _sha(b):
    return hashlib.sha256(b).hexdigest()


@pytest.fixture
def handoff(fixture_protocol, monkeypatch):
    """A fixture protocol with a ready gate, a parity record, a signed head and the weight files."""
    m = _pk()
    p = fixture_protocol
    monkeypatch.setattr(m, "check_frozen", lambda p: None)
    res = lambda rel: m.resolve(p, rel)
    bdir = res(p["browser"]["bundle_dir"]); bdir.mkdir(parents=True, exist_ok=True)
    served = {"meta.json": b"{}", "crisis.onnx": b"onnx", "parity.json": b"[]", "analyzer.json": b"{}", "encoder-cases.json": b"{}"}
    for n, b in served.items():
        (bdir / n).write_bytes(b)
    fin = res(p["final_dir"]); fin.mkdir(parents=True, exist_ok=True)
    (fin / "production-gate.json").write_text(json.dumps({"ready": True}))
    (fin / "quiz-effect.json").write_text(json.dumps({"browser_parity": {"bundle_sha256": {n: _sha(b) for n, b in served.items()}}}))
    head = b'{"head": 1}'
    p["crisis"]["checkpoint"] = "checkpoints/crisis_minilm/s13/crisis-head.json"
    for rel, b in [(p["crisis"]["checkpoint"], head)] + [(w, w.encode()) for w in m.WEIGHTS]:
        res(rel).parent.mkdir(parents=True, exist_ok=True); res(rel).write_bytes(b)
    res(p["production"]["crisis"]["signoff"]).write_text(f"# CAPS\nsignoff: crisis-model {_sha(head)}\n")
    return m, p, served


def test_packages_served_files_and_weights_with_sums(handoff, tmp_path_factory):
    m, p, served = handoff
    outside = tmp_path_factory.mktemp("handoff")  # the fixture protocol's repo is its own tmp dir
    d = m.package(p, outside / "out")
    tag = p["freeze"]["tag"]
    with zipfile.ZipFile(d / f"model-bundle-{tag}.zip") as z:
        assert sorted(z.namelist()) == ["model/crisis.onnx", "model/meta.json"]  # never the three test files
    with tarfile.open(d / f"model-weights-{tag}.tar.gz") as t:
        names = t.getnames()
    assert sorted(names) == sorted(f"model/{w}" for w in m.WEIGHTS + [p["crisis"]["checkpoint"]])
    sums = (d / "SHA256SUMS").read_text()
    for f in (f"model-bundle-{tag}.zip", f"model-weights-{tag}.tar.gz"):
        assert f"{_sha((d / f).read_bytes())}  {f}\n" in sums
    first = (d / f"model-bundle-{tag}.zip").read_bytes()
    assert m.package(p, outside / "out") and (d / f"model-bundle-{tag}.zip").read_bytes() == first  # deterministic


@pytest.mark.parametrize("case", ["not_ready", "stale_bundle", "unsigned_head", "inside_repo"])
def test_refuses(handoff, tmp_path_factory, case):
    m, p, _ = handoff
    out = tmp_path_factory.mktemp("handoff") / "out"
    if case == "not_ready":
        (m.resolve(p, p["final_dir"]) / "production-gate.json").write_text(json.dumps({"ready": False}))
    elif case == "stale_bundle":
        (m.resolve(p, p["browser"]["bundle_dir"]) / "crisis.onnx").write_bytes(b"changed")
    elif case == "unsigned_head":
        m.resolve(p, p["crisis"]["checkpoint"]).write_bytes(b"other head")
    else:
        out = Path(p["_root"]) / "zq_handoff_should_not_exist"
    with pytest.raises((SystemExit, ValueError)):
        m.package(p, out)
    assert not out.exists()


def _union(m, p, served):
    """[crisis] checkpoint becomes a CAPS-signed crisis_union/1 pinning the CNN and the MiniLM head by sha."""
    res = lambda rel: m.resolve(p, rel)
    minilm = "checkpoints/crisis_minilm/s13/crisis-head.json"
    u = {"format": "crisis_union/1", "cnn": "checkpoints/crisis.pt", "cnn_sha256": _sha(res("checkpoints/crisis.pt").read_bytes()),
         "threshold": 0.44, "minilm": minilm, "minilm_sha256": _sha(res(minilm).read_bytes()), "tfidf": {}}
    rel = "checkpoints/crisis_tfidf/s13/crisis-union.json"
    res(rel).parent.mkdir(parents=True, exist_ok=True)
    res(rel).write_text(json.dumps(u))
    p["crisis"]["checkpoint"] = rel
    res(p["production"]["crisis"]["signoff"]).write_text(f"# CAPS\nsignoff: crisis-model {_sha(res(rel).read_bytes())}\n")
    return rel, minilm


def test_weights_include_union_members(handoff, tmp_path_factory):
    m, p, served = handoff
    rel, minilm = _union(m, p, served)
    d = m.package(p, tmp_path_factory.mktemp("handoff") / "out")
    with tarfile.open(d / f"model-weights-{p['freeze']['tag']}.tar.gz") as t:
        names = t.getnames()
    assert sorted(names) == sorted({f"model/{w}" for w in m.WEIGHTS + [rel, minilm]})  # each file once


@pytest.mark.parametrize("member", ["checkpoints/crisis.pt", "checkpoints/crisis_minilm/s13/crisis-head.json"])
def test_refuses_union_member_that_changed(handoff, tmp_path_factory, member):
    m, p, served = handoff
    _union(m, p, served)
    m.resolve(p, member).write_bytes(b"changed")  # the union still pins the old sha
    out = tmp_path_factory.mktemp("handoff") / "out"
    with pytest.raises(SystemExit, match="pin"):
        m.package(p, out)
    assert not out.exists()
