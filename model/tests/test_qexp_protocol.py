import pytest

from qexp.protocol import PROTOCOL, load_protocol, provenance, resolve, sha256_file


def test_repo_protocol_has_spec_values():
    p = load_protocol()
    s = p["search"]
    assert (s["target"], s["batch_size"], s["min_gain"], s["patience_batches"]) == (0.85, 4, 0.005, 3)
    assert p["reproduce"]["historical"] == {"cnn": 0.488, "tfidf": 0.685}
    assert p["reproduce"]["cutoff_cnn"] == 0.20 and p["final"]["ci"] == 0.95


def test_missing_section_rejected(tmp_path):
    (tmp_path / "x").mkdir()
    f = tmp_path / "x" / "p.toml"
    f.write_text("seed = 1\n")
    with pytest.raises(ValueError, match="search"):
        load_protocol(f)


def test_root_is_protocol_grandparent():
    assert load_protocol()["_root"] == PROTOCOL.parent.parent


def test_resolve_uses_root(fixture_protocol):
    assert resolve(fixture_protocol, fixture_protocol["data"]["seed_csv"]).exists()


def test_sha256_file(tmp_path):
    (tmp_path / "f").write_bytes(b"abc")
    assert sha256_file(tmp_path / "f") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_provenance_records_commit_and_packages():
    pv = provenance(load_protocol())
    assert len(pv["git_commit"]) == 40 and isinstance(pv["git_dirty"], bool)
    assert pv["packages"]["scikit-learn"] and "sentence-transformers" in pv["packages"]  # None if absent


def test_require_clean_rejects_uncommitted_and_passes_when_committed(tmp_path):
    import subprocess
    from qexp.protocol import require_clean
    git = lambda *a: subprocess.run(["git", *a], cwd=tmp_path, check=True, capture_output=True)
    git("init", "-q"); git("config", "user.email", "t@t"); git("config", "user.name", "t")
    (tmp_path / "p.toml").write_text("a = 1\n")
    with pytest.raises(RuntimeError, match="p.toml"):
        require_clean([tmp_path / "p.toml"])
    git("add", "."); git("commit", "-qm", "x")
    require_clean([tmp_path / "p.toml"])
