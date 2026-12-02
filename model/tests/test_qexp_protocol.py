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


from conftest import git  # noqa: E402
from qexp.protocol import check_frozen  # noqa: E402


def _commit(root, msg="x"):
    git(root, "add", "-A")
    git(root, "commit", "-qm", msg)


def test_check_frozen_passes_on_tag(gated_protocol):
    check_frozen(gated_protocol)


def test_check_frozen_rejects_committed_protocol_edit(gated_protocol):
    f = gated_protocol["_root"] / "experiments" / "protocol.toml"
    f.write_text(f.read_text().replace("target = 0.85", "target = 0.5"))
    _commit(gated_protocol["_root"])
    with pytest.raises(RuntimeError, match="experiments/protocol.toml"):
        check_frozen(gated_protocol)


def test_check_frozen_rejects_deleted_run_file(gated_protocol):
    root = gated_protocol["_root"]
    run = root / gated_protocol["runs_dir"] / "t01"
    run.mkdir(parents=True)
    (run / "metrics.json").write_text('{"status": "ok"}\n')
    git(root, "add", "-A"); git(root, "commit", "-qm", "run")
    (run / "metrics.json").unlink()
    _commit(root)
    with pytest.raises(RuntimeError, match="t01/metrics.json"):
        check_frozen(gated_protocol)


def test_check_frozen_rejects_rewritten_confirmation(gated_protocol):
    root = gated_protocol["_root"]
    c = root / gated_protocol["runs_dir"] / "confirmations.jsonl"
    c.write_text('{"trial_id": "t1", "passed": false}\n')
    _commit(root)
    c.write_text('{"trial_id": "t1", "passed": true}\n')
    _commit(root)
    with pytest.raises(RuntimeError, match="confirmations.jsonl"):
        check_frozen(gated_protocol)


def test_check_frozen_allows_appends(gated_protocol):
    root = gated_protocol["_root"]
    (root / gated_protocol["trials"]).write_text('[[batch]]\nid = 1\n')
    c = root / gated_protocol["runs_dir"] / "confirmations.jsonl"
    c.write_text('{"trial_id": "t1", "passed": false}\n')
    _commit(root)
    c.write_text(c.read_text() + '{"trial_id": "t2", "passed": false}\n')
    (root / gated_protocol["runs_dir"] / "LEADERBOARD.md").write_text("regenerated\n")
    _commit(root)
    check_frozen(gated_protocol)


def test_check_frozen_requires_tag(gated_protocol):
    git(gated_protocol["_root"], "tag", "-d", gated_protocol["freeze"]["tag"])
    with pytest.raises(RuntimeError, match=gated_protocol["freeze"]["tag"]):
        check_frozen(gated_protocol)


def test_check_frozen_rejects_rewritten_history(gated_protocol):
    git(gated_protocol["_root"], "reset", "-q", "--hard", "HEAD~1")  # drop the tagged commit from HEAD's history
    with pytest.raises(RuntimeError, match="rewritten"):
        check_frozen(gated_protocol)


def test_check_frozen_rejects_renamed_confirmation(gated_protocol):
    root = gated_protocol["_root"]
    c = root / gated_protocol["runs_dir"] / "confirmations.jsonl"
    c.write_text('{"trial_id": "t1", "passed": false}\n')
    _commit(root)
    git(root, "mv", str(c), str(c.with_name("old.jsonl")))
    _commit(root)
    with pytest.raises(RuntimeError, match="confirmations.jsonl"):
        check_frozen(gated_protocol)


def test_check_frozen_rejects_new_file_outside_allowed_paths(gated_protocol):
    (gated_protocol["_root"] / "numpy.py").write_text("raise SystemExit\n")  # would shadow numpy under python -m
    _commit(gated_protocol["_root"])
    with pytest.raises(RuntimeError, match="numpy.py"):
        check_frozen(gated_protocol)


def test_check_frozen_rejects_untracked_file_outside_allowed_paths(gated_protocol):
    (gated_protocol["_root"] / "sitecustomize.py").write_text("")
    with pytest.raises(RuntimeError, match="sitecustomize.py"):
        check_frozen(gated_protocol)


def test_check_frozen_allows_tests_and_ignored_names(gated_protocol):
    root = gated_protocol["_root"]
    (root / "tests").mkdir(exist_ok=True)
    (root / "tests" / "test_new.py").write_text("")
    (root / "data" / ".DS_Store").write_text("finder")
    _commit(root)
    check_frozen(gated_protocol)
