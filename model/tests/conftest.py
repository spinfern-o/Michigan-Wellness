import shutil
import subprocess
from pathlib import Path

import pytest

from qexp.protocol import load_protocol, sha256_file

FIX = Path(__file__).parent / "fixtures"


@pytest.fixture
def fixture_protocol(tmp_path, cnn_ckpt):
    """The repo protocol, rooted in tmp_path, with tiny fixture data under the repo's file names
    and a tiny TextCNN at reproduce.checkpoint (its sha256 filled in)."""
    p = load_protocol()
    ck = tmp_path / p["reproduce"]["checkpoint"]
    ck.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(cnn_ckpt, ck)
    p["reproduce"]["checkpoint_sha256"] = sha256_file(ck)
    data = tmp_path / "data"
    data.mkdir()
    for src, key in ((FIX / "umich_emotion_seed.csv", "seed_csv"), (FIX / "qexp" / "dev.csv", "dev_csv"),
                     (FIX / "qexp" / "bench.csv", "benchmark_csv")):
        shutil.copy(src, tmp_path / p["data"][key])
    p["_root"] = tmp_path
    p["dev_protocol"]["folds"] = 3
    p["final"]["bootstrap_resamples"] = 200
    p["search"]["max_trials"] = 8
    p["production"]["crisis"]["accepted_external"] = []  # tests set their own; the live list is an owner decision
    p["crisis"]["checkpoint"] = "checkpoints/crisis.pt"  # tests build a tiny CNN here; the live checkpoint is the promoted head
    git(tmp_path, "init", "-q")
    git(tmp_path, "add", "-A")
    git(tmp_path, "commit", "-qm", "fixture")
    return p


def git(root, *args) -> str:
    """git with a fixed identity, for fixture repos."""
    return subprocess.run(["git", "-c", "user.email=t@t", "-c", "user.name=t", *args], cwd=root,
                          check=True, capture_output=True, text=True).stdout


@pytest.fixture
def cnn_ckpt(tmp_path):
    """A tiny untrained TextCNN checkpoint plus vocab, saved the way tests/test_finetune.py::ckpt does."""
    import torch
    from qcnn.data import LABELS, load_emotion_seed
    from qcnn.model import TextCNN, save_ckpt
    from qcnn.tokenize import Vocab
    d = tmp_path / "ck"
    d.mkdir()
    torch.manual_seed(13)
    vocab = Vocab.build((t for t, _ in load_emotion_seed(FIX / "umich_emotion_seed.csv", "train")), min_count=1)
    vocab.save(d / "vocab.json")
    save_ckpt(TextCNN(len(vocab.tokens), len(LABELS)), d / "emotion_ft.pt", LABELS, d / "vocab.json")
    return d / "emotion_ft.pt"


@pytest.fixture
def gated_protocol(fixture_protocol):
    """fixture_protocol after the audit and a recorded reproduction, committed and tagged: every run-batch gate passes."""
    import json
    from qexp.audit import build_manifest, write_groups
    from qexp.protocol import PROTOCOL, resolve
    p, root = fixture_protocol, fixture_protocol["_root"]
    resolve(p, p["data"]["manifest"]).write_text(json.dumps(build_manifest(p), indent=2))
    write_groups(p)
    base = resolve(p, p["runs_dir"]) / "baseline"
    base.mkdir(parents=True)
    r = {"measured": 0.4, "historical": 0.5, "delta": -0.1, "match": False}
    (base / "reproduce.json").write_text(json.dumps({"cnn": r, "tfidf": r, "cnn_retrained": r}))
    (base / "DISCREPANCY.md").write_text("fixture\n")
    (root / "experiments").mkdir(exist_ok=True)
    (root / "experiments" / "protocol.toml").write_text(PROTOCOL.read_text())
    (root / p["trials"]).write_text("")
    for name in (".gitignore", p["lock"]):  # mirror the real repo: ignored caches/locks and the pinned environment
        shutil.copy(PROTOCOL.parent.parent / name, root / name)
    git(root, "add", "-A")
    git(root, "commit", "-qm", "gated")
    git(root, "tag", p["freeze"]["tag"])
    return p


def pytest_configure(config):
    config.addinivalue_line("markers", "real_frozen: run the gate's real check_frozen instead of the clean stub")
