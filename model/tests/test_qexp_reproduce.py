import json
from pathlib import Path

import pytest

import qexp.reproduce as rp
from qexp.protocol import resolve, sha256_file
from qexp.reproduce import compare, reproduce, reproduce_gate


def test_compare_rounds_to_declared_decimals():
    assert compare(0.48842, 0.488, 3)["match"] and not compare(0.4889, 0.488, 3)["match"]
    assert compare(0.687, 0.685, 3)["delta"] == pytest.approx(0.002)


def test_reproduce_record_and_gate(fixture_protocol):  # conftest: tiny TextCNN at checkpoints/emotion_ft.pt, its sha in reproduce.checkpoint_sha256
    rec = reproduce(fixture_protocol, retrain=False)
    assert {"provenance", "inputs", "commands", "cnn", "tfidf"} <= rec.keys()
    assert rec["inputs"][str(resolve(fixture_protocol, fixture_protocol["data"]["benchmark_csv"]))]
    with pytest.raises(RuntimeError, match="DISCREPANCY"):
        reproduce_gate(fixture_protocol)   # fixture numbers never match 0.488/0.685


def test_checkpoint_hash_mismatch_refused(fixture_protocol):
    fixture_protocol["reproduce"]["checkpoint_sha256"] = "0" * 64
    with pytest.raises(RuntimeError, match="emotion_ft.pt"):
        reproduce(fixture_protocol, retrain=False)


def test_gate_requires_retrain_record(fixture_protocol):
    reproduce(fixture_protocol, retrain=False)
    (resolve(fixture_protocol, fixture_protocol["runs_dir"]) / "baseline" / "DISCREPANCY.md").write_text("x")
    with pytest.raises(RuntimeError, match="retrain"):
        reproduce_gate(fixture_protocol)


def test_retrain_writes_only_under_retrain_dir(fixture_protocol, cnn_ckpt, monkeypatch):
    root = fixture_protocol["_root"]
    cache = resolve(fixture_protocol, fixture_protocol["data"]["goemotions_dir"])
    cache.mkdir()
    (cache / "x.txt").write_text("x")
    fixture_protocol["external_sha256"] = {"x.txt": sha256_file(cache / "x.txt")}
    calls = []

    def fake_train(argv):
        calls.append(argv)

    def fake_finetune(argv):
        calls.append(argv)
        out = Path(argv[argv.index("--ckpt-out") + 1])
        out.write_bytes(cnn_ckpt.read_bytes())

    monkeypatch.setattr(rp, "train_main", fake_train)
    monkeypatch.setattr(rp, "finetune_main", fake_finetune)
    rec = reproduce(fixture_protocol, retrain=True)
    r_dir = resolve(fixture_protocol, fixture_protocol["reproduce"]["retrain_dir"]).resolve()
    for argv in calls:
        assert "--device" in argv and argv[argv.index("--device") + 1] == "cpu"
        for flag in ("--out", "--metrics", "--ckpt-out", "--ckpt-in"):
            if flag in argv:
                arg = Path(argv[argv.index(flag) + 1]).resolve()
                assert arg == r_dir or r_dir in arg.parents
    assert rec["cnn_retrained"]["checkpoint_sha256"] == sha256_file(r_dir / "emotion_ft.pt")
    assert (root / "checkpoints" / "emotion_ft.pt").read_bytes() == cnn_ckpt.read_bytes()  # historical checkpoint untouched


def test_retrain_refuses_bad_external_hash(fixture_protocol):
    fixture_protocol["external_sha256"] = {"x.txt": "0" * 64}
    with pytest.raises(RuntimeError, match="x.txt"):
        reproduce(fixture_protocol, retrain=True)


def test_plain_run_keeps_existing_retrain_record(fixture_protocol):
    out = resolve(fixture_protocol, fixture_protocol["runs_dir"]) / "baseline"
    out.mkdir(parents=True)
    (out / "reproduce.json").write_text(json.dumps({"cnn_retrained": {"measured": 0.5}, "commands": {"retrain": ["x"]}}))
    rec = reproduce(fixture_protocol, retrain=False)
    assert rec["cnn_retrained"] == {"measured": 0.5}
