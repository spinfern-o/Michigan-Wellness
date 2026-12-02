import json

import numpy as np
import pytest

from conftest import git
from qcnn.data import LABELS
from qexp.final import confirm, decision_text, evaluate, freeze, load_frozen
from qexp.holdout import freeze as freeze_holdout
from qexp.protocol import resolve, sha256_file
from qexp.trials import load_trials, merge_config, run_trial
from test_qexp_holdout import ROWS, _write


@pytest.fixture
def frozen(gated_protocol):
    """Two finished fast TF-IDF trials, frozen as cand and baseline."""
    p = gated_protocol
    (resolve(p, p["trials"])).write_text(
        '[[batch]]\nid = 1\ncategory = "linear"\nhypothesis = "h"\n'
        '[[batch.trial]]\nid = "t01"\nfamily = "tfidf_lr"\nfeatures = "word"\n'
        '[[batch.trial]]\nid = "t02"\nfamily = "tfidf_lr"\nfeatures = "char"\n')
    for t in load_trials(resolve(p, p["trials"])):
        assert run_trial(merge_config(t, p), p, resolve(p, p["runs_dir"]) / t["id"])["status"] == "ok"
    freeze("t01", "cand", p)
    freeze("t02", "baseline", p)
    return p


def test_freeze_records_everything(frozen):
    d = resolve(frozen, frozen["frozen_dir"]) / "cand"
    meta = json.loads((d / "FROZEN.json").read_text())
    assert meta["labels"] == LABELS and len(meta["thresholds"]) == 7 and meta["trial_id"] == "t01"
    assert meta["thresholds"] == json.loads((resolve(frozen, frozen["runs_dir"]) / "t01" / "thresholds.json").read_text())["final"]
    assert meta["artifacts"] and all(sha256_file(d / f) == h for f, h in meta["artifacts"].items())
    assert {"config", "config_hash", "preprocessing", "data_version", "protocol_sha256", "git_commit"} <= meta.keys()


def test_freeze_refuses_overwrite(frozen):
    with pytest.raises(FileExistsError):
        freeze("t01", "cand", frozen)


def test_load_frozen_detects_tampering(frozen):
    d = resolve(frozen, frozen["frozen_dir"]) / "cand"
    w = d / "model.joblib"
    b = bytearray(w.read_bytes()); b[-1] ^= 1; w.write_bytes(bytes(b))
    with pytest.raises(RuntimeError, match="model.joblib"):
        load_frozen(d)


def test_confirm_appends_and_caps(frozen):
    for _ in range(frozen["search"]["max_confirmations"]):
        r = confirm("cand", frozen)
        assert set(r) == {"name", "trial_id", "macro_f1", "passed"}
    lines = (resolve(frozen, frozen["runs_dir"]) / "confirmations.jsonl").read_text().splitlines()
    assert len(lines) == frozen["search"]["max_confirmations"] and json.loads(lines[0])["trial_id"] == "t01"
    with pytest.raises(RuntimeError, match="max_confirmations"):
        confirm("cand", frozen)


def test_evaluate_synthetic_without_holdout(frozen):
    r = evaluate("cand", ["baseline"], frozen)
    assert r["evidence"] == "synthetic" and r["n"] == 14
    assert "Performance on real student responses remains unverified" in r["decision"]
    assert set(r["per_label"]["joy"]) == {"f1", "support", "precision", "recall"}
    assert set(r["paired"]["baseline"]) == {"diff", "diff_ci"} and "baseline" in r["baselines"]
    assert (resolve(frozen, frozen["final_dir"]) / "synthetic-report.json").exists()


def test_evaluate_runs_once(frozen):
    evaluate("cand", ["baseline"], frozen)
    with pytest.raises(RuntimeError, match="already"):
        evaluate("cand", ["baseline"], frozen)


def test_evaluate_ignores_environment(frozen, monkeypatch):
    monkeypatch.setenv("QEXP_HOLDOUT_DIR", "/somewhere")
    assert evaluate("cand", ["baseline"], frozen)["evidence"] == "synthetic"


def test_synthetic_report_records_confirmations(frozen):
    c = confirm("cand", frozen)
    r = evaluate("cand", ["baseline"], frozen)
    assert r["confirmations_used"] == 1 and r["first_confirmation"] == c["macro_f1"] and "post-selection" in r["post_selection_note"]


def test_evaluate_independent_uses_holdout(frozen, tmp_path_factory):
    d = tmp_path_factory.mktemp("holdout")
    _write(d / "examples.csv", ["response_id", "participant_id", "scenario_id", "text"], [r[:4] for r in ROWS])
    _write(d / "annotations.csv", ["response_id", "annotator", "labels"], [(r[0], a, r[4]) for a in ("A", "B") for r in ROWS])
    _write(d / "gold.csv", ["response_id", "labels"], [(r[0], r[4]) for r in ROWS])
    freeze_holdout(d, frozen)
    r = evaluate("cand", ["baseline"], frozen, holdout=d)
    assert r["evidence"] == "independent" and r["n"] == 6
    assert (resolve(frozen, frozen["final_dir"]) / "independent-report.json").exists()


def test_decision_flags_interval_below_target():
    t = decision_text({"macro_f1": 0.87, "ci": [0.80, 0.92], "evidence": "independent"}, 0.85)
    assert "interval extends below 0.85" in t


def test_decision_below_target_says_inspect_errors():
    t = decision_text({"macro_f1": 0.70, "ci": [0.60, 0.80], "evidence": "independent"}, 0.85)
    assert "inspect dominant errors" in t and "interval extends" not in t


def test_scores_per_scenario_with_no_token_rule(frozen, tmp_path):
    from qexp.final import scores
    (tmp_path / "in.json").write_text(json.dumps({"s1": "i am so happy today", "s2": "   "}))
    out = json.loads(scores("cand", tmp_path / "in.json", tmp_path / "out.json", frozen).read_text())
    assert list(out) == ["s1", "s2"] and list(out["s1"]) == LABELS
    assert sum(out["s1"].values()) > 0 and all(v == 0 for v in out["s2"].values())
