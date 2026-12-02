import json

import numpy as np
import pytest

from conftest import git
from qcnn.data import LABELS
from qexp.final import confirm, decision_text, evaluate, freeze, load_frozen
from qexp.holdout import freeze as freeze_holdout
from qexp.protocol import resolve, sha256_file
from qexp.loop import status
from qexp.trials import load_trials, merge_config, run_trial
from test_qexp_holdout import ROWS, _write


def commit(p, msg="x"):
    git(p["_root"], "add", "-A")
    git(p["_root"], "commit", "-qm", msg)


@pytest.fixture
def frozen(gated_protocol):
    """Two finished fast TF-IDF trials: the confirmation candidate frozen as cand, the other as baseline; all committed."""
    p = gated_protocol
    p["search"]["target"] = 0.0  # every finished trial is a confirmation candidate
    (resolve(p, p["trials"])).write_text(
        '[[batch]]\nid = 1\ncategory = "linear"\nhypothesis = "h"\n'
        '[[batch.trial]]\nid = "t01"\nfamily = "tfidf_lr"\nfeatures = "word"\n'
        '[[batch.trial]]\nid = "t02"\nfamily = "tfidf_lr"\nfeatures = "char"\n')
    for t in load_trials(resolve(p, p["trials"])):
        assert run_trial(merge_config(t, p), p, resolve(p, p["runs_dir"]) / t["id"])["status"] == "ok"
    best = status(p)["confirm_trial"]
    freeze(best, "cand", p)
    freeze("t02" if best == "t01" else "t01", "baseline", p)
    commit(p, "runs and frozen")
    return p


def test_freeze_records_everything(frozen):
    d = resolve(frozen, frozen["frozen_dir"]) / "cand"
    meta = json.loads((d / "FROZEN.json").read_text())
    assert meta["labels"] == LABELS and len(meta["thresholds"]) == 7 and meta["trial_id"] == status(frozen)["confirm_trial"]
    assert meta["thresholds"] == json.loads((resolve(frozen, frozen["runs_dir"]) / meta["trial_id"] / "thresholds.json").read_text())["final"]
    assert meta["artifacts"] and all(sha256_file(d / f) == h for f, h in meta["artifacts"].items())
    assert {"config", "config_hash", "preprocessing", "data_version", "protocol_sha256", "git_commit"} <= meta.keys()


def test_freeze_refuses_overwrite(frozen):
    with pytest.raises(FileExistsError):
        freeze(status(frozen)["confirm_trial"], "cand", frozen)


def test_load_frozen_detects_tampering(frozen):
    d = resolve(frozen, frozen["frozen_dir"]) / "cand"
    w = d / "model.joblib"
    b = bytearray(w.read_bytes()); b[-1] ^= 1; w.write_bytes(bytes(b))
    with pytest.raises(RuntimeError, match="model.joblib"):
        load_frozen(d)


def test_confirm_appends_and_caps(frozen):
    frozen["search"]["max_confirmations"] = 1
    trial = status(frozen)["confirm_trial"]
    r = confirm("cand", frozen)
    assert set(r) == {"name", "trial_id", "macro_f1", "passed"} and r["trial_id"] == trial
    lines = (resolve(frozen, frozen["runs_dir"]) / "confirmations.jsonl").read_text().splitlines()
    assert len(lines) == 1 and json.loads(lines[0])["trial_id"] == trial
    commit(frozen)
    with pytest.raises(RuntimeError, match="max_confirmations"):
        confirm("cand", frozen)


def test_confirm_requires_current_candidate(frozen):
    with pytest.raises(RuntimeError, match="confirm_trial"):
        confirm("baseline", frozen)


def test_confirm_refuses_uncommitted_confirmation(frozen):
    confirm("cand", frozen)
    with pytest.raises(RuntimeError, match="uncommitted"):
        confirm("cand", frozen)  # the previous confirmation must be committed first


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
    commit(frozen)
    r = evaluate("cand", ["baseline"], frozen)
    assert r["confirmations_used"] == 1 and r["first_confirmation"] == c["macro_f1"] and "post-selection" in r["post_selection_note"]


def test_evaluate_independent_uses_holdout(frozen, tmp_path_factory):
    d = tmp_path_factory.mktemp("holdout")
    _write(d / "examples.csv", ["response_id", "participant_id", "scenario_id", "text"], [r[:4] for r in ROWS])
    _write(d / "annotations.csv", ["response_id", "annotator", "labels"], [(r[0], a, r[4]) for a in ("A", "B") for r in ROWS])
    _write(d / "gold.csv", ["response_id", "labels"], [(r[0], r[4]) for r in ROWS])
    freeze_holdout(d, frozen)
    commit(frozen)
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


def _gate_inputs(p, macro=0.80, per_label=0.75, support=40, agree=0.9, diff_lo=0.02, cand_hit=0.6, null_hit=0.5,
                 recall_lo=0.96, fpr=0.03, signoff=True, parity="pass"):
    d = resolve(p, p["final_dir"]); d.mkdir(parents=True, exist_ok=True)
    per = {l: {"f1": per_label, "support": support, "precision": 0.8, "recall": 0.8} for l in LABELS}
    (d / "independent-report.json").write_text(json.dumps({"evidence": "independent", "candidate": "cand", "macro_f1": macro, "ci": [macro - 0.05, macro + 0.05],
        "per_label": per, "paired": {"shipped": {"diff": 0.1, "diff_ci": [diff_lo, 0.2]}}}))
    (resolve(p, p["holdout"]["agreement"])).parent.mkdir(parents=True, exist_ok=True)
    resolve(p, p["holdout"]["agreement"]).write_text(json.dumps({"macro_f1_a_vs_b": agree}))
    (d / "quiz-effect.json").write_text(json.dumps({"browser_parity": {"status": parity, "candidate": "cand"},
        "ranking": {"status": "ok", "candidate": "cand", "result": {"nullHitAt3": null_hit, "perModel": {"cand": {"hitAt3": cand_hit}}}}}))
    (d / "crisis-report.json").write_text(json.dumps({"test": {"recall": 1.0, "recall_ci": [recall_lo, 1.0], "fpr": fpr, "n_neg": 100}}))
    if signoff:
        resolve(p, p["production"]["crisis"]["signoff"]).write_text("approved by CAPS, 2026-12-01\n")


def test_gate_blocked_without_independent_report(fixture_protocol):
    from qexp.final import production_gate
    g = production_gate(fixture_protocol)
    assert all(g[k]["status"] == "blocked" for k in ("emotion_macro_f1", "emotion_ci_lower", "emotion_per_label", "emotion_support", "emotion_vs_shipped"))
    assert g["ready"] is False and (resolve(fixture_protocol, fixture_protocol["final_dir"]) / "production-gate.json").exists()


def test_gate_lowers_macro_target_when_agreement_low(fixture_protocol):
    from qexp.final import production_gate
    _gate_inputs(fixture_protocol, macro=0.68, agree=0.72)
    g = production_gate(fixture_protocol)
    assert g["emotion_macro_f1"]["status"] == "pass" and g["emotion_macro_f1"]["required"] == pytest.approx(0.67)


def test_gate_fails_per_label_floor(fixture_protocol):
    from qexp.final import production_gate
    _gate_inputs(fixture_protocol, per_label=0.55)
    g = production_gate(fixture_protocol)
    assert g["emotion_per_label"]["status"] == "fail" and g["ready"] is False


def test_gate_ready_when_all_pass(fixture_protocol):
    from qexp.final import production_gate
    _gate_inputs(fixture_protocol)
    g = production_gate(fixture_protocol)
    assert all(v["status"] == "pass" for k, v in g.items() if k != "ready") and g["ready"] is True


@pytest.mark.parametrize("kw,gate", [({"signoff": False}, "crisis_signoff"), ({"parity": "not_applicable"}, "browser_parity")])
def test_missing_signoff_or_parity_blocks(fixture_protocol, kw, gate):
    from qexp.final import production_gate
    _gate_inputs(fixture_protocol, **kw)
    g = production_gate(fixture_protocol)
    assert g[gate]["status"] == "blocked" and g["ready"] is False


def test_holdout_evaluation_never_writes_embedding_cache(gated_protocol, tmp_path_factory, monkeypatch):
    import hashlib
    import numpy as np
    import qexp.models as models
    from qexp.audit import row_id
    monkeypatch.setattr(models, "_embed", lambda texts, m, r: np.array([[b / 255 for b in hashlib.sha256(t.encode()).digest()[:8]] for t in texts]))
    p = gated_protocol
    resolve(p, p["trials"]).write_text('[[batch]]\nid = 1\ncategory = "encoder"\nhypothesis = "h"\n'
                                       '[[batch.trial]]\nid = "e1"\nfamily = "encoder_lr"\n'
                                       '[[batch.trial]]\nid = "t2"\nfamily = "tfidf_lr"\nfeatures = "word"\n')
    for t in load_trials(resolve(p, p["trials"])):
        assert run_trial(merge_config(t, p), p, resolve(p, p["runs_dir"]) / t["id"])["status"] == "ok"
    freeze("e1", "cand", p)
    freeze("t2", "baseline", p)
    d = tmp_path_factory.mktemp("holdout")
    _write(d / "examples.csv", ["response_id", "participant_id", "scenario_id", "text"], [r[:4] for r in ROWS])
    _write(d / "annotations.csv", ["response_id", "annotator", "labels"], [(r[0], a, r[4]) for a in ("A", "B") for r in ROWS])
    _write(d / "gold.csv", ["response_id", "labels"], [(r[0], r[4]) for r in ROWS])
    freeze_holdout(d, p)
    commit(p)
    cache = next(resolve(p, "experiments/cache").glob("emb-*.npz"))
    before = cache.read_bytes()
    evaluate("cand", ["baseline"], p, holdout=d)
    assert cache.read_bytes() == before
    assert not {row_id(r[3]) for r in ROWS} & set(np.load(cache)["ids"].tolist())
