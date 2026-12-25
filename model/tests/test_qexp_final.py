import hashlib
import json

import numpy as np
import pytest

from conftest import git
from qcnn.data import LABELS
from qexp.crisis import wilson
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


import hashlib
CK_BYTES = b"fixture crisis checkpoint"  # written to crisis.checkpoint by _gate_inputs
CK_SHA = hashlib.sha256(CK_BYTES).hexdigest()


@pytest.fixture(autouse=True)
def _frozen_ok(request, monkeypatch):
    """The fixture protocol repo has no freeze tag, so the gate's protocol_frozen check is stubbed clean, unless a test
    asks for the real one with @pytest.mark.real_frozen."""
    if "real_frozen" not in request.keywords:
        import qexp.final
        monkeypatch.setattr(qexp.final, "check_frozen", lambda p: None)


def _gate_inputs(p, macro=0.80, per_label=0.75, support=40, agree=0.9, diff_lo=0.02, cand_hit=0.6, null_hit=0.5,
                 recall_lo=0.96, fpr=0.03, signoff=True, parity="pass", precision=0.90, probe=0.05):
    d = resolve(p, p["final_dir"]); d.mkdir(parents=True, exist_ok=True)
    per = {l: {"f1": per_label, "support": support, "precision": precision, "recall": 0.8} for l in LABELS}
    (d / "independent-report.json").write_text(json.dumps({"evidence": "independent", "candidate": "cand", "macro_f1": macro, "ci": [macro - 0.05, macro + 0.05],
        "per_label": per, "paired": {"shipped": {"diff": 0.1, "diff_ci": [diff_lo, 0.2]}}}))
    (resolve(p, p["holdout"]["agreement"])).parent.mkdir(parents=True, exist_ok=True)
    resolve(p, p["holdout"]["agreement"]).write_text(json.dumps({"macro_f1_a_vs_b": agree}))
    (d / "quiz-effect.json").write_text(json.dumps({"browser_parity": {"status": parity, "candidate": "cand"},
        "ranking": {"status": "ok", "candidate": "cand", "result": {"nullHitAt3": null_hit, "perModel": {"cand": {"hitAt3": cand_hit}}}}}))
    ck = resolve(p, p["crisis"]["checkpoint"]); ck.parent.mkdir(parents=True, exist_ok=True); ck.write_bytes(CK_BYTES)
    cri = {"checkpoint_sha256": CK_SHA, "test": {"recall": 1.0, "recall_ci": [recall_lo, 1.0], "fpr": fpr, "n_neg": 100}}
    if probe is not None:
        for key in ("seed_csv", "dev_csv"):  # 600 probe rows, so rates such as 0.11 are exact; the gate counts these rows
            resolve(p, p["data"][key]).write_text("text,labels,split\n" + "".join(f"probe row {key} {i},joy,train\n" for i in range(300)))
        cri["probe"] = {"count": round(probe * 600), "n": 600, "rate": round(probe * 600) / 600,
                        "sources": [p["data"]["seed_csv"], p["data"]["dev_csv"]]}
    (d / "crisis-report.json").write_text(json.dumps(cri))
    if signoff:
        resolve(p, p["production"]["crisis"]["signoff"]).write_text(f"# approved by CAPS, 2026-12-01\nsignoff: crisis-model {CK_SHA}\n")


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
    assert all(v["status"] == ("report" if k == "crisis_fpr" else "pass") for k, v in g.items() if k not in ("ready", "waivers")) and g["ready"] is True and g["waivers"] == []


WAIVED = ("emotion_macro_f1", "emotion_ci_lower", "emotion_per_label", "emotion_support", "emotion_per_label_precision",
          "emotion_vs_shipped", "ranking_non_inferior")


def _no_student_evidence(p, waiver_line="waive: emotion-holdout", bundle=True):
    d = resolve(p, p["final_dir"])
    (d / "independent-report.json").unlink()
    q = json.loads((d / "quiz-effect.json").read_text()); q.pop("ranking")
    if bundle:  # the waived path ties parity to the served bundle's hashes
        b = resolve(p, p["browser"]["bundle_dir"]); b.mkdir(parents=True, exist_ok=True); (b / "meta.json").write_text("{}")
        q["browser_parity"]["bundle_sha256"] = {"meta.json": hashlib.sha256(b"{}").hexdigest()}
    (d / "quiz-effect.json").write_text(json.dumps(q))
    f = resolve(p, p["production"]["crisis"]["signoff"])
    f.write_text(f.read_text() + (waiver_line + "\n" if waiver_line else ""))


def test_caps_waiver_clears_missing_student_evidence(fixture_protocol):
    from qexp.final import production_gate
    _gate_inputs(fixture_protocol)
    _no_student_evidence(fixture_protocol)
    g = production_gate(fixture_protocol)
    assert all(g[k]["status"] == "waived" for k in WAIVED)
    assert g["browser_parity"]["status"] == "pass" and g["crisis_signoff"]["status"] == "pass"
    assert g["waivers"] == ["emotion-holdout"] and g["ready"] is True


@pytest.mark.parametrize("case", ["malformed_report", "malformed_ranking"])
def test_waiver_never_hides_present_but_broken_evidence(fixture_protocol, case):
    from qexp.final import production_gate
    p = fixture_protocol
    _gate_inputs(p)
    _no_student_evidence(p)
    d = resolve(p, p["final_dir"])
    if case == "malformed_report":  # 6 of 7 labels, low precision: evidence exists, so it must block, not be waived
        per = {l: {"f1": 0.9, "support": 40, "precision": 0.30, "recall": 0.8} for l in LABELS[:6]}
        (d / "independent-report.json").write_text(json.dumps({"evidence": "independent", "candidate": "cand", "macro_f1": 0.9,
                                                               "ci": [0.85, 0.95], "per_label": per}))
    else:
        q = json.loads((d / "quiz-effect.json").read_text())
        q["ranking"] = {"status": "ok", "candidate": "cand", "result": {"nullHitAt3": "x", "perModel": {"cand": {"hitAt3": 0.6}}}}
        (d / "quiz-effect.json").write_text(json.dumps(q))
    g = production_gate(p)
    broken = ("emotion_per_label", "emotion_support", "emotion_per_label_precision") if case == "malformed_report" else ("ranking_non_inferior",)
    assert all(g[k]["status"] == "blocked" for k in broken) and g["ready"] is False


@pytest.mark.parametrize("tamper", ["no_hashes", "stale", "partial"])
def test_waived_parity_needs_matching_bundle_hashes(fixture_protocol, tamper):
    from qexp.final import production_gate
    _gate_inputs(fixture_protocol)
    _no_student_evidence(fixture_protocol, bundle=tamper != "no_hashes")
    if tamper == "stale":
        (resolve(fixture_protocol, fixture_protocol["browser"]["bundle_dir"]) / "meta.json").write_text('{"x": 1}')
    if tamper == "partial":  # a served file the hashes do not cover
        (resolve(fixture_protocol, fixture_protocol["browser"]["bundle_dir"]) / "crisis.onnx").write_bytes(b"x")
    g = production_gate(fixture_protocol)
    assert g["browser_parity"]["status"] == "blocked" and g["ready"] is False


@pytest.mark.parametrize("line", [None, "waive: emotion-holdout-x", "# waive: emotion-holdout", "waive: emotion"])
def test_only_the_exact_waiver_line_counts(fixture_protocol, line):
    from qexp.final import production_gate
    _gate_inputs(fixture_protocol)
    _no_student_evidence(fixture_protocol, line)
    g = production_gate(fixture_protocol)
    assert not any(g[k]["status"] == "waived" for k in WAIVED) and g["ready"] is False


def test_waiver_never_turns_a_fail_into_waived(fixture_protocol):
    from qexp.final import production_gate
    _gate_inputs(fixture_protocol, macro=0.50)
    f = resolve(fixture_protocol, fixture_protocol["production"]["crisis"]["signoff"])
    f.write_text(f.read_text() + "waive: emotion-holdout\n")
    g = production_gate(fixture_protocol)
    assert g["emotion_macro_f1"]["status"] == "fail" and g["ready"] is False


def test_waiver_does_not_cover_crisis(fixture_protocol):
    from qexp.final import production_gate
    _gate_inputs(fixture_protocol, signoff=False)
    resolve(fixture_protocol, fixture_protocol["production"]["crisis"]["signoff"]).write_text("waive: emotion-holdout\n")
    _no_student_evidence(fixture_protocol, None)
    g = production_gate(fixture_protocol)
    assert g["crisis_signoff"]["status"] == "blocked" and g["ready"] is False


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
    assert not {models.cache_key(r[3]) for r in ROWS} & set(np.load(cache)["ids"].tolist())


def _external(p, sources, k, n, fpr=0.0, acc=None):
    d = resolve(p, p["final_dir"]) / "crisis-report.json"
    r = json.loads(d.read_text())
    grp = {"n_pos": n, "n_neg": 100, "recall": k / n, "recall_ci": list(wilson(k, n, 0.95)), "fpr": fpr, "fpr_ci": [0.0, 0.04]}
    r["external"] = {"by_source": {s: {} for s in sources}, "accepted": acc if acc is not None else None, "group": grp}
    d.write_text(json.dumps(r))
    return grp


def test_gate_ignores_unaccepted_external(fixture_protocol):
    from qexp.final import production_gate
    _gate_inputs(fixture_protocol)
    _external(fixture_protocol, ["x"], 300, 300, acc={"sources": ["x"], "group": {"recall_ci": [0.99, 1.0], "fpr": 0.0}})
    g = production_gate(fixture_protocol)
    assert g["crisis_recall"]["value"] == 0.96 and "not counted" in g["crisis_recall"]["note"]


def test_gate_uses_accepted_external_and_explains_shortfall(fixture_protocol):
    from qexp.final import production_gate
    p = fixture_protocol
    p["production"]["crisis"]["accepted_external"] = ["x"]
    _gate_inputs(p)
    resolve(p, p["production"]["crisis"]["signoff"]).write_text("# CAPS reviewed the Reddit set\naccept: x\n")
    grp = {"n_pos": 10, "n_neg": 100, "recall": 1.0, "recall_ci": list(wilson(10, 10, 0.95)), "fpr": 0.02, "fpr_ci": [0.0, 0.07]}
    _external(p, ["x"], 10, 10, acc={"sources": ["x"], "group": grp})
    g = production_gate(p)
    assert g["crisis_recall"]["status"] == "fail" and g["crisis_recall"]["value"] == grp["recall_ci"][0]
    assert "external" in g["crisis_recall"]["note"] and "at least 16 positives" in g["crisis_recall"]["note"]  # wilson(16,16)[0] >= 0.80
    assert g["crisis_fpr"]["value"] == 0.02


@pytest.mark.parametrize("case", ["stale", "no_block", "unsigned"])
def test_gate_blocks_on_stale_or_unsigned_external(fixture_protocol, case):
    from qexp.final import production_gate
    p = fixture_protocol
    p["production"]["crisis"]["accepted_external"] = ["x"]
    _gate_inputs(p)
    good = {"n_pos": 300, "n_neg": 100, "recall": 1.0, "recall_ci": [0.99, 1.0], "fpr": 0.0, "fpr_ci": [0.0, 0.04]}
    resolve(p, p["production"]["crisis"]["signoff"]).write_text(
        "approved by CAPS\n" if case == "unsigned" else "accept: x\n")
    if case != "no_block":
        _external(p, ["y" if case == "stale" else "x"], 300, 300, acc={"sources": ["y" if case == "stale" else "x"], "group": good})
    g = production_gate(p)
    assert g["crisis_recall"]["status"] == "blocked" and g["crisis_fpr"]["value"] is None  # fpr is report-only: withheld, not counted


@pytest.mark.parametrize("sha,ok", [("a" * 64, True), ("b" * 64, False), (None, False)])
def test_gate_blocks_external_not_scored_on_pinned_heldout(fixture_protocol, sha, ok):
    from qexp.final import production_gate
    p = fixture_protocol
    p["production"]["crisis"]["accepted_external"] = ["x"]
    p["crisis"].setdefault("external", {})["x"] = {"heldout_sha256": "a" * 64}
    _gate_inputs(p)
    resolve(p, p["production"]["crisis"]["signoff"]).write_text("accept: x\n")
    good = {"n_pos": 300, "n_neg": 100, "recall": 1.0, "recall_ci": [0.99, 1.0], "fpr": 0.0, "fpr_ci": [0.0, 0.04]}
    _external(p, ["x"], 300, 300, acc={"sources": ["x"], "group": good})
    d = resolve(p, p["final_dir"]) / "crisis-report.json"
    r = json.loads(d.read_text())
    if sha:
        r["external"]["sha256"] = sha
    d.write_text(json.dumps(r))
    g = production_gate(p)
    assert (g["crisis_recall"]["status"] == "pass") == ok
    if not ok:
        assert g["crisis_recall"]["status"] == "blocked" and "held-out" in g["crisis_recall"]["note"]


@pytest.mark.parametrize("slug,text", [("x", "CAPS does NOT accept x\n"), ("a", "approved by CAPS\n"), ("x", "accept: xy\n"),
                                       ("x", "# accept: x\n")])
def test_gate_signoff_needs_whole_accept_line(fixture_protocol, slug, text):
    from qexp.final import production_gate
    p = fixture_protocol
    p["production"]["crisis"]["accepted_external"] = [slug]
    _gate_inputs(p)
    resolve(p, p["production"]["crisis"]["signoff"]).write_text(text)
    good = {"n_pos": 300, "n_neg": 100, "recall": 1.0, "recall_ci": [0.99, 1.0], "fpr": 0.0, "fpr_ci": [0.0, 0.04]}
    _external(p, [slug], 300, 300, acc={"sources": [slug], "group": good})
    g = production_gate(p)
    assert g["crisis_recall"]["status"] == "blocked" and "accept: " in g["crisis_recall"]["note"]


def test_gate_shortfall_n_is_computed_from_ci(fixture_protocol):
    from qexp.final import production_gate
    p = fixture_protocol
    p["final"]["ci"] = 0.90
    _gate_inputs(p, recall_lo=0.70)
    note = production_gate(p)["crisis_recall"]["note"]
    assert "at least 11 positives" in note  # at ci 0.90 and the 0.80 bar


@pytest.mark.parametrize("text,status", [
    ("CAPS sign-offs\naccept: reddit-cssrs\n", "blocked"),           # a dataset accept is not a model sign-off
    ("approved by CAPS\n", "blocked"),                                # any non-empty file used to pass
    (f"signoff: crisis-model {'cd' * 32}\n", "blocked"),             # stale or wrong checkpoint sha
    (f"# signoff: crisis-model {CK_SHA}\n", "blocked"),
    (f"accept: reddit-cssrs\nsignoff: crisis-model {CK_SHA}  \n", "pass"),      # trailing spaces only
])
def test_crisis_signoff_needs_model_line_for_reported_checkpoint(fixture_protocol, text, status):
    from qexp.final import production_gate
    p = fixture_protocol
    _gate_inputs(p)
    resolve(p, p["production"]["crisis"]["signoff"]).write_text(text)
    g = production_gate(p)["crisis_signoff"]
    assert g["status"] == status
    if status == "blocked":
        assert "signoff: crisis-model" in g["note"]
    else:
        assert g["value"] == p["production"]["crisis"]["signoff"] and not g["value"].startswith("/")


@pytest.mark.parametrize("k,n", [(136, 280), (150, 300)])
def test_gate_shortfall_note_counts_misses_when_sample_is_large_enough(fixture_protocol, k, n):
    from qexp.final import production_gate
    p = fixture_protocol
    p["production"]["crisis"]["accepted_external"] = ["x"]
    _gate_inputs(p)
    resolve(p, p["production"]["crisis"]["signoff"]).write_text("accept: x\n")
    grp = {"n_pos": n, "n_neg": 99, "recall": k / n, "recall_ci": list(wilson(k, n, 0.95)), "fpr": 0.3, "fpr_ci": [0.2, 0.4]}
    _external(p, ["x"], k, n, acc={"sources": ["x"], "group": grp})
    note = production_gate(p)["crisis_recall"]["note"]
    assert f"{n - k} of {n} positives missed" in note and "at least" not in note


SIGN = f"signoff: crisis-model {CK_SHA}"


@pytest.mark.parametrize("text", [
    f"<!--\n{SIGN}\n-->\n",                        # inside a multi-line HTML comment
    f"```\n{SIGN}\n```\n",                         # inside a code fence
    f"{SIGN}\u2028\n",
    f"{SIGN}\nCAPS approved\n",                     # any free-text line poisons the file
    f"\t{SIGN}\n",                                  # only ASCII spaces and \r are stripped
    f"{SIGN.upper()}\n",
    f"    {SIGN}\n",                                # indented: Markdown renders it as a code example
])
def test_signoff_file_with_any_unknown_line_fails_closed(fixture_protocol, text):
    from qexp.final import production_gate
    p = fixture_protocol
    p["production"]["crisis"]["accepted_external"] = ["x"]
    _gate_inputs(p)
    good = {"n_pos": 300, "n_neg": 100, "recall": 1.0, "recall_ci": [0.99, 1.0], "fpr": 0.0, "fpr_ci": [0.0, 0.04]}
    _external(p, ["x"], 300, 300, acc={"sources": ["x"], "group": good})
    resolve(p, p["production"]["crisis"]["signoff"]).write_text("accept: x\n" + text)
    g = production_gate(p)
    for k in ("crisis_signoff", "crisis_recall"):
        assert g[k]["status"] == "blocked" and "nothing in it counts" in g[k]["note"], k
    assert g["crisis_fpr"]["value"] is None and "nothing in it counts" in g["crisis_fpr"]["note"]


def test_signoff_file_accepts_comments_blanks_crlf_and_spaces(fixture_protocol):
    from qexp.final import production_gate
    p = fixture_protocol
    p["production"]["crisis"]["accepted_external"] = ["x"]
    _gate_inputs(p)
    good = {"n_pos": 300, "n_neg": 100, "recall": 1.0, "recall_ci": [0.99, 1.0], "fpr": 0.0, "fpr_ci": [0.0, 0.04]}
    _external(p, ["x"], 300, 300, acc={"sources": ["x"], "group": good})
    resolve(p, p["production"]["crisis"]["signoff"]).write_bytes(f"# CAPS\r\n\r\naccept: x  \r\n{SIGN}\r\n".encode())
    g = production_gate(p)
    assert g["crisis_signoff"]["status"] == "pass" and g["crisis_recall"]["status"] == "pass"


def test_signoff_lone_cr_is_not_a_line_break(fixture_protocol):
    # "# note\rsignoff: ..." is one comment line, as with U+2028: the sign-off inside it does not count
    from qexp.final import production_gate
    p = fixture_protocol
    _gate_inputs(p)
    resolve(p, p["production"]["crisis"]["signoff"]).write_bytes(f"# note\r{SIGN}\n".encode())
    assert production_gate(p)["crisis_signoff"]["status"] == "blocked"


def test_signoff_invalid_utf8_blocks_instead_of_crashing(fixture_protocol):
    from qexp.final import production_gate
    p = fixture_protocol
    _gate_inputs(p)
    resolve(p, p["production"]["crisis"]["signoff"]).write_bytes(f"{SIGN}\n".encode() + b"\xff\n")
    g = production_gate(p)
    assert g["crisis_signoff"]["status"] == "blocked" and "not UTF-8" in g["crisis_signoff"]["note"]


def test_signoff_blocks_when_checkpoint_changed_since_report(fixture_protocol):
    from qexp.final import production_gate
    p = fixture_protocol
    _gate_inputs(p)
    assert production_gate(p)["crisis_signoff"]["status"] == "pass"
    resolve(p, p["crisis"]["checkpoint"]).write_bytes(CK_BYTES + b" retrained")
    g = production_gate(p)["crisis_signoff"]
    assert g["status"] == "blocked" and "rerun python -m qexp.crisis" in g["note"]


def test_signoff_blocks_on_malformed_report_sha(fixture_protocol):
    from qexp.final import production_gate
    p = fixture_protocol
    _gate_inputs(p)
    d = resolve(p, p["final_dir"]) / "crisis-report.json"
    r = json.loads(d.read_text()); r["checkpoint_sha256"] = CK_SHA.upper(); d.write_text(json.dumps(r))
    resolve(p, p["production"]["crisis"]["signoff"]).write_text(f"signoff: crisis-model {CK_SHA}\n")
    assert production_gate(p)["crisis_signoff"]["status"] == "blocked"


def test_signoff_note_when_report_missing(fixture_protocol):
    from qexp.final import production_gate
    p = fixture_protocol
    _gate_inputs(p)
    (resolve(p, p["final_dir"]) / "crisis-report.json").unlink()
    g = production_gate(p)["crisis_signoff"]
    assert g["status"] == "blocked" and "None" not in g["note"] and "crisis-report.json missing" in g["note"]


def test_signoff_after_u2028_in_a_comment_does_not_count(fixture_protocol):
    from qexp.final import production_gate
    p = fixture_protocol
    _gate_inputs(p)
    resolve(p, p["production"]["crisis"]["signoff"]).write_text(f"# note\u2028{SIGN}\n")  # one comment line: split on \n only
    g = production_gate(p)["crisis_signoff"]
    assert g["status"] == "blocked" and "needs a line" in g["note"]



# --- CAPS gate decisions, 2026-12-22 ---

@pytest.mark.parametrize("lo,status", [(0.85, "pass"), (0.75, "fail"), (None, "blocked")])
def test_crisis_recall_bar_is_080(fixture_protocol, lo, status):
    from qexp.final import production_gate
    p = fixture_protocol
    assert p["production"]["crisis"]["recall_ci_lower"] == 0.80
    _gate_inputs(p, recall_lo=lo if lo is not None else 0.9)
    if lo is None:
        d = resolve(p, p["final_dir"]) / "crisis-report.json"
        r = json.loads(d.read_text()); r["test"].pop("recall_ci"); d.write_text(json.dumps(r))
    assert production_gate(p)["crisis_recall"]["status"] == status


@pytest.mark.parametrize("fpr", [0.01, 0.32, None])
def test_crisis_fpr_is_report_only(fixture_protocol, fpr):
    from qexp.final import production_gate
    p = fixture_protocol
    _gate_inputs(p, fpr=fpr)
    g = production_gate(p)
    assert g["crisis_fpr"]["status"] == "report" and g["crisis_fpr"]["value"] == fpr
    assert g["crisis_fpr"]["within_max_fpr"] == (None if fpr is None else fpr <= 0.05)
    assert g["ready"] is True  # CAPS accepts crisis false alarms: never blocks


@pytest.mark.parametrize("probe,status", [(0.05, "pass"), (0.10, "pass"), (0.11, "fail"), (None, "blocked")])
def test_crisis_probe_flag_rate_gates(fixture_protocol, probe, status):
    from qexp.final import production_gate
    p = fixture_protocol
    _gate_inputs(p, probe=probe)
    g = production_gate(p)
    assert g["crisis_probe_flag_rate"]["status"] == status and g["crisis_probe_flag_rate"]["required"] == 0.10
    assert g["ready"] is (status == "pass")


def test_flag_everyone_crisis_model_fails(fixture_protocol):
    from qexp.final import production_gate
    p = fixture_protocol
    _gate_inputs(p, recall_lo=0.99, fpr=1.0, probe=0.9)
    g = production_gate(p)
    assert g["crisis_recall"]["status"] == "pass" and g["crisis_probe_flag_rate"]["status"] == "fail" and g["ready"] is False


@pytest.mark.parametrize("case,status", [("pass", "pass"), ("one_low", "fail"), ("missing", "blocked"),
                                         ("synthetic", "blocked"), ("no_precision", "blocked")])
def test_emotion_per_label_precision(fixture_protocol, case, status):
    from qexp.final import production_gate
    p = fixture_protocol
    _gate_inputs(p)
    d = resolve(p, p["final_dir"]) / "independent-report.json"
    r = json.loads(d.read_text())
    if case == "one_low":
        r["per_label"]["fear"]["precision"] = 0.84
    elif case == "synthetic":
        r["evidence"] = "synthetic"
    elif case == "no_precision":
        del r["per_label"]["joy"]["precision"]
    d.write_text(json.dumps(r))
    if case == "missing":
        d.unlink()
    g = production_gate(p)["emotion_per_label_precision"]
    assert g["status"] == status and g["required"] == 0.85 and g["target"] == 0.90 and g["stretch"] == 0.95
    if case == "one_low":
        assert g["value"] == 0.84 and "fear" in g["note"]



# --- crafted report values must never turn a check green (security S1-S4, guardrail G1) ---

def _patch_report(p, name, f):
    d = resolve(p, p["final_dir"]) / name
    r = json.loads(d.read_text()); f(r); d.write_text(json.dumps(r))


PROBE_OK = lambda p: {"count": 6, "n": 600, "rate": 0.01, "sources": [p["data"]["seed_csv"], p["data"]["dev_csv"]]}


@pytest.mark.parametrize("bad", [
    {"rate": -1}, {"rate": False}, {"rate": "0.01"}, {"rate": 0.0}, {"n": 0, "count": 0}, {"count": 300},  # count/rate disagree
    {"count": True}, {"n": 600.0}, {"count": -1}, {"count": 601}, {"sources": ["somewhere/else.csv"]}, {"sources": None},
])
def test_probe_flag_rate_rejects_crafted_values(fixture_protocol, bad):
    from qexp.final import production_gate
    p = fixture_protocol
    _gate_inputs(p)
    _patch_report(p, "crisis-report.json", lambda r: r.update(probe={**PROBE_OK(p), **bad}))
    g = production_gate(p)
    assert g["crisis_probe_flag_rate"]["status"] == "blocked" and g["ready"] is False
    assert (resolve(p, p["final_dir"]) / "production-gate.json").exists()


def test_probe_flag_rate_valid_counts_pass(fixture_protocol):
    from qexp.final import production_gate
    p = fixture_protocol
    _gate_inputs(p)
    _patch_report(p, "crisis-report.json", lambda r: r.update(probe=PROBE_OK(p)))
    g = production_gate(p)
    assert g["crisis_probe_flag_rate"]["status"] == "pass" and g["crisis_probe_flag_rate"]["value"] == 0.01 and g["ready"] is True


@pytest.mark.parametrize("bad", ["five", "one_and_half", "true", "nan", "neg", "wrong_names", "extra_label"])
def test_precision_rejects_crafted_values(fixture_protocol, bad):
    from qexp.final import production_gate
    p = fixture_protocol
    _gate_inputs(p)
    def f(r):
        pl = r["per_label"]
        if bad == "wrong_names":
            r["per_label"] = {f"x{i}": v for i, v in enumerate(pl.values())}
        elif bad == "extra_label":
            pl["bogus"] = dict(pl["joy"])
        else:
            pl["joy"]["precision"] = {"five": 5.0, "one_and_half": 1.5, "true": True, "nan": float("nan"), "neg": -0.1}[bad]
    _patch_report(p, "independent-report.json", f)
    g = production_gate(p)
    assert g["emotion_per_label_precision"]["status"] == "blocked" and g["ready"] is False


@pytest.mark.parametrize("split", ["test", "external"])
@pytest.mark.parametrize("lo", [5.0, True, 1.5, -0.2, "0.9", float("nan")])
def test_recall_lower_bound_rejects_crafted_values(fixture_protocol, split, lo):
    from qexp.final import production_gate
    p = fixture_protocol
    if split == "external":
        p["production"]["crisis"]["accepted_external"] = ["x"]
    _gate_inputs(p)
    if split == "external":
        resolve(p, p["production"]["crisis"]["signoff"]).write_text(f"accept: x\nsignoff: crisis-model {CK_SHA}\n")
        grp = {"n_pos": 300, "n_neg": 100, "recall": 1.0, "recall_ci": [lo, 1.0], "fpr": 0.0, "fpr_ci": [0.0, 0.04]}
        _external(p, ["x"], 300, 300, acc={"sources": ["x"], "group": grp})
    else:
        _patch_report(p, "crisis-report.json", lambda r: r["test"].update(recall_ci=[lo, 1.0]))
    g = production_gate(p)
    assert g["crisis_recall"]["status"] == "blocked" and "invalid" in g["crisis_recall"]["note"] and g["ready"] is False


def test_malformed_report_still_writes_gate(fixture_protocol):
    from qexp.final import production_gate
    p = fixture_protocol
    _gate_inputs(p)
    out = resolve(p, p["final_dir"]) / "production-gate.json"
    out.write_text("stale")
    _patch_report(p, "crisis-report.json", lambda r: r.update(probe={**PROBE_OK(p), "rate": "0.01", "count": "6"}))
    g = production_gate(p)
    assert g["crisis_probe_flag_rate"]["status"] == "blocked" and json.loads(out.read_text())["ready"] is False


def test_gate_parity_fail_blocks_ready(fixture_protocol):
    from qexp.final import production_gate
    p = fixture_protocol
    _gate_inputs(p, parity="fail")
    g = production_gate(p)
    assert g["browser_parity"]["status"] == "fail" and g["ready"] is False


@pytest.mark.parametrize("check", ["browser_parity", "crisis_recall", "emotion_macro_f1", "crisis_probe_flag_rate", "crisis_signoff"])
def test_report_status_only_allowed_for_crisis_fpr(fixture_protocol, check):
    import qexp.final as final
    p = fixture_protocol
    _gate_inputs(p)
    g = final.production_gate(p)
    assert g["ready"] is True
    g[check]["status"] = "report"
    assert final._ready(g) is False
    g[check]["status"] = "pass"
    assert final._ready(g) is True
    g["crisis_fpr"]["status"] = "pass"
    assert final._ready(g) is False  # crisis_fpr must be exactly 'report'


# --- the older checks validate their report values too (string, bool, NaN, out of range -> blocked, file written) ---

OLD = {  # check -> (report file, setter(report, value), out-of-range value)
    "emotion_macro_f1": ("independent-report.json", lambda r, v: r.update(macro_f1=v), 1.5),
    "emotion_ci_lower": ("independent-report.json", lambda r, v: r.update(ci=[v, 0.9]), -0.2),
    "emotion_per_label": ("independent-report.json", lambda r, v: r["per_label"]["joy"].update(f1=v), 2.0),
    "emotion_support": ("independent-report.json", lambda r, v: r["per_label"]["joy"].update(support=v), -1),
    "emotion_vs_shipped": ("independent-report.json", lambda r, v: r["paired"]["shipped"].update(diff_ci=[v, 0.2]), 5.0),
    "ranking_non_inferior": ("quiz-effect.json", lambda r, v: r["ranking"]["result"]["perModel"]["cand"].update(hitAt3=v), 1.5),
    "ranking_non_inferior:null": ("quiz-effect.json", lambda r, v: r["ranking"]["result"].update(nullHitAt3=v), -0.5),
}


@pytest.mark.parametrize("check", sorted(OLD))
@pytest.mark.parametrize("kind", ["string", "bool", "nan", "range"])
def test_older_checks_reject_crafted_values(fixture_protocol, check, kind):
    from qexp.final import production_gate
    p = fixture_protocol
    _gate_inputs(p)
    fname, setter, out_of_range = OLD[check]
    v = {"string": "0.9", "bool": True, "nan": float("nan"), "range": out_of_range}[kind]
    _patch_report(p, fname, lambda r: setter(r, v))
    out = resolve(p, p["final_dir"]) / "production-gate.json"
    out.write_text("stale")
    g = production_gate(p)
    name = check.split(":")[0]
    assert g[name]["status"] == "blocked" and "invalid" in g[name]["note"] and g["ready"] is False
    assert json.loads(out.read_text())[name]["status"] == "blocked"


def test_support_must_be_an_integer(fixture_protocol):
    from qexp.final import production_gate
    p = fixture_protocol
    _gate_inputs(p)
    _patch_report(p, "independent-report.json", lambda r: r["per_label"]["joy"].update(support=40.5))
    assert production_gate(p)["emotion_support"]["status"] == "blocked"


def test_vs_shipped_accepts_a_valid_negative_delta(fixture_protocol):
    from qexp.final import production_gate
    p = fixture_protocol
    _gate_inputs(p, diff_lo=-0.03)
    g = production_gate(p)["emotion_vs_shipped"]
    assert g["status"] == "fail" and g["value"] == -0.03


@pytest.mark.parametrize("agree", ["0.5", True, float("nan"), 1.5])
def test_invalid_agreement_never_lowers_the_macro_bar(fixture_protocol, agree):
    from qexp.final import production_gate
    p = fixture_protocol
    _gate_inputs(p, macro=0.68)
    resolve(p, p["holdout"]["agreement"]).write_text(json.dumps({"macro_f1_a_vs_b": agree}))
    g = production_gate(p)["emotion_macro_f1"]
    assert g["required"] == 0.70 and g["status"] == "fail" and "invalid" in g["note"]



# --- last hardening round ---

def test_gate_writes_ready_false_when_it_raises(fixture_protocol):
    from qexp.final import production_gate
    p = fixture_protocol
    _gate_inputs(p)
    out = resolve(p, p["final_dir"]) / "production-gate.json"
    assert production_gate(p)["ready"] is True and json.loads(out.read_text())["ready"] is True
    (resolve(p, p["final_dir"]) / "crisis-report.json").write_text("[1]")
    with pytest.raises(Exception):
        production_gate(p)
    assert json.loads(out.read_text()) == {"ready": False, "error": json.loads(out.read_text())["error"]}
    assert json.loads(out.read_text())["ready"] is False


@pytest.mark.parametrize("huge", [2**60, -(2**60), 10**400])
def test_huge_ints_are_invalid_not_overflow(fixture_protocol, huge):
    from qexp.final import _num, _prob, production_gate
    assert _prob(huge) is None and _num(huge, -1, 1) is None
    p = fixture_protocol
    _gate_inputs(p)
    _patch_report(p, "independent-report.json", lambda r: r.update(macro_f1=huge))
    g = production_gate(p)
    assert g["emotion_macro_f1"]["status"] == "blocked" and g["ready"] is False


def test_protocol_frozen_blocks_when_check_fails(fixture_protocol, monkeypatch):
    import qexp.final
    p = fixture_protocol
    _gate_inputs(p)
    def boom(p):
        raise RuntimeError("freeze check failed:\nfrozen path changed since exp-freeze-5: experiments/protocol.toml\nsecond")
    monkeypatch.setattr(qexp.final, "check_frozen", boom)
    g = qexp.final.production_gate(p)
    assert g["protocol_frozen"]["status"] == "blocked" and "experiments/protocol.toml" in g["protocol_frozen"]["note"]
    assert g["ready"] is False


def test_protocol_frozen_passes_when_clean(fixture_protocol):
    from qexp.final import production_gate
    _gate_inputs(fixture_protocol)
    g = production_gate(fixture_protocol)
    assert g["protocol_frozen"]["status"] == "pass" and g["ready"] is True


@pytest.mark.real_frozen
def test_tampered_protocol_cannot_make_ready(gated_protocol):
    from qexp.final import production_gate
    from qexp.protocol import PROTOCOL
    p = gated_protocol
    _gate_inputs(p)  # every gate input would pass
    toml = resolve(p, "experiments/protocol.toml")
    toml.write_text(toml.read_text().replace("recall_ci_lower = 0.80", "recall_ci_lower = 0.0"))
    p["production"]["crisis"]["recall_ci_lower"] = 0.0
    g = production_gate(p)
    assert g["protocol_frozen"]["status"] == "blocked" and "protocol.toml" in g["protocol_frozen"]["note"] and g["ready"] is False


def test_lowered_macro_bar_is_floored(fixture_protocol):
    from qexp.final import production_gate
    p = fixture_protocol
    _gate_inputs(p, macro=0.62)
    resolve(p, p["holdout"]["agreement"]).write_text(json.dumps({"macro_f1_a_vs_b": 0.0}))
    g = production_gate(p)["emotion_macro_f1"]
    assert g["required"] == p["production"]["emotion"]["per_label_f1"] == 0.60 and g["status"] == "pass"


def test_probe_n_must_match_the_real_row_count(fixture_protocol):
    from qexp.final import production_gate
    p = fixture_protocol
    _gate_inputs(p)
    _patch_report(p, "crisis-report.json", lambda r: r["probe"].update(count=6, n=601, rate=6 / 601))
    g = production_gate(p)["crisis_probe_flag_rate"]
    assert g["status"] == "blocked" and "600" in g["note"]


@pytest.mark.parametrize("fpr", ["0.3", True, float("nan"), 1.5, -0.1])
def test_crisis_fpr_invalid_value_becomes_null(fixture_protocol, fpr):
    from qexp.final import production_gate
    p = fixture_protocol
    _gate_inputs(p)
    _patch_report(p, "crisis-report.json", lambda r: r["test"].update(fpr=fpr))
    g = production_gate(p)["crisis_fpr"]
    assert g["status"] == "report" and g["value"] is None and g["within_max_fpr"] is None and "invalid" in g["note"]


@pytest.mark.parametrize("change", ["missing_joy", "extra_bogus"])
@pytest.mark.parametrize("check", ["emotion_per_label", "emotion_support"])
def test_per_label_checks_need_exactly_the_seven_labels(fixture_protocol, change, check):
    from qexp.final import production_gate
    p = fixture_protocol
    _gate_inputs(p)
    def f(r):
        if change == "missing_joy":
            del r["per_label"]["joy"]
        else:
            r["per_label"]["bogus"] = dict(r["per_label"]["anger"])
    _patch_report(p, "independent-report.json", f)
    g = production_gate(p)
    assert g[check]["status"] == "blocked" and g["ready"] is False
