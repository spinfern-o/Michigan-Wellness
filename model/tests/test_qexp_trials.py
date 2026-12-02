import csv
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

import qexp.trials as tr
from conftest import FIX, git
from qexp.data import assign_folds, load_pool
from qexp.loop import status
from qexp.protocol import resolve, sha256_file
from qexp.trials import errors, merge_config, report, run_batch, run_trial, validate

FAST = 'features = "word"\n'
DATA = {"use_seed": True, "goemotions_n": 0, "augment": []}


def write_trials(p, batches):
    text = ""
    for bid, cat, trials in batches:
        text += f'[[batch]]\nid = {bid}\ncategory = "{cat}"\nhypothesis = "h{bid}"\n'
        for tid, extra in trials:
            text += f'[[batch.trial]]\nid = "{tid}"\nfamily = "tfidf_lr"\n{extra}'
    (p["_root"] / p["trials"]).write_text(text)


def commit(p, msg="x"):
    git(p["_root"], "add", "-A")
    git(p["_root"], "commit", "-qm", msg)


def runs(p):
    return resolve(p, p["runs_dir"])


def one_trial(p, extra=FAST, tid="t01"):
    write_trials(p, [(1, "linear", [(tid, extra)])])
    return merge_config(tr.load_trials(resolve(p, p["trials"]))[0], p)


def test_folds_keep_groups_together(gated_protocol):
    pool = load_pool(gated_protocol, DATA)
    dev = [i for i, s in enumerate(pool.source) if s == "dev"]
    seed = [i for i, s in enumerate(pool.source) if s == "seed"]
    pool.group[dev[1]] = pool.group[dev[0]]
    pool.group[seed[0]] = pool.group[dev[0]]
    f = assign_folds(pool, 3, 13)
    assert f[dev[0]] == f[dev[1]] == f[seed[0]] >= 0
    assert all(f[i] == -1 for i in seed[1:]) and set(f[dev]) == {0, 1, 2}


def test_folds_deterministic(gated_protocol):
    pool = load_pool(gated_protocol, DATA)
    assert np.array_equal(assign_folds(pool, 3, 13), assign_folds(pool, 3, 13))


def test_run_trial_writes_all_records(gated_protocol):
    out = runs(gated_protocol) / "t01"
    m = run_trial(one_trial(gated_protocol), gated_protocol, out)
    assert {p.name for p in out.iterdir()} >= {"config.json", "oof_predictions.csv", "thresholds.json", "metrics.json"}
    assert m["status"] == "ok" and {"macro_f1", "per_label", "exact_match", "mean_labels_per_row", "fold_macro_f1", "dev_ci", "seconds"} <= m.keys()
    rows = list(csv.DictReader(open(out / "oof_predictions.csv")))
    assert len(rows) == 35 and "text" not in rows[0] and len(json.loads((out / "thresholds.json").read_text())["final"]) == 7


def test_failed_trial_keeps_error_log_and_counts(gated_protocol):
    cfg = one_trial(gated_protocol, FAST + "C = -1.0\n")
    m = run_trial(cfg, gated_protocol, runs(gated_protocol) / "t01")
    assert m["status"] == "failed" and "ConfigError" in (runs(gated_protocol) / "t01" / "error.log").read_text()
    assert status(gated_protocol)["trials_used"] == 1


@pytest.mark.parametrize("estimator", ["logreg", "linear_svc"])
def test_rerun_identical_oof(gated_protocol, estimator):
    cfg = one_trial(gated_protocol, FAST + f'estimator = "{estimator}"\n')
    a, b = runs(gated_protocol) / "a", runs(gated_protocol) / "b"
    assert run_trial(cfg, gated_protocol, a)["status"] == "ok"
    run_trial(cfg, gated_protocol, b)
    assert (a / "oof_predictions.csv").read_bytes() == (b / "oof_predictions.csv").read_bytes()


def test_config_edited_after_run_rejected(gated_protocol):
    run_trial(one_trial(gated_protocol), gated_protocol, runs(gated_protocol) / "t01")
    write_trials(gated_protocol, [(1, "linear", [("t01", FAST + "C = 3.0\n")])])
    with pytest.raises(ValueError, match="t01"):
        validate(gated_protocol)


def test_validate_rejects_plateaued_category(gated_protocol):
    gated_protocol["search"]["baseline_trial"] = "a1"
    batches = [(i, "linear", [(f"a{i}", FAST)]) for i in range(1, 5)] + [(5, "linear", [("a5", FAST)])]
    write_trials(gated_protocol, batches)
    for i, v in zip(range(1, 5), (0.70, 0.701, 0.702, 0.703)):
        d = runs(gated_protocol) / f"a{i}"
        d.mkdir(parents=True)
        (d / "metrics.json").write_text(json.dumps({"status": "ok", "macro_f1": v}))
    with pytest.raises(ValueError, match="plateaued"):
        validate(gated_protocol)


def test_batch_larger_than_batch_size_rejected(gated_protocol):
    write_trials(gated_protocol, [(1, "linear", [(f"t{i}", FAST) for i in range(5)])])
    with pytest.raises(ValueError, match="batch_size"):
        validate(gated_protocol)


def test_run_batch_runs_pending_and_reruns_incomplete(gated_protocol):
    write_trials(gated_protocol, [(1, "linear", [("t01", FAST), ("t02", FAST + "C = 1.0\n")])])
    commit(gated_protocol)
    partial = runs(gated_protocol) / "t01"
    partial.mkdir(parents=True)
    (partial / "config.json").write_text("{}")  # interrupted run: no metrics.json
    done = run_batch(gated_protocol)
    assert done == ["t01", "t02"]
    assert json.loads((partial / "metrics.json").read_text())["status"] == "ok"
    assert status(gated_protocol)["next_action"] == "propose"


def test_run_batch_refuses_dirty_tree(gated_protocol, monkeypatch):
    write_trials(gated_protocol, [(1, "linear", [("t01", FAST)])])
    commit(gated_protocol)
    monkeypatch.setattr(tr, "require_clean", lambda paths: (_ for _ in ()).throw(RuntimeError("uncommitted")))
    with pytest.raises(RuntimeError, match="uncommitted"):
        run_batch(gated_protocol)
    assert not (runs(gated_protocol) / "t01").exists()


def test_run_batch_refuses_when_frozen_check_fails(gated_protocol):
    f = gated_protocol["_root"] / "experiments" / "protocol.toml"
    f.write_text(f.read_text() + "\n# edited\n")
    write_trials(gated_protocol, [(1, "linear", [("t01", FAST)])])
    commit(gated_protocol)
    with pytest.raises(RuntimeError, match="frozen path changed"):
        run_batch(gated_protocol)


def test_run_batch_refuses_without_reproduce_gate(gated_protocol, monkeypatch):
    monkeypatch.setattr(tr, "check_frozen", lambda p: None)
    (runs(gated_protocol) / "baseline" / "reproduce.json").unlink()
    write_trials(gated_protocol, [(1, "linear", [("t01", FAST)])])
    commit(gated_protocol)
    with pytest.raises(RuntimeError, match="reproduce"):
        run_batch(gated_protocol)


def test_run_batch_refuses_while_locked(gated_protocol):
    write_trials(gated_protocol, [(1, "linear", [("t01", FAST)])])
    commit(gated_protocol)
    (runs(gated_protocol) / ".lock").write_text("")
    with pytest.raises(RuntimeError, match="lock"):
        run_batch(gated_protocol)


def test_run_batch_refuses_over_budget(gated_protocol):
    gated_protocol["search"]["max_trials"] = 1
    write_trials(gated_protocol, [(1, "linear", [("t01", FAST), ("t02", FAST)])])
    commit(gated_protocol)
    with pytest.raises(RuntimeError, match="max_trials"):
        run_batch(gated_protocol)


def _augment(p, name, rows, prompt=True):
    d = resolve(p, p["data"]["augment_dir"])
    d.mkdir(parents=True, exist_ok=True)
    with open(d / name, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["text", "labels", "split"])
        w.writerows(rows)
    if prompt:
        (d / (Path(name).stem + ".prompt.md")).write_text("prompt")


def test_augment_rows_join_training(gated_protocol):
    _augment(gated_protocol, "x.csv", [("my cat knocked over my coffee and i laughed so hard", "joy", "train")])
    pool = load_pool(gated_protocol, {**DATA, "augment": ["x.csv"]})
    assert pool.source.count("augment:x.csv") == 1


def test_augment_copy_of_benchmark_rejected(gated_protocol):
    bench = next(csv.DictReader(open(resolve(gated_protocol, gated_protocol["data"]["benchmark_csv"]))))
    _augment(gated_protocol, "x.csv", [(bench["text"], bench["labels"], "train")])
    with pytest.raises(ValueError, match="near-duplicate"):
        load_pool(gated_protocol, {**DATA, "augment": ["x.csv"]})


def test_augment_without_prompt_file_rejected(gated_protocol):
    _augment(gated_protocol, "x.csv", [("a brand new sentence about lunch", "neutral", "train")], prompt=False)
    with pytest.raises(ValueError, match="prompt"):
        load_pool(gated_protocol, {**DATA, "augment": ["x.csv"]})


def test_training_row_near_benchmark_is_excluded(gated_protocol):
    dev = resolve(gated_protocol, gated_protocol["data"]["dev_csv"])
    bench = next(csv.DictReader(open(resolve(gated_protocol, gated_protocol["data"]["benchmark_csv"]))))
    with open(dev, "a", newline="") as f:
        csv.writer(f).writerow([bench["text"], bench["labels"], "dev"])
    pool = load_pool(gated_protocol, DATA)
    assert bench["text"] not in pool.texts and len(pool.excluded) == 1


def test_goemotions_rows_are_hash_checked(gated_protocol):
    cache = resolve(gated_protocol, gated_protocol["data"]["goemotions_dir"])
    shutil.copytree(FIX / "goemotions_tiny", cache)
    gated_protocol["external_sha256"] = {n: sha256_file(cache / n) for n in ("train.tsv", "emotions.txt", "ekman_mapping.json")}
    pool = load_pool(gated_protocol, {**DATA, "goemotions_n": 3})
    assert pool.source.count("goemotions") == 3
    (cache / "train.tsv").write_text((cache / "train.tsv").read_text() + "\n")
    with pytest.raises(RuntimeError, match="train.tsv"):
        load_pool(gated_protocol, {**DATA, "goemotions_n": 3})


def test_report_and_errors(gated_protocol):
    run_trial(one_trial(gated_protocol), gated_protocol, runs(gated_protocol) / "t01")
    report(gated_protocol)
    assert "t01" in (runs(gated_protocol) / "LEADERBOARD.md").read_text()
    rows = list(csv.DictReader(open(errors(gated_protocol, "t01"))))
    assert len(rows) == 35 and rows[0]["text"] and int(rows[0]["wrong"]) >= int(rows[-1]["wrong"])


@pytest.mark.parametrize("extra,match", [("goemotion_n = 2000\n", "goemotion_n"), ('threshold_mode = "perlabel"\n', "threshold_mode"),
                                         ("threshold = 0.0\n", "threshold"), ("seed = 1\n", "seed")])
def test_validate_rejects_bad_trial_keys(gated_protocol, extra, match):
    write_trials(gated_protocol, [(1, "linear", [("t01", FAST + extra)])])
    with pytest.raises(ValueError, match=match):
        validate(gated_protocol)


def test_run_batch_refuses_env_not_matching_lock(gated_protocol):
    lock = resolve(gated_protocol, gated_protocol["lock"])
    lock.write_text(lock.read_text().replace("scikit-learn==", "scikit-learn==0.0.0+x"))
    write_trials(gated_protocol, [(1, "linear", [("t01", FAST)])])
    commit(gated_protocol)
    git(gated_protocol["_root"], "tag", "-f", gated_protocol["freeze"]["tag"])  # the frozen lock disagrees with the venv
    with pytest.raises(RuntimeError, match="scikit-learn"):
        run_batch(gated_protocol)
