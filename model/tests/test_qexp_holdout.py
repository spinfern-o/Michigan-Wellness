import csv
import json
import shutil

import numpy as np
import pytest

from qcnn.data import LABELS
from qexp.holdout import agreement, freeze, load_holdout, validate
from qexp.protocol import resolve

ROWS = [("r1", "p1", "s1", "they took credit for my work and it was gross", "anger;disgust"),
        ("r2", "p1", "s2", "my stomach drops before every exam", "fear"),
        ("r3", "p2", "s1", "a friend threw me a party out of nowhere", "joy;surprise"),
        ("r4", "p2", "s2", "home feels far away this week", "sadness"),
        ("r5", "p3", "s1", "went to class", "neutral"),
        ("r6", "p3", "s2", "loving the sunshine", "joy")]


def _write(path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


@pytest.fixture
def holdout_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("holdout")
    _write(d / "examples.csv", ["response_id", "participant_id", "scenario_id", "text"], [r[:4] for r in ROWS])
    _write(d / "annotations.csv", ["response_id", "annotator", "labels"],
           [(r[0], a, r[4]) for a in ("A", "B") for r in ROWS])
    _write(d / "gold.csv", ["response_id", "labels"], [(r[0], r[4]) for r in ROWS])
    return d


def _edit(path, fn):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    _write(path, rows[0], fn(rows[1:]))


def test_validate_accepts_fixture(holdout_dir):
    validate(holdout_dir)


def test_validate_rejects_unknown_label(holdout_dir):
    _edit(holdout_dir / "annotations.csv", lambda rs: [[r[0], r[1], "Joy" if r[0] == "r1" and r[1] == "A" else r[2]] for r in rs])
    with pytest.raises(ValueError, match="r1"):
        validate(holdout_dir)


def test_validate_rejects_one_annotation(holdout_dir):
    _edit(holdout_dir / "annotations.csv", lambda rs: [r for r in rs if not (r[0] == "r2" and r[1] == "B")])
    with pytest.raises(ValueError, match="r2"):
        validate(holdout_dir)


def test_validate_rejects_same_annotator_twice(holdout_dir):
    _edit(holdout_dir / "annotations.csv", lambda rs: [[r[0], "A" if r[0] == "r3" else r[1], r[2]] for r in rs])
    with pytest.raises(ValueError, match="r3"):
        validate(holdout_dir)


def test_validate_rejects_gold_missing_response(holdout_dir):
    _edit(holdout_dir / "gold.csv", lambda rs: [r for r in rs if r[0] != "r4"])
    with pytest.raises(ValueError, match="r4"):
        validate(holdout_dir)


def test_validate_rejects_text_column_in_gold(holdout_dir):
    _write(holdout_dir / "gold.csv", ["response_id", "labels", "text"], [(r[0], r[4], r[3]) for r in ROWS])
    with pytest.raises(ValueError, match="text"):
        validate(holdout_dir)


def test_agreement_identical_annotators_kappa_one(holdout_dir):
    a = agreement(holdout_dir)
    assert all(a["per_label"][l]["kappa"] == 1.0 for l in LABELS) and a["macro_f1_a_vs_b"] == 1.0


def test_agreement_vs_gold(holdout_dir):
    _edit(holdout_dir / "annotations.csv", lambda rs: [[r[0], r[1], "neutral" if r[1] == "B" else r[2]] for r in rs])
    a = agreement(holdout_dir)
    assert a["macro_f1_vs_gold"]["A"] == 1.0 and a["macro_f1_vs_gold"]["B"] < 1.0 and a["macro_f1_a_vs_b"] < 1.0


def test_freeze_lock_has_hashes_support_and_no_text(holdout_dir, fixture_protocol):
    lock = freeze(holdout_dir, fixture_protocol)
    raw = resolve(fixture_protocol, fixture_protocol["holdout"]["lock"]).read_text()
    assert all(r[3] not in raw for r in ROWS)
    assert sum(lock["support"].values()) == sum(len(r[4].split(";")) for r in ROWS)
    assert lock["n"] == 6 and lock["n_participants"] == 3 and len(lock["gold_sha256"]) == 64


def test_load_returns_texts_labels_groups(holdout_dir, fixture_protocol):
    freeze(holdout_dir, fixture_protocol)
    texts, y, groups = load_holdout(fixture_protocol, holdout_dir)
    assert texts[0] == ROWS[0][3] and y.shape == (6, 7) and groups == ["p1", "p1", "p2", "p2", "p3", "p3"]
    assert y[0, LABELS.index("anger")] and y[0, LABELS.index("disgust")] and y[0].sum() == 2


def test_load_refuses_dir_inside_repo(holdout_dir, fixture_protocol):
    inside = fixture_protocol["_root"] / "h"
    shutil.copytree(holdout_dir, inside)
    with pytest.raises(ValueError, match="outside the repo"):
        load_holdout(fixture_protocol, inside)


def test_load_refuses_changed_gold(holdout_dir, fixture_protocol):
    freeze(holdout_dir, fixture_protocol)
    _edit(holdout_dir / "gold.csv", lambda rs: [[r[0], "neutral"] for r in rs])
    with pytest.raises(RuntimeError, match="gold_sha256"):
        load_holdout(fixture_protocol, holdout_dir)


def test_freeze_refuses_existing_lock(holdout_dir, fixture_protocol):
    freeze(holdout_dir, fixture_protocol)
    _edit(holdout_dir / "gold.csv", lambda rs: [[r[0], "neutral"] for r in rs])
    with pytest.raises(FileExistsError, match="lock"):
        freeze(holdout_dir, fixture_protocol)  # re-freezing would bless the edited gold labels
