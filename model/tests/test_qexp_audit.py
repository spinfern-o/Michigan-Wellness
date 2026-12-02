import csv
import json

import pytest

from qexp.audit import build_manifest, main, near_duplicate_pairs, row_id, union_groups, write_review
from qexp.protocol import resolve


def test_near_duplicates_grouped():
    t = ["I miss home a lot", "i miss home a lot!", "the exam went great"]
    pairs = near_duplicate_pairs(t, 0.6)
    assert [(a, b) for a, b, _ in pairs] == [(0, 1)]
    g = union_groups(3, pairs); assert g[0] == g[1] != g[2]


def test_manifest_counts_fixture(fixture_protocol):
    m = build_manifest(fixture_protocol); seed = m["files"][fixture_protocol["data"]["seed_csv"]]
    rows = list(csv.DictReader(open(resolve(fixture_protocol, fixture_protocol["data"]["seed_csv"]))))
    assert seed["splits"]["train"]["n"] == sum(r["split"] == "train" for r in rows)
    assert len(m["data_version"]) == 12


def test_row_id_ignores_curly_apostrophe_and_case():
    assert row_id("I’m OK") == row_id("i'm ok")


def test_manifest_has_no_benchmark_ngrams_or_text(fixture_protocol):
    m = build_manifest(fixture_protocol)
    bench = fixture_protocol["data"]["benchmark_csv"]
    assert bench not in m["top_ngrams"] and set(m["top_ngrams"]) == {fixture_protocol["data"]["seed_csv"], fixture_protocol["data"]["dev_csv"]}
    raw = json.dumps(m)
    assert not any(r["text"] in raw for r in csv.DictReader(open(resolve(fixture_protocol, bench))))


def test_cli_writes_manifest_and_groups_for_every_row(fixture_protocol, monkeypatch):
    monkeypatch.setattr("qexp.audit.load_protocol", lambda *a: fixture_protocol)
    main([])
    groups = list(csv.DictReader(open(resolve(fixture_protocol, fixture_protocol["data"]["groups"]))))
    assert len(groups) == 20 + 35 + 14 and set(groups[0]) == {"row_id", "file", "split", "group"}
    assert json.loads(resolve(fixture_protocol, fixture_protocol["data"]["manifest"]).read_text())["data_version"]


def test_review_out_inside_repo_refused(fixture_protocol):
    with pytest.raises(ValueError, match="outside the repo"):
        write_review(fixture_protocol, fixture_protocol["_root"] / "review", all_rows=True)


def test_review_all_rows_in_holdout_layout(fixture_protocol, tmp_path_factory):
    d = tmp_path_factory.mktemp("review")
    write_review(fixture_protocol, d, all_rows=True)
    ex = list(csv.DictReader(open(d / "examples.csv")))
    gold = list(csv.DictReader(open(d / "gold.csv")))
    assert len(ex) == 35 + 14 and list(ex[0]) == ["response_id", "participant_id", "scenario_id", "text"]
    assert [g["response_id"] for g in gold] == [e["response_id"] for e in ex] and list(gold[0]) == ["response_id", "labels"]
    with pytest.raises(FileExistsError):
        write_review(fixture_protocol, d, all_rows=True)  # never overwrite a human's review folder


def test_review_sample_is_stratified_and_deterministic(fixture_protocol, tmp_path_factory):
    fixture_protocol["audit"]["review_per_label"] = 1
    a, b = tmp_path_factory.mktemp("ra"), tmp_path_factory.mktemp("rb")
    write_review(fixture_protocol, a, all_rows=False)
    write_review(fixture_protocol, b, all_rows=False)
    assert (a / "examples.csv").read_text() == (b / "examples.csv").read_text()
    labels = {l for g in csv.DictReader(open(a / "gold.csv")) for l in g["labels"].split(";")}
    assert labels == {"anger", "disgust", "fear", "joy", "sadness", "surprise", "neutral"}
