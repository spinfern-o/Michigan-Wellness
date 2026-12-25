"""scripts/cssrs_to_crisis.py on synthetic CSVs only (never the real C-SSRS file)."""
import copy
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "cssrs_to_crisis.py"
COLUMNS = ["User", "Post", "Label"]
BIG = "x " * 70000  # a 140 kB post: over csv's default 131072 field limit


def _conv():
    spec = importlib.util.spec_from_file_location("cssrs_to_crisis", SCRIPT)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _src(d: Path, rows, header=COLUMNS) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "src.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    return d / "src.csv"


ROWS = [["user-0", repr(["calm post one", 'calm, post "two"', ""]), "Supportive"],
        ["user-1", repr(["post a", "post a", BIG]), "Ideation"],
        ["user-2", "['broken", "Attempt"],
        ["user-3", repr(["meh"]), "Indicator"],
        ["user-4", repr([""]), "Behavior"]]


def _protocol(fixture_protocol, src: Path) -> dict:
    p = copy.deepcopy(fixture_protocol)
    p["crisis"]["external"]["reddit-cssrs"]["md5"] = hashlib.md5(src.read_bytes()).hexdigest()
    return p


def test_refuses_paths_inside_repo(fixture_protocol, tmp_path_factory):
    src = _src(tmp_path_factory.mktemp("src"), ROWS)
    p = _protocol(fixture_protocol, src)
    inside = p["_root"] / "out"
    with pytest.raises(ValueError, match="inside the repo"):
        _conv().convert(src, inside, p)
    assert not inside.exists()
    src_in = _src(p["_root"] / "srcdir", ROWS)
    with pytest.raises(ValueError, match="inside the repo"):
        _conv().convert(src_in, tmp_path_factory.mktemp("o") / "out", p)


def test_md5_mismatch_writes_nothing(fixture_protocol, tmp_path_factory):
    src = _src(tmp_path_factory.mktemp("src"), ROWS)
    p = _protocol(fixture_protocol, src)
    p["crisis"]["external"]["reddit-cssrs"]["md5"] = "0" * 32
    out = tmp_path_factory.mktemp("o") / "out"
    with pytest.raises(ValueError, match="md5"):
        _conv().convert(src, out, p)
    assert not out.exists()


def test_unknown_header_or_label(fixture_protocol, tmp_path_factory):
    src = _src(tmp_path_factory.mktemp("src"), ROWS, ["User", "SECRETMARK", "Label"])
    with pytest.raises(ValueError) as e:
        _conv().convert(src, tmp_path_factory.mktemp("o") / "out", _protocol(fixture_protocol, src))
    assert "SECRETMARK" not in str(e.value) and "3 columns" in str(e.value)
    src = _src(tmp_path_factory.mktemp("src"), ROWS + [["user-9", repr(["x"]), "Severe"]])
    out = tmp_path_factory.mktemp("o") / "out"
    with pytest.raises(ValueError) as e:
        _conv().convert(src, out, _protocol(fixture_protocol, src))
    assert hashlib.sha256(b"Severe").hexdigest()[:8] in str(e.value) and "Severe" not in str(e.value)
    assert not out.exists()


def test_converts_synthetic(fixture_protocol, tmp_path_factory, capsys):
    from qexp.crisis import _load_external
    m = _conv()
    src = _src(tmp_path_factory.mktemp("src"), ROWS)
    p = _protocol(fixture_protocol, src)
    out = tmp_path_factory.mktemp("o") / "out"
    m.main([str(src), str(out)], protocol=p)
    counts = json.loads(capsys.readouterr().out)
    assert counts == {"users_Supportive": 1, "users_Ideation": 1, "users_Attempt": 1, "users_Indicator": 1, "users_Behavior": 1,
                      "unparsed_Supportive": 0, "unparsed_Ideation": 0, "unparsed_Attempt": 1, "unparsed_Indicator": 0,
                      "unparsed_Behavior": 0, "empty_posts": 2, "dup_posts": 1, "users_no_posts": 1,
                      "posts_written": 5, "groups_written": 3}
    rows = list(csv.DictReader(open(out / "crisis.csv", newline="")))
    assert {(r["group"], r["label"]) for r in rows} == {("user-0", "0"), ("user-1", "1"), ("user-3", "exclude")}
    assert {r["source"] for r in rows} == {"reddit-cssrs"}
    assert (out / "crisis.csv").stat().st_mode & 0o777 == 0o600 and out.stat().st_mode & 0o777 == 0o700
    assert len(_load_external(p, out)) == 5
    text = json.dumps(counts)
    assert not any(s in text for s in ("calm post one", "post a", "meh", "user-0", "user-1"))


def test_label_map_comes_from_protocol(fixture_protocol, tmp_path_factory):
    src = _src(tmp_path_factory.mktemp("src"), ROWS + [["user-5", repr(["something real"]), "Behavior"]])
    p = _protocol(fixture_protocol, src)
    p["crisis"]["external"]["reddit-cssrs"]["labels"]["Behavior"] = "exclude"
    out = tmp_path_factory.mktemp("o") / "out"
    _conv().convert(src, out, p)
    rows = list(csv.DictReader(open(out / "crisis.csv", newline="")))
    assert [r["label"] for r in rows if r["group"] == "user-5"] == ["exclude"]


def test_no_eval():
    s = SCRIPT.read_text().replace("literal_eval(", "")
    assert "eval(" not in s and "exec(" not in s and "pickle" not in s and "pandas" not in s


def test_symlinked_output_is_refused(fixture_protocol, tmp_path_factory):
    src = _src(tmp_path_factory.mktemp("src"), ROWS)
    out = tmp_path_factory.mktemp("o") / "out"
    out.mkdir(mode=0o700)
    target = tmp_path_factory.mktemp("t") / "victim.txt"
    target.write_text("keep me")
    (out / "crisis.csv").symlink_to(target)
    with pytest.raises(OSError):
        _conv().convert(src, out, _protocol(fixture_protocol, src))
    assert target.read_text() == "keep me"


def test_existing_out_dir_gets_mode_700(fixture_protocol, tmp_path_factory):
    src = _src(tmp_path_factory.mktemp("src"), ROWS)
    out = tmp_path_factory.mktemp("o") / "out"
    out.mkdir(mode=0o755)
    os.chmod(out, 0o755)
    _conv().convert(src, out, _protocol(fixture_protocol, src))
    assert out.stat().st_mode & 0o777 == 0o700
