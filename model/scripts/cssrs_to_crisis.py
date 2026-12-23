"""Turn the Reddit C-SSRS Suicide Dataset (Gaur et al. 2019, zenodo.org/records/2667859, CC BY 4.0) into an external crisis.csv.

  PYTHONPATH=. .venv/bin/python scripts/cssrs_to_crisis.py SRC_CSV OUT_DIR [--protocol P]   (from model/)

Both paths must be outside the repo. Checks the md5, header and labels from protocol.toml [crisis.external.reddit-cssrs]
before parsing, parses each user's post list with ast.literal_eval only (users whose list does not parse are excluded and
counted by label), and writes OUT_DIR/crisis.csv (text,label,group,source; one post per row; mode 600).
Prints one JSON line of integer counts, never text, user ids or label strings outside the protocol's table.
Test data only: never pass the output to qcnn.train --cssrs.
"""
import argparse
import ast
import csv
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path

from qexp.holdout import _outside_repo
from qexp.protocol import load_protocol

SOURCE = "reddit-cssrs"


def convert(src: Path, out_dir: Path, protocol: dict) -> dict[str, int]:
    cfg = protocol["crisis"]["external"][SOURCE]
    src, out_dir = _outside_repo(protocol, src), _outside_repo(protocol, out_dir)
    h = hashlib.md5(usedforsecurity=False)  # publisher's checksum: catches a wrong or changed file, not an attacker
    with open(src, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    if h.hexdigest() != cfg["md5"]:
        raise ValueError(f"md5 {h.hexdigest()} does not match protocol {cfg['md5']}")
    csv.field_size_limit(max(csv.field_size_limit(), src.stat().st_size))
    with open(src, newline="", encoding="utf-8") as f:
        r = csv.reader(f)
        header = next(r, [])
        if header != cfg["columns"]:
            raise ValueError(f"header ({len(header)} columns) is not the expected {cfg['columns']}")  # never the header values
        rows = list(r)
    labels = cfg["labels"]
    if any(len(row) != len(header) for row in rows):
        raise ValueError(f"rows {[n for n, row in enumerate(rows, 1) if len(row) != len(header)][:20]} have the wrong number of fields")
    bad = Counter(row[2] for row in rows if row[2] not in labels)
    if bad:
        raise ValueError(f"{sum(bad.values())} rows with {len(bad)} unknown labels (sha256[:8]): "
                         + ", ".join(sorted(hashlib.sha256(k.encode()).hexdigest()[:8] for k in bad)))
    c = Counter({f"{k}_{lab}": 0 for lab in labels for k in ("users", "unparsed")} | {"empty_posts": 0, "dup_posts": 0, "users_no_posts": 0})
    out, groups = [], set()
    for user, post, lab in rows:
        c[f"users_{lab}"] += 1
        try:
            posts = ast.literal_eval(post)  # literals only: never eval
            ok = isinstance(posts, list) and all(isinstance(p, str) for p in posts)
        except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
            ok = False
        if not ok:
            c[f"unparsed_{lab}"] += 1
            continue
        seen = set()
        for p in posts:
            if not p.strip():
                c["empty_posts"] += 1
            elif p in seen:
                c["dup_posts"] += 1
            else:
                seen.add(p)
                out.append((p, labels[lab], user, SOURCE))
        if seen:
            groups.add(user)
        else:
            c["users_no_posts"] += 1
    c["posts_written"], c["groups_written"] = len(out), len(groups)
    out_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(out_dir, 0o700)  # mkdir's mode does not apply to an existing dir
    path = out_dir / "crisis.csv"
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)  # a symlinked crisis.csv raises, never overwrites its target
    os.fchmod(fd, 0o600)  # O_CREAT's mode does not apply to an existing file
    with open(fd, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["text", "label", "group", "source"])
        w.writerows(out)
    return dict(c)


def main(argv=None, protocol: dict | None = None) -> None:
    ap = argparse.ArgumentParser(prog="scripts/cssrs_to_crisis.py")
    ap.add_argument("src", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--protocol", type=Path, default=None)
    a = ap.parse_args(argv)
    p = protocol or (load_protocol(a.protocol) if a.protocol else load_protocol())
    print(json.dumps(convert(a.src, a.out_dir, p)))


if __name__ == "__main__":
    main(sys.argv[1:])
