"""data/augment/*.csv is append-only: existing rows are never edited or removed (retire them via retired.csv instead)."""
import shutil
import subprocess
from pathlib import Path

import pytest

from qexp.protocol import load_protocol

ROOT = Path(__file__).resolve().parents[1]
# a6f0f40 rewrote 5 crisis_umich rows that named a method or place of harm, before the append-only rule: the baseline starts there.
BASELINE = {"data/augment/crisis_umich.csv": "a6f0f40"}


def _git(*args) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True)


def test_augment_csvs_only_grow_since_freeze_tag():
    tag = load_protocol()["freeze"]["tag"]
    if not shutil.which("git") or _git("rev-parse", "-q", "--verify", f"refs/tags/{tag}").returncode:
        pytest.skip(f"git or freeze tag {tag} unavailable; cannot check append-only")
    at_tag = _git("ls-tree", "--name-only", tag, "--", "data/augment/").stdout.decode().split()
    paths = sorted({p for p in at_tag if p.endswith(".csv")} | {str(p.relative_to(ROOT)) for p in (ROOT / "data" / "augment").glob("*.csv")})
    for path in paths:
        assert (ROOT / path).exists(), f"{path} existed at {tag} and was deleted"
        # Every applicable baseline must hold: an old BASELINE alone would not guard rows appended after it.
        revs = [r for r in (BASELINE.get(path), tag if path in at_tag else None) if r]
        if path not in at_tag and path not in BASELINE:  # created after the tag: its first committed version (a net diff from the tag would hide rewrites)
            added = _git("log", "--diff-filter=A", "--format=%H", f"{tag}..HEAD", "--", path).stdout.decode().split()
            revs += added[-1:]  # none yet if not committed: nothing more to compare against
        for rev in revs:
            shown = _git("show", f"{rev}:./{path}")
            # a missing baseline would compare against b"" and always pass
            assert shown.returncode == 0, f"{path}: baseline {rev} unreadable: {shown.stderr.decode().strip()}"
            base = shown.stdout
            assert (ROOT / path).read_bytes().startswith(base), f"{path}: lines changed or removed since {rev[:12]}"
