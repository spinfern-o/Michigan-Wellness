"""Experiment protocol: every tunable value, plus provenance and the clean-tree gate."""
import argparse
import hashlib
import platform
import subprocess
import sys
import tomllib
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

PROTOCOL = Path(__file__).resolve().parent.parent / "experiments" / "protocol.toml"
REQUIRED = ("seed", "runs_dir", "data", "reproduce", "dev_protocol", "search", "final", "holdout")


def load_protocol(path: Path = PROTOCOL) -> dict:
    path = Path(path).resolve()
    with open(path, "rb") as f:
        p = tomllib.load(f)
    missing = [k for k in REQUIRED if k not in p]
    if missing:
        raise ValueError(f"protocol {path} missing {', '.join(missing)}")
    p["_root"] = path.parent.parent  # relative paths resolve against the protocol file's grandparent
    p["_path"] = path
    return p


def resolve(protocol: dict, rel: str) -> Path:
    return Path(protocol["_root"]) / rel


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git(root: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=root, check=True, capture_output=True, text=True).stdout.strip()


def _version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def provenance(protocol: dict) -> dict:
    root = Path(protocol["_root"])
    path = protocol.get("_path")
    return {
        "git_commit": _git(root, "rev-parse", "HEAD"),
        "git_dirty": bool(_git(root, "status", "--porcelain")),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": {n: _version(n) for n in protocol["provenance"]["packages"]},
        "protocol_sha256": sha256_file(path) if path else None,
    }


def require_clean(paths: list[Path]) -> None:
    """Refuse when any path has uncommitted changes (staged, unstaged or untracked)."""
    paths = [Path(p) for p in paths]
    root = paths[0] if paths[0].is_dir() else paths[0].parent
    dirty = _git(root, "status", "--porcelain", "--", *map(str, paths))
    if dirty:
        raise RuntimeError(f"uncommitted changes; commit them before running:\n{dirty}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m qexp.protocol")
    sub = ap.add_subparsers(dest="cmd", required=True)
    h = sub.add_parser("hash", help="print sha256 of each file")
    h.add_argument("files", nargs="+", type=Path)
    a = ap.parse_args(argv)
    for f in a.files:
        print(f"{f}\t{sha256_file(f)}")


if __name__ == "__main__":
    main()
