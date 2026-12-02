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


def check_frozen(protocol: dict) -> None:
    """Tamper-evidence against the owner's freeze tag: frozen paths unchanged, append-only paths only appended to."""
    root, fz = Path(protocol["_root"]), protocol["freeze"]
    tag = fz["tag"]
    if subprocess.run(["git", "rev-parse", "-q", "--verify", f"refs/tags/{tag}"], cwd=root, capture_output=True).returncode:
        raise RuntimeError(f"freeze tag {tag} missing: the owner commits the protocol and runs `git tag {tag}`")
    problems = [f"frozen path changed since {tag}: {p}"
                for p in _git(root, "diff", "--relative", "--no-renames", "--name-only", tag, "--", *fz["frozen"]).splitlines()]
    # allowlist: anything else under the root that changed (committed, staged, unstaged or untracked) must be append-only,
    # regenerated or unfrozen, e.g. a new numpy.py that would shadow numpy under `python -m`
    allowed = fz["append_only"] + fz["regenerated"] + fz["unfrozen"]
    changed = _git(root, "diff", "--relative", "--no-renames", "--name-only", tag, "--", ".").splitlines()
    changed += _git(root, "ls-files", "--others", "--exclude-standard").splitlines()
    for path in sorted(set(filter(None, changed))):
        if Path(path).name not in fz["ignore_names"] and not any(path == a or path.startswith(a.rstrip("/") + "/") for a in allowed):
            problems.append(f"frozen path changed since {tag}: {path}")
    if subprocess.run(["git", "merge-base", "--is-ancestor", tag, "HEAD"], cwd=root, capture_output=True).returncode:
        problems.append(f"HEAD does not descend from {tag}: history was rewritten")
    # every commit since the tag, plus uncommitted edits: files created after the tag must also only grow
    # --no-renames: a rename would otherwise hide the deletion of an append-only file (e.g. confirmations.jsonl)
    numstat = _git(root, "log", "--relative", "--no-renames", "--numstat", "--format=", f"{tag}..HEAD", "--", *fz["append_only"]).splitlines()
    numstat += _git(root, "diff", "--relative", "--no-renames", "--numstat", "HEAD", "--", *fz["append_only"]).splitlines()
    regen = set(fz["regenerated"])
    for line in filter(None, numstat):
        _, deleted, path = line.split("\t", 2)
        if path not in regen and (deleted == "-" or int(deleted) > 0):
            problems.append(f"append-only path rewritten or deleted since {tag}: {path}")
    if problems:
        raise RuntimeError("freeze check failed:\n" + "\n".join(problems))


def _norm(name: str) -> str:
    return name.strip().lower().replace("_", "-").replace(".", "-")


def check_environment(protocol: dict) -> None:
    """Installed versions of the recorded packages must equal requirements.lock."""
    locked = {}
    for line in resolve(protocol, protocol["lock"]).read_text().splitlines():
        if "==" in line and not line.lstrip().startswith("#"):
            name, ver = line.split("==", 1)
            locked[_norm(name)] = ver.strip()
    bad = [f"{n}: installed {_version(n)}, {protocol['lock']} {locked.get(_norm(n))}"
           for n in protocol["provenance"]["packages"] if _version(n) != locked.get(_norm(n))]
    if bad:
        raise RuntimeError("environment differs from the lock file:\n" + "\n".join(bad))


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
