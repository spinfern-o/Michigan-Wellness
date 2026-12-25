"""Package the gate-cleared model for teammates: a deploy bundle zip and a weights archive, plus SHA256SUMS.

  python scripts/package_handoff.py [--out ~/model-handoff]

Writes <out>/<freeze tag>/ (outside the repo) holding:
  model-bundle-<tag>.zip     the served files of web/public (never the three test files), each matching quiz-effect.json
  model-weights-<tag>.tar.gz checkpoints/crisis.pt, the CAPS-signed crisis checkpoint (a head, or a union plus every file it
                             pins, each checked against its pinned sha), and cand-t75's two .joblib members
  SHA256SUMS                 every archive and every file inside them
Refuses unless the committed gate is ready, the head is the one CAPS signed, and the protocol is frozen.
No dataset file is ever packaged.
"""
import argparse
import hashlib
import io
import json
import sys
import tarfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from qexp.holdout import _outside_repo  # noqa: E402
from qexp.protocol import check_frozen, load_protocol, resolve  # noqa: E402

TEST_FILES = {"parity.json", "analyzer.json", "encoder-cases.json"}  # parity fixtures: never deployed
WEIGHTS = ["checkpoints/crisis.pt", "experiments/frozen/cand-t75/member0/model.joblib",
           "experiments/frozen/cand-t75/member1/head.joblib"]  # plus [crisis] checkpoint (signed) and a union's pinned members


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def served(bundle_sha: dict, bdir: Path) -> dict[str, bytes]:
    """The deployable files, each checked against the hash the gate's parity record holds."""
    out = {}
    for name, h in sorted(bundle_sha.items()):
        if name in TEST_FILES:
            continue
        b = (bdir / name).read_bytes()
        if _sha(b) != h:
            raise SystemExit(f"{name} changed since parity was recorded: rebuild with python -m qexp.browser parity")
        out[name] = b
    return out


def check_ready(protocol: dict) -> tuple[dict, dict]:
    fin = resolve(protocol, protocol["final_dir"])
    gate = json.loads((fin / "production-gate.json").read_text())
    if gate.get("ready") is not True:
        raise SystemExit("production-gate.json is not ready: run python -m qexp.final gate")
    quiz = json.loads((fin / "quiz-effect.json").read_text())
    bundle_sha = (quiz.get("browser_parity") or {}).get("bundle_sha256")
    if not bundle_sha:
        raise SystemExit("quiz-effect.json has no bundle_sha256: run python -m qexp.browser parity")
    return gate, bundle_sha


def union_members(protocol: dict, ck_bytes: bytes) -> dict[str, bytes]:
    """A crisis_union/1 checkpoint's pinned files (cnn, minilm), each matching its pinned sha; {} for any other checkpoint."""
    try:
        u = json.loads(ck_bytes)
    except (UnicodeDecodeError, json.JSONDecodeError):
        return {}
    if not isinstance(u, dict) or u.get("format") != "crisis_union/1":
        return {}
    out = {}
    for k in ("cnn", "minilm"):
        b = resolve(protocol, u[k]).read_bytes()
        if _sha(b) != u[f"{k}_sha256"]:
            raise SystemExit(f"{u[k]} does not match the sha256 the signed union pins")
        out[u[k]] = b
    return out


def package(protocol: dict, out: Path) -> Path:
    check_frozen(protocol)
    _, bundle_sha = check_ready(protocol)
    head = protocol["crisis"]["checkpoint"]
    head_b = resolve(protocol, head).read_bytes()
    lines = resolve(protocol, protocol["production"]["crisis"]["signoff"]).read_text().splitlines()
    if f"signoff: crisis-model {_sha(head_b)}" not in lines:
        raise SystemExit(f"{head} is not the crisis model CAPS signed in caps-signoff.md")
    members = union_members(protocol, head_b)
    files = served(bundle_sha, resolve(protocol, protocol["browser"]["bundle_dir"]))  # every check runs before anything is written
    tag = protocol["freeze"]["tag"]
    d = _outside_repo(protocol, out) / tag
    d.mkdir(parents=True, exist_ok=True)
    sums = []
    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, b in files.items():
            z.writestr(zipfile.ZipInfo(f"model/{name}", date_time=(2026, 1, 1, 0, 0, 0)), b)  # fixed time: same bytes in, same zip out
            sums.append((_sha(b), f"bundle/model/{name}"))
    weights = {p: resolve(protocol, p).read_bytes() for p in WEIGHTS} | members | {head: head_b}
    tbuf = io.BytesIO()
    with tarfile.open(fileobj=tbuf, mode="w:gz") as t:
        for p, b in sorted(weights.items()):
            info = tarfile.TarInfo(f"model/{p}")
            info.size, info.mtime, info.mode = len(b), 0, 0o644
            t.addfile(info, io.BytesIO(b))
            sums.append((_sha(b), f"weights/model/{p}"))
    for name, buf in ((f"model-bundle-{tag}.zip", zbuf), (f"model-weights-{tag}.tar.gz", tbuf)):
        (d / name).write_bytes(buf.getvalue())
        sums.append((_sha(buf.getvalue()), name))
    (d / "SHA256SUMS").write_text("".join(f"{h}  {n}\n" for h, n in sorted(sums, key=lambda x: x[1])))
    print(f"wrote {len(files)} served files and {len(weights)} weight files to {tag}/")
    return d


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python scripts/package_handoff.py")
    ap.add_argument("--out", type=Path, default=Path.home() / "model-handoff")
    package(load_protocol(), ap.parse_args(argv).out)


if __name__ == "__main__":
    main()
