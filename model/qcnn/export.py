import argparse
import json
import re
import tempfile
import unicodedata
from datetime import date
from pathlib import Path

import onnx
import torch

from qcnn.data import LABELS
from qcnn.model import load_ckpt
from qcnn.tokenize import Vocab, tokenize
from qcnn.train import main as train_main

MAX_LEN = 64
OPSET = 18  # 17 exports only via an onnx C-API fallback conversion (logs a notice); 18 is the lowest clean one
HERE = Path(__file__).resolve().parent.parent
FIXTURES = HERE / "tests" / "fixtures"
PARITY_TEXTS = ["", "   ", "🙂🙂", "I CAN’T do this anymore", "this exam is killing me lol",
                "I'm really happy with my new job", "so tired " * 50, "Can't sleep, can't eat.",
                "I‘m fine", "Iʼm okay", "ＩＭ ＯＫ"]
_fixture_ckpts: Path | None = None  # set by fixture_export so tests can reload the torch models


def predict(model, vocab: Vocab, text: str) -> list[float]:
    if not vocab.words(text):  # no-tokens rule: the model is not run
        return [0.0] * model.fc.out_features
    with torch.no_grad():
        return model(torch.tensor([vocab.encode(text, MAX_LEN)]))[0].tolist()


def finish_onnx(path: Path, vocab: Vocab | None = None) -> None:
    """Drop the exporter's per-node metadata (stack traces with local file paths) and, given a vocab, store its token
    list in the model's metadata_props so model and vocab cannot be paired wrongly. Graph and weights are unchanged."""
    m = onnx.load(str(path))
    for n in m.graph.node:
        del n.metadata_props[:]
    if vocab is not None:
        del m.metadata_props[:]
        m.metadata_props.add(key="vocab", value=json.dumps(vocab.tokens, ensure_ascii=False, separators=(",", ":")))
        if vocab.emoji:
            m.metadata_props.add(key="emoji", value=json.dumps(vocab.emoji, ensure_ascii=False, separators=(",", ":")))
    onnx.save(m, str(path))


def onnx_vocab(path: Path) -> Vocab:
    """The vocab embedded in a CNN ONNX file; raises unless it fits that model (same checks as web/src/onnxmeta.js)."""
    m = onnx.load(str(path), load_external_data=False)
    md = {p.key: p.value for p in m.metadata_props}
    if "vocab" not in md:
        raise ValueError(f"{path} has no embedded vocab: re-export it")
    v = json.loads(md["vocab"])
    rows = next((i.dims[0] for i in m.graph.initializer if i.name == "emb.weight" and i.dims), None)
    if not (isinstance(v, list) and len(v) >= 3 and all(isinstance(t, str) for t in v) and v[:2] == ["<pad>", "<unk>"]
            and len(v) == rows and len(set(v)) == len(v)):
        raise ValueError(f"{path}: embedded vocab does not fit the model ({len(v) if isinstance(v, list) else type(v).__name__} "
                         f"tokens, {rows} embedding rows)")
    return Vocab(v, _emoji(md.get("emoji"), v, path))


def _emoji(raw: str | None, tokens: list[str], path) -> dict[str, str]:
    """The declared emoji map, or {} if none; raises unless it is 1-8 well-formed, token-free keys mapping to real word
    tokens (same rule as crisisEmoji in web/src/onnxmeta.js)."""
    if raw is None:
        return {}
    try:
        e = json.loads(raw)
    except ValueError:
        e = None
    idx = {t: i for i, t in enumerate(tokens)}

    def key_ok(k):
        try:
            k.encode("utf-8")  # a lone surrogate cannot be encoded
        except UnicodeEncodeError:
            return False
        # symbols only (So), as in crisisEmoji: a space, ".", ZWJ or NBSP key would add words to every answer
        return k != "" and all(unicodedata.category(c) == "So" for c in k) and not tokenize(k)
    if not (isinstance(e, dict) and 1 <= len(e) <= 8 and all(
            key_ok(k) and isinstance(w, str) and re.fullmatch(r"[a-z0-9']+", w) and idx.get(w, 0) >= 2 for k, w in e.items())):
        raise ValueError(f"{path}: embedded emoji map is malformed")
    return e


def _to_onnx(model, path: Path, vocab: Vocab | None = None) -> int:
    prog = torch.onnx.export(model.eval(), (torch.zeros(1, MAX_LEN, dtype=torch.int64),),
                             input_names=["ids"], output_names=["probs"], dynamo=True, opset_version=OPSET)
    prog.save(str(path))
    finish_onnx(path, vocab)
    return prog.model.opset_imports[""]


def _write(out: Path, emo_pt: Path, cri_pt: Path, threshold: float, version: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    emo, ck = load_ckpt(emo_pt)
    cri, cck = load_ckpt(cri_pt)
    assert ck["labels"] == LABELS
    vocab = ck["vocab"]
    if vocab.tokens != cck["vocab"].tokens:
        raise ValueError("emotion and crisis checkpoints use different vocabs; the CNN bundle encodes both with one")
    opset = _to_onnx(emo, out / "emotion.onnx")
    _to_onnx(cri, out / "crisis.onnx", vocab)
    (out / "meta.json").write_text(json.dumps(
        {"labels": LABELS, "maxLen": MAX_LEN, "crisisThreshold": threshold, "version": version, "opset": opset}, indent=2))
    parity = [{"text": t, "ids": vocab.encode(t, MAX_LEN), "emotion": predict(emo, vocab, t),
               "crisis": predict(cri, vocab, t)[0]} for t in PARITY_TEXTS]
    (out / "parity.json").write_text(json.dumps(parity, indent=1, ensure_ascii=False))


def export_all(out: Path, ckpt: Path = HERE / "checkpoints", metrics: Path = HERE / "export" / "metrics.json") -> None:
    m = json.loads(metrics.read_text()).get("crisis") if metrics.exists() else None
    if not m:
        raise ValueError(f"{metrics} has no crisis entry: train the crisis model on real data first")
    for k in ("n_dev_pos", "n_test_pos"):
        if m.get(k, 0) < 20:
            raise ValueError(f"need at least 20 crisis positives in each of dev and test to export, got {k}={m.get(k, 0)}")
    emo = ckpt / "emotion_ft.pt"
    _write(out, emo if emo.exists() else ckpt / "emotion.pt", ckpt / "crisis.pt", m["threshold"], date.today().isoformat())


def fixture_export(out: Path) -> None:
    """Tiny CPU-trained models on the test fixtures; for JS parity tests only."""
    global _fixture_ckpts
    tmp = Path(tempfile.mkdtemp())
    _fixture_ckpts = tmp / "ck"
    from qcnn.data import _crisis_rows, load_emotion_seed, load_goemotions
    _fixture_ckpts.mkdir(parents=True)
    texts = [t for t, _ in load_goemotions(FIXTURES / "goemotions_tiny", "train") + load_emotion_seed(FIXTURES / "umich_emotion_seed.csv", "train")]
    texts += [t for t, _ in _crisis_rows(FIXTURES / "crisis_seed.csv", "train")] + PARITY_TEXTS
    Vocab.build(texts, min_count=1).save(_fixture_ckpts / "vocab.json")  # train.main reuses an existing vocab
    for task in ("emotion", "crisis"):
        train_main(["--task", task, "--cache", str(FIXTURES / "goemotions_tiny"), "--seed-dir", str(FIXTURES),
                    "--out", str(_fixture_ckpts), "--metrics", str(tmp / "m.json"), "--glove", str(FIXTURES / "glove_tiny.txt"), "--device", "cpu"])
    thr = json.loads((tmp / "m.json").read_text())["crisis"]["threshold"]
    _write(out, _fixture_ckpts / "emotion.pt", _fixture_ckpts / "crisis.pt", thr, "fixture")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixture", action="store_true")
    a = ap.parse_args()
    if a.fixture:
        fixture_export(HERE / "web" / "test" / "fixtures")
    else:
        export_all(HERE / "web" / "public")
