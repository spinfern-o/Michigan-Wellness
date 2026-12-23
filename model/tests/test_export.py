import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest
import torch

from qcnn.data import LABELS
from qcnn.export import PARITY_TEXTS, _write, export_all, fixture_export, onnx_vocab, predict
from qcnn.model import TextCNN, load_ckpt, save_ckpt
from qcnn.tokenize import Vocab


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    out = tmp_path_factory.mktemp("bundle")
    fixture_export(out)
    return out


def test_onnx_matches_torch(bundle):
    vocab = onnx_vocab(bundle / "crisis.onnx")
    for name in ("emotion", "crisis"):
        sess = ort.InferenceSession(str(bundle / f"{name}.onnx"))
        assert sess.get_inputs()[0].name == "ids" and sess.get_outputs()[0].name == "probs"
        # torch model rebuilt from the bundle's own weights is not available; compare via parity.json
        par = json.loads((bundle / "parity.json").read_text())
        assert len(par) == len(PARITY_TEXTS)
        for e in par:
            ids = np.array([e["ids"]], dtype=np.int64)
            assert ids.shape == (1, 64) and e["ids"] == vocab.encode(e["text"])
            got = sess.run(None, {"ids": ids})[0][0]
            if any(e["ids"]):
                want = np.array(e["emotion"] if name == "emotion" else [e["crisis"]])
                assert np.abs(got - want).max() < 1e-5, (name, e["text"])


def test_meta_and_sizes(bundle):
    meta = json.loads((bundle / "meta.json").read_text())
    assert meta["labels"] == LABELS and meta["maxLen"] == 64
    assert 0 < meta["crisisThreshold"] < 1 and isinstance(meta["opset"], int)
    for f in bundle.glob("*.onnx"):
        assert f.stat().st_size < 10_000_000
    assert {p.name for p in bundle.iterdir()} == {"emotion.onnx", "crisis.onnx", "meta.json", "parity.json"}


def test_no_token_texts_give_zeros(bundle):
    par = {e["text"]: e for e in json.loads((bundle / "parity.json").read_text())}
    for t in ("", "   ", "🙂🙂"):
        assert par[t]["emotion"] == [0.0] * 7 and par[t]["crisis"] == 0
    assert any(par[t]["crisis"] > 0 for t in par if t.strip() and any(par[t]["ids"]))


def test_predict_matches_torch_eval(bundle, tmp_path):
    from qcnn import export
    ck = export._fixture_ckpts
    model, _ = load_ckpt(ck / "emotion.pt")
    vocab = onnx_vocab(bundle / "crisis.onnx")
    assert vocab.tokens == load_ckpt(ck / "crisis.pt")[1]["vocab"].tokens
    sess = ort.InferenceSession(str(bundle / "emotion.onnx"))
    for t in PARITY_TEXTS:
        want = predict(model, vocab, t)
        got = sess.run(None, {"ids": np.array([vocab.encode(t)], dtype=np.int64)})[0][0] if any(vocab.encode(t)) else [0.0] * 7
        assert np.abs(np.array(got) - np.array(want)).max() < 1e-5


def test_real_export_refuses_without_enough_crisis_positives(tmp_path):
    m = tmp_path / "m.json"
    m.write_text(json.dumps({"emotion": {}}))
    with pytest.raises(ValueError, match="crisis"):
        export_all(tmp_path / "o", metrics=m)
    for dev, test in ((19, 25), (25, 19)):
        m.write_text(json.dumps({"crisis": {"n_dev_pos": dev, "n_test_pos": test, "threshold": 0.3}}))
        with pytest.raises(ValueError, match="20"):
            export_all(tmp_path / "o", metrics=m)


def test_parity_ids_use_real_vocab(bundle):
    par = json.loads((bundle / "parity.json").read_text())
    assert any(sum(i > 1 for i in e["ids"]) > 3 for e in par)


def test_onnx_vocab_missing_raises(bundle):
    with pytest.raises(ValueError, match="no embedded vocab"):
        onnx_vocab(bundle / "emotion.onnx")


def test_write_refuses_different_vocabs(tmp_path):
    for name, toks in (("emotion", ["<pad>", "<unk>", "a"]), ("crisis", ["<pad>", "<unk>", "b"])):
        Vocab(toks).save(tmp_path / f"{name}.json")
        save_ckpt(TextCNN(3, len(LABELS) if name == "emotion" else 1), tmp_path / f"{name}.pt",
                  LABELS if name == "emotion" else ["crisis"], tmp_path / f"{name}.json")
    with pytest.raises(ValueError, match="different vocabs"):
        _write(tmp_path / "o", tmp_path / "emotion.pt", tmp_path / "crisis.pt", 0.5, "t")


def _restamp(src, dst, raw):
    import onnx
    m = onnx.load(str(src))
    del m.metadata_props[:]
    if raw is not None:
        m.metadata_props.add(key="vocab", value=raw)
    onnx.save(m, str(dst))


@pytest.mark.parametrize("raw", ["[]", "[1,2,3]", '["i","want","to","die"]', "not json", '{"a":1}',
                                 "SHORT", "LONG", "SWAPPED", "NUL", "DUP"])
def test_onnx_vocab_rejects_vocab_that_does_not_fit(bundle, tmp_path, raw):
    v = onnx_vocab(bundle / "crisis.onnx").tokens
    raw = {"SHORT": json.dumps(v[:-1]), "LONG": json.dumps(v + ["x"]), "SWAPPED": json.dumps([v[1], v[0], *v[2:]]),
           "NUL": json.dumps(v[:-1] + [None]), "DUP": json.dumps(v[:-1] + [v[2]])}.get(raw, raw)
    _restamp(bundle / "crisis.onnx", tmp_path / "c.onnx", raw)
    with pytest.raises(ValueError):
        onnx_vocab(tmp_path / "c.onnx")
    _restamp(bundle / "crisis.onnx", tmp_path / "ok.onnx", json.dumps(v))
    assert onnx_vocab(tmp_path / "ok.onnx").tokens == v


def test_exported_onnx_has_no_local_paths(bundle):
    import onnx
    for f in ("emotion.onnx", "crisis.onnx"):
        b = (bundle / f).read_bytes()
        assert b"/Users/" not in b and str(Path.home()).encode() not in b and str(Path(__file__).parent.parent).encode() not in b, f
        assert not any(n.metadata_props for n in onnx.load(str(bundle / f)).graph.node)


EMOJI = {"💀": "skull", "🔫": "gun"}


def _mapped(tokens):
    v = list(tokens)
    for w in ("skull", "gun"):
        if w not in v:
            v[-1 if w == "skull" else -2] = w
    return Vocab(v, EMOJI)


def test_emoji_map_predict_and_onnx_round_trip(bundle, tmp_path):
    import onnx
    import shutil
    from qcnn import export
    from qcnn.export import finish_onnx
    m, ck = load_ckpt(export._fixture_ckpts / "crisis.pt")
    vm = _mapped(ck["vocab"].tokens)
    assert predict(m, vm, "💀") == predict(m, vm, "skull") and predict(m, ck["vocab"], "💀") == [0.0]
    shutil.copy(bundle / "crisis.onnx", tmp_path / "c.onnx")
    finish_onnx(tmp_path / "c.onnx", vm)
    assert {p.key for p in onnx.load(str(tmp_path / "c.onnx")).metadata_props} == {"vocab", "emoji"}
    got = onnx_vocab(tmp_path / "c.onnx")
    assert got.emoji == EMOJI and got.tokens == vm.tokens
    assert onnx_vocab(bundle / "crisis.onnx").emoji == {}


BAD_EMOJI = ["[]", "{}", "null", '"x"', '{"💀":"notinvocab"}', '{"a":"skull"}', '{"💀":"Skull"}', '{"💀":7}',
             '{"\\ud83d":"skull"}', '{"💀":"<unk>"}', "NINE", "not json",
             '{" ":"skull"}', '{".":"skull"}', '{"\\u200d":"skull"}', '{"\\u00a0":"skull"}', '{"💀 ":"skull"}']


@pytest.mark.parametrize("raw", BAD_EMOJI)
def test_onnx_vocab_rejects_malformed_emoji_map(bundle, tmp_path, raw):
    import onnx
    vm = _mapped(onnx_vocab(bundle / "crisis.onnx").tokens)
    if raw == "NINE":
        raw = json.dumps({chr(0x1F600 + i): "skull" for i in range(9)})
    m = onnx.load(str(bundle / "crisis.onnx"))
    del m.metadata_props[:]
    m.metadata_props.add(key="vocab", value=json.dumps(vm.tokens))
    m.metadata_props.add(key="emoji", value=raw)
    onnx.save(m, str(tmp_path / "c.onnx"))
    with pytest.raises(ValueError):
        onnx_vocab(tmp_path / "c.onnx")
