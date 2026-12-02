import json

import pytest
import torch

from qcnn.model import TextCNN, save_ckpt
from qcnn.tokenize import Vocab
from qexp.crisis import report, wilson
from qexp.protocol import resolve


def test_wilson_zero_of_25():
    assert wilson(0, 25, 0.95) == pytest.approx((0.0, 0.1332), abs=1e-4)


def test_wilson_all_73_clears_production_recall():
    assert wilson(73, 73, 0.95)[0] >= 0.95 and wilson(72, 72, 0.95)[0] < 0.95


def test_wilson_rejects_empty():
    with pytest.raises(ValueError):
        wilson(0, 0, 0.95)


def test_report_on_fixture(fixture_protocol, tmp_path):
    p = fixture_protocol
    seed = resolve(p, p["crisis"]["seed_csv"])
    rows = [f"pos {i},1,{s}" for s in ("dev", "test") for i in range(20)] + [f"calm {i},0,{s}" for s in ("dev", "test") for i in range(5)]
    seed.write_text("text,label,split\n" + "\n".join(rows) + "\n")
    vocab = Vocab.build([r.split(",")[0] for r in rows], min_count=1)
    vocab.save(tmp_path / "v.json")
    torch.manual_seed(13)
    ck = resolve(p, p["crisis"]["checkpoint"])
    save_ckpt(TextCNN(len(vocab.tokens), 1), ck, ["crisis"], tmp_path / "v.json")
    r = report(p)
    assert 0 < r["threshold"] < 1 and r["dev"]["recall"] == 1.0 and r["dev"]["n_pos"] == 20 and r["dev"]["n_neg"] == 5
    assert r["test"]["recall_ci"][0] <= r["test"]["recall"] <= r["test"]["recall_ci"][1]
    assert json.loads((resolve(p, p["final_dir"]) / "crisis-report.json").read_text())["threshold"] == r["threshold"]
