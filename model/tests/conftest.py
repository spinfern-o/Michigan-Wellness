import shutil
from pathlib import Path

import pytest

from qexp.protocol import load_protocol

FIX = Path(__file__).parent / "fixtures"


@pytest.fixture
def fixture_protocol(tmp_path):
    """The repo protocol, rooted in tmp_path, with tiny fixture data under the repo's file names."""
    p = load_protocol()
    data = tmp_path / "data"
    data.mkdir()
    for src, key in ((FIX / "umich_emotion_seed.csv", "seed_csv"), (FIX / "qexp" / "dev.csv", "dev_csv"),
                     (FIX / "qexp" / "bench.csv", "benchmark_csv")):
        shutil.copy(src, tmp_path / p["data"][key])
    p["_root"] = tmp_path
    p["dev_protocol"]["folds"] = 3
    p["final"]["bootstrap_resamples"] = 200
    p["search"]["max_trials"] = 8
    return p
