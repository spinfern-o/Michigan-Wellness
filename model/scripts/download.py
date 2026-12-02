"""Fetch GoEmotions and GloVe 6B 100d into model/.cache (skips files already present)."""
import urllib.request
import zipfile
from pathlib import Path

CACHE = Path(__file__).resolve().parent.parent / ".cache"
GO = "https://raw.githubusercontent.com/google-research/google-research/master/goemotions/data/"
GLOVE_ZIP = "https://huggingface.co/stanfordnlp/glove/resolve/main/glove.6B.zip"
GLOVE = "glove.6B.100d.txt"


def fetch(url: str, dest: Path) -> None:
    if not dest.exists():
        print("downloading", url)
        urllib.request.urlretrieve(url, dest)


def main() -> None:
    CACHE.mkdir(exist_ok=True)
    for name in ["train.tsv", "dev.tsv", "test.tsv", "emotions.txt", "ekman_mapping.json"]:
        fetch(GO + name, CACHE / name)
    if not (CACHE / GLOVE).exists():
        zp = CACHE / "glove.6B.zip"
        fetch(GLOVE_ZIP, zp)
        with zipfile.ZipFile(zp) as z:
            z.extract(GLOVE, CACHE)
        zp.unlink()


if __name__ == "__main__":
    main()
