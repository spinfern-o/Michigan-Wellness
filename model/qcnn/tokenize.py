import json
import re
import unicodedata
from collections import Counter
from typing import Iterable

PAD, UNK = 0, 1


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    for c in "’‘ʼ":
        text = text.replace(c, "'")
    return text.lower()


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", normalize(text))


class Vocab:
    def __init__(self, tokens: list[str], emoji: dict[str, str] | None = None):
        self.tokens = tokens
        self.index = {t: i for i, t in enumerate(tokens)}
        self.emoji = dict(emoji or {})  # crisis only: emoji -> word, applied before tokenize (shipped vocab: none)

    def words(self, text: str) -> list[str]:
        for k, v in self.emoji.items():
            text = text.replace(k, f" {v} ")
        return tokenize(text)

    @classmethod
    def build(cls, texts: Iterable[str], size: int = 20000, min_count: int = 2) -> "Vocab":
        counts = Counter(t for x in texts for t in tokenize(x))
        kept = sorted((t for t, c in counts.items() if c >= min_count), key=lambda t: (-counts[t], t))
        return cls(["<pad>", "<unk>"] + kept[:size])

    def encode(self, text: str, max_len: int = 64) -> list[int]:
        ids = [self.index.get(t, UNK) for t in self.words(text)][:max_len]
        return ids + [PAD] * (max_len - len(ids))

    def save(self, path) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.tokens, f)

    @classmethod
    def load(cls, path) -> "Vocab":
        with open(path, encoding="utf-8") as f:
            return cls(json.load(f))
