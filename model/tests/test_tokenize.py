from qcnn.tokenize import normalize, tokenize, Vocab
def test_tokenize_rules():
    assert tokenize("I CAN’T do this!!") == ["i", "can't", "do", "this"]
    assert tokenize("   ") == [] and tokenize("🙂🙂") == []
def test_vocab_order_and_specials():
    v = Vocab.build(["b a a", "b a c"], size=10, min_count=2)
    assert v.tokens == ["<pad>", "<unk>", "a", "b"]   # count desc, then alphabetical; c dropped (count 1)
def test_encode_pad_truncate_unk():
    v = Vocab.build(["a a"], size=10, min_count=1)
    assert v.encode("a zz", max_len=4) == [2, 1, 0, 0]
    assert len(v.encode("a " * 100, max_len=64)) == 64
def test_save_load_roundtrip(tmp_path):
    v = Vocab.build(["a a b b"], size=10, min_count=1); v.save(tmp_path / "v.json")
    assert Vocab.load(tmp_path / "v.json").tokens == v.tokens
def test_vocab_size_counts_words_only():
    assert Vocab.build(["b a a", "b a c"], size=1, min_count=1).tokens == ["<pad>", "<unk>", "a"]
def test_vocab_emoji_maps_before_tokenizing():
    v = Vocab(["<pad>", "<unk>", "skull", "gun", "dead"], {"💀": "skull", "🔫": "gun"})
    assert v.words("dead💀🔫") == ["dead", "skull", "gun"]
    assert v.encode("💀", 4) == [2, 0, 0, 0] and v.words("😭") == []
    assert Vocab(["<pad>", "<unk>", "skull", "dead"]).words("dead💀") == ["dead"]
    assert Vocab(["<pad>", "<unk>", "skull", "dead"]).emoji == {}
