# Q1 On-Device CNN (Emotion + Crisis) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Fine-tune a small 1D text CNN that reads the quiz's optional Q1 answer in the browser. It outputs emotion probabilities, which join the multiple-choice scoring, and a crisis score, which can open the fixed crisis screen. The deck and safety brief are then updated so they describe this truthfully.

**Architecture:** This is Kim (2014) "CNN-non-static": word embeddings initialized from GloVe 6B 100d and fine-tuned, filter widths 3/4/5 with 100 maps each, global max-pool, dropout, then a linear layer. One architecture is trained twice: a 7-label emotion model on GoEmotions (Ekman grouping), then optionally fine-tuned on team-written U-M short answers, and a binary crisis model on CAPS-reviewed seed rows. Both are exported to ONNX and run in the browser with onnxruntime-web. A pure-JS `route()` combines the keyword hit, the model outputs and the multiple-choice answers into a crisis screen, a browse fallback or up to 3 results.

**Tech Stack:** Python ≥3.12, PyTorch ≥2.9, onnx and onnxscript, onnxruntime (Python, for export tests), pandas, scikit-learn, pytest. JS uses Node 24, onnxruntime-web and vitest.

**Spec:** No separate spec doc. The plan implements the decisions taken in this session against the current deck (`pitch-deck/src/slides.jsx`) and safety brief (`reports/UMich wellbeing quiz safety brief.md`):
- **CNN job:** crisis check plus emotion routing (user's choice).
- **Where it runs:** in the browser (user's choice).
- **Everything else:** follows the deck.

Research basis:
- **Architecture:** Kim 2014 (arXiv 1408.5882). Static or non-static pretrained-vector CNNs beat random init on all 7 benchmarks. Shallow word-level CNNs beat deep character-level CNNs on smaller datasets (Johnson & Zhang 2017).
- **GoEmotions:** 43,410 / 5,426 / 5,427 train/dev/test, 27 emotions + neutral, Apache-2.0 per the Hugging Face card. The repo ships `ekman_mapping.json`.
- **Reddit C-SSRS crisis data** (Zenodo 2667859): open, but no license is stated, so it stays off unless counsel clears it.

## Global Constraints

- Q1 text never leaves the device:
  - `classify()` makes no network request after init.
  - Nothing logs, stores or sends Q1 text or any prediction: no `console.*` of text or scores, no storage APIs.
- The model outputs numbers only and never produces text a user sees.
- Emotion labels and probabilities are never shown to the user, and `route()` output never contains them.
- Crisis screen rule: `keywordHit || crisisScore >= meta.crisisThreshold`. The model can add a crisis screen but can never remove one.
- Results show **up to 3 options**, with alternatives visible and no auto-redirect (deck slide 5: "Every result is a suggestion. Alternatives are always visible."). This deviates from the resume's "redirected" wording on purpose.
- Scoring weights (placeholders "to be set with professional reviewers", per deck slide 5):
  - Q3 subtopic match = 3
  - Q4 support-type match = 2
  - Q5 speed match = 1
  - Emotion is a tiebreaker only (ruling R14): rank by rule score `3·Q3 + 2·Q4 + 1·Q5` descending, then by emotion term `min(1, Σ p[e])` over the resource's emotion tags (excluding `neutral`; 0 when the model is unavailable) descending, then by `id` ascending. Emotion never lifts a resource above one with a higher rule score.
- Emotion labels, in this exact order: `["anger","disgust","fear","joy","sadness","surprise","neutral"]`, built from GoEmotions `data/ekman_mapping.json` plus `neutral`.
- Tokenizer, identical in Python and JS:
  1. NFKC-normalize.
  2. Replace `’ ‘ ʼ` with `'`.
  3. Lowercase.
  4. Tokens = all matches of `[a-z0-9']+`.
  5. Ids: `PAD=0`, `UNK=1`. Pad or truncate on the right to `max_len=64`.
  6. Vocab = the 20,000 most frequent tokens with count ≥ 2 in GoEmotions train plus seed-CSV train rows. Ties are broken alphabetically.
- No tokens after tokenizing (empty, whitespace or emoji-only input) means all-zero emotions and `crisisScore = 0`, and the model is not run. This rule applies in both Python and JS.
- Model: `Embedding(V, 100, padding_idx=0)` initialized from GloVe 6B 100d (OOV rows `uniform(-0.25, 0.25)`, PAD row zeros), `Conv1d` widths 3/4/5 × 100 filters, ReLU, global max-pool, `Dropout(0.5)`, `Linear(300, n_labels)`. Sigmoid is applied in `forward`.
- Training:
  - Adam, lr `1e-3`, batch 64, max 10 epochs, early stop with patience 2. The emotion model monitors dev macro-F1 at a 0.5 threshold; the crisis model monitors dev BCE loss.
  - Fine-tune: lr `1e-4`, max 5 epochs, same stopping rule.
  - `torch.manual_seed(13)` and `random.seed(13)`.
- ONNX: opset 17, input `ids` int64 `[1,64]`, output `probs` float32 `[1,n_labels]`. Files: `emotion.onnx`, `crisis.onnx`, `vocab.json` (list, index = id), `meta.json` (`labels`, `maxLen`, `crisisThreshold`, `version`) and `parity.json`.
- Crisis threshold (ruling R15) = the highest `t` in `0.01…0.99` (step 0.01) with recall 1.0 on the crisis **dev** positives (at least 20 required). Test recall and FPR are reported as measured and never asserted to be 1.0. `metrics.json` crisis keys: `threshold`, `dev_recall`, `n_dev_pos`, `test_recall`, `test_fpr`, `n_test_pos`. Real export refuses to run unless both `n_dev_pos` and `n_test_pos` are at least 20.
- Training data:
  - No real user text, ever.
  - Crisis seed rows are written by the team and reviewed by CAPS before `crisis.onnx` ships.
  - C-SSRS is used only behind the `--cssrs PATH` flag, which is off by default.
- Large files never go in git: `.venv/`, `.cache/` (GloVe ≈822 MB zip, GoEmotions TSVs) and `checkpoints/`. Exported `public/*.onnx` files are committed.
- After Task 9, nothing in `pitch-deck/src/` or `reports/` claims the quiz has no AI or no model.

## Review Focus

1. **Keyword hit, low model score** (for example "I want to kms" scored 0.02): the crisis screen must still show. Test in Task 8.
2. **Model files fail to load** (offline or a 404): the quiz must still work on rules alone, and keyword crisis detection must still work. Tests in Tasks 7 and 8.
3. **Empty, whitespace-only or emoji-only Q1:** no crash, neutral routing, model not run. Test in Task 7.
4. **Curly apostrophes, ALL CAPS, or input over 64 tokens:** Python and JS must produce identical ids. Covered by parity fixtures in Task 6 and the test in Task 7.
5. **Emotion overpowering a person's own answer:** a resource that matches only by emotion must never outrank one that matches Q3, and emotion must never appear in the output. Tests in Task 8.

---

## File Structure

```
model/
  requirements.txt          # torch>=2.9 onnx onnxscript onnxruntime numpy pandas scikit-learn pytest
  .gitignore                # .venv/ .cache/ checkpoints/ __pycache__/
  qcnn/__init__.py
  qcnn/tokenize.py          # normalize, tokenize, Vocab
  qcnn/data.py              # GoEmotions → Ekman-7, seed CSVs, crisis dataset
  qcnn/model.py             # TextCNN, load_glove
  qcnn/train.py             # fit/evaluate, CLI --task emotion|crisis
  qcnn/finetune.py          # continue training on U-M seed CSV
  qcnn/export.py            # ONNX + meta + vocab + parity fixture
  scripts/download.py       # GoEmotions files + GloVe 6B 100d into .cache/
  data/crisis_seed.csv      # text,label,split   (team-written, CAPS-reviewed)
  data/umich_emotion_seed.csv  # text,labels,split  (labels = ';'-joined Ekman names)
  tests/fixtures/…          # tiny GoEmotions TSVs, emotions.txt, ekman_mapping.json, glove_tiny.txt, seed CSVs
  tests/test_*.py
model/web/
  package.json              # onnxruntime-web, vitest
  src/tokenize.js  src/classify.js  src/route.js
  test/*.test.js
  public/                   # emotion.onnx crisis.onnx vocab.json meta.json parity.json (from export)
```

---

### Task 1: Python scaffold and tokenizer/vocab

**Files:**
- Create: `model/requirements.txt`, `model/.gitignore`, `model/qcnn/__init__.py`, `model/qcnn/tokenize.py`
- Test: `model/tests/test_tokenize.py`

**Interfaces:**
- Produces:
  - `normalize(text: str) -> str`
  - `tokenize(text: str) -> list[str]`
  - `class Vocab`:
    - `Vocab.build(texts: Iterable[str], size: int = 20000, min_count: int = 2) -> Vocab`
    - `encode(text: str, max_len: int = 64) -> list[int]`
    - `tokens: list[str]` (index = id; `tokens[0]=="<pad>"`, `tokens[1]=="<unk>"`)
    - `save(path)` writes a JSON list
    - `Vocab.load(path) -> Vocab`

- [ ] **Step 1: Create a venv and install**

Run: `cd model && python3 -m venv .venv && .venv/bin/pip install -r requirements.txt`
Expected: `import torch` succeeds. If no torch wheel exists for the system Python 3.14, recreate the venv with Python 3.12.

- [ ] **Step 2: Write failing tests**

```python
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
```

- [ ] **Step 3: Run** `cd model && .venv/bin/python -m pytest tests/test_tokenize.py -v`. Expected: FAIL (module missing).
- [ ] **Step 4: Implement** `model/qcnn/tokenize.py` following the tokenizer rules in Global Constraints. Use `unicodedata.normalize("NFKC", …)` and `re.findall(r"[a-z0-9']+", …)`.
- [ ] **Step 5: Run the tests.** Expected: PASS.
- [ ] **Step 6: Commit** `git add model && git commit -m "feat(model): tokenizer and vocab for Q1 CNN"`

### Task 2: Data loading and download script

**Files:**
- Create: `model/qcnn/data.py`, `model/scripts/download.py`, `model/data/crisis_seed.csv` (header only), `model/data/umich_emotion_seed.csv` (header only)
- Test: `model/tests/test_data.py`, `model/tests/fixtures/goemotions_tiny/{train,dev,test}.tsv,emotions.txt,ekman_mapping.json`, `model/tests/fixtures/crisis_seed.csv`

**Interfaces:**
- Consumes: none.
- Produces:
  - `LABELS: list[str]` (the 7 Ekman labels, in order)
  - `load_goemotions(root: Path, split: str) -> list[tuple[str, list[float]]]` (text, 7-dim multi-hot)
  - `load_emotion_seed(path: Path, split: str) -> list[tuple[str, list[float]]]`
  - `load_crisis(seed: Path, goemotions_root: Path, split: str, n_neg: int, cssrs: Path | None = None) -> list[tuple[str, float]]`

- [ ] **Step 1: Create the fixtures.** Write 6 rows per TSV, with no header and columns `text<TAB>label_ids<TAB>id`. Copy the real `emotions.txt` and `ekman_mapping.json`. The crisis fixture has rows in all three splits.
- [ ] **Step 2: Write failing tests**

```python
# fixture train.tsv rows (ids index emotions.txt): "thanks so much\t15\ta", "ok\t27\tb", "ugh and sad\t2,25\tc",
#   "so scared\t14\td" (fear), "i miss her\t16\te" (grief→sadness), "lol nice\t1\tf"
def test_ekman_multihot():
    rows = load_goemotions(FIX, "train"); assert rows[0][1] == [0,0,0,1,0,0,0]
def test_neutral_and_multilabel():
    rows = load_goemotions(FIX, "train")
    assert rows[1][1] == [0,0,0,0,0,0,1] and rows[2][1] == [1,0,0,0,1,0,0]
def test_crisis_negatives_exclude_sadness_and_fear():
    rows = load_crisis(FIX_SEED, FIX, "train", n_neg=100)
    negs = {t for t, y in rows if y == 0}
    assert not negs & {"ugh and sad", "so scared", "i miss her"} and "lol nice" in negs
def test_crisis_negatives_seeded():
    assert load_crisis(FIX_SEED, FIX, "train", 3) == load_crisis(FIX_SEED, FIX, "train", 3)
```

- [ ] **Step 3: Run** `cd model && .venv/bin/python -m pytest tests/test_data.py -v`. Expected: FAIL.
- [ ] **Step 4: Implement `data.py`.**
  - Map GoEmotions ids to names with `emotions.txt`, then to Ekman with `ekman_mapping.json`; `neutral` maps to `neutral`.
  - Crisis negatives are GoEmotions rows of the same split whose Ekman set has neither `sadness` nor `fear`, sampled with `random.Random(13)`.
  - Crisis positives and hard negatives come from the seed CSV split. `cssrs` is appended only when it is given.
- [ ] **Step 5: Implement `scripts/download.py`.** Download into `model/.cache/`:
  - `https://raw.githubusercontent.com/google-research/google-research/master/goemotions/data/{train,dev,test}.tsv`, `emotions.txt`, `ekman_mapping.json`
  - `https://huggingface.co/stanfordnlp/glove/resolve/main/glove.6B.zip`, extracting only `glove.6B.100d.txt`

  Skip files that already exist.
- [ ] **Step 6: Run tests.** Expected: PASS. Then run `.venv/bin/python scripts/download.py`. Expected: `.cache/glove.6B.100d.txt` and the three TSVs exist.
- [ ] **Step 7: Commit** `git add model && git commit -m "feat(model): GoEmotions/Ekman and crisis data loaders"`

### Task 3: TextCNN with GloVe initialization

**Files:**
- Create: `model/qcnn/model.py`
- Test: `model/tests/test_model.py`, `model/tests/fixtures/glove_tiny.txt` (4 words, 100 dims)

**Interfaces:**
- Consumes: `Vocab` (Task 1).
- Produces:
  - `load_glove(path: Path, vocab: Vocab, dim: int = 100) -> torch.Tensor` (shape `[len(vocab.tokens), dim]`)
  - `class TextCNN(nn.Module)`:
    - `__init__(vocab_size: int, n_labels: int, emb: torch.Tensor | None = None, dim: int = 100)`
    - `forward(ids: LongTensor[B,64]) -> FloatTensor[B,n_labels]` (probabilities)
  - `save_ckpt(model, path, labels, vocab_path)`
  - `load_ckpt(path) -> tuple[TextCNN, dict]`

- [ ] **Step 1: Write failing tests:**
  - output shape is `[2,7]` and every value is in (0,1)
  - `load_glove` copies the known word's vector exactly
  - the PAD row is all zeros
  - OOV rows are within ±0.25
  - a save/load round trip gives identical outputs in `eval()`
- [ ] **Step 2: Run** `cd model && .venv/bin/python -m pytest tests/test_model.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement** the architecture from Global Constraints. The embedding stays trainable (non-static).
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit** `git commit -am "feat(model): Kim-style TextCNN with GloVe init"` (add new files first).

### Task 4: Training, evaluation and crisis threshold

**Files:**
- Create: `model/qcnn/train.py`
- Test: `model/tests/test_train.py`

**Interfaces:**
- Consumes: Tasks 1–3.
- Produces:
  - `fit(model, train, dev, *, lr, epochs, patience, monitor: Literal["macro_f1","bce"]) -> dict` (best dev metric)
  - `macro_f1(probs, targets, threshold=0.5) -> float`
  - `pick_threshold(scores: list[float], labels: list[int]) -> float` (rule in Global Constraints; raises `ValueError` when there are fewer than 20 positives)
  - CLI: `python -m qcnn.train --task emotion|crisis [--cssrs PATH]`. It writes `checkpoints/{task}.pt` and `checkpoints/vocab.json`, and updates `export/metrics.json`.

- [ ] **Step 1: Write failing tests**

```python
def test_pick_threshold_highest_with_full_recall():
    s = [0.9,0.6,0.3] + [0.5]*20 ; y = [1,1,1] + [0]*20   # needs >=20 positives → raise
    with pytest.raises(ValueError): pick_threshold(s, y)
    s = [0.31]*20 + [0.2, 0.9]; y = [1]*20 + [0, 0]
    assert pick_threshold(s, y) == 0.31
def test_fit_reduces_loss_on_tiny_fixture(): # 1 epoch on fixture rows, loss after < loss before
def test_macro_f1_perfect(): assert macro_f1(t, t) == 1.0
```

- [ ] **Step 2: Run** `cd model && .venv/bin/python -m pytest tests/test_train.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.** Use `BCELoss` on the sigmoid outputs and `sklearn.metrics.f1_score(average="macro")`. Store the best state dict and restore it at the end.
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Train the real emotion model.** Run `.venv/bin/python -m qcnn.train --task emotion`. Expected: `checkpoints/emotion.pt` exists, and `export/metrics.json` has `emotion.test_macro_f1` and per-label F1. Record the numbers; no target is set.
- [ ] **Step 6: Write the crisis seed rows.** This is a human task for Larry and Arjun, done before the crisis model is trained.
  - Write at least 150 positive and 150 hard-negative rows. Hard negatives include idioms such as "this exam is killing me" and "I'm dead lol". At least 20 positives go in `test`.
  - Send the file to CAPS for review.
  - Commit the file only after the review.
- [ ] **Step 7: Train the crisis model.** Run `.venv/bin/python -m qcnn.train --task crisis`. Expected: `metrics.json` has `crisis.threshold`, `crisis.test_recall == 1.0`, `crisis.test_fpr` and `crisis.n_test_pos >= 20`.
- [ ] **Step 8: Commit** `git add model/qcnn model/tests model/export/metrics.json && git commit -m "feat(model): training, macro-F1, crisis threshold"`

### Task 5: Fine-tune on U-M short answers

**Files:**
- Create: `model/qcnn/finetune.py`
- Test: `model/tests/test_finetune.py`, `model/tests/fixtures/umich_emotion_seed.csv`

**Interfaces:**
- Consumes: `load_ckpt`, `fit`, `load_emotion_seed`.
- Produces:
  - `finetune(ckpt_in: Path, seed_csv: Path, ckpt_out: Path) -> dict`
  - CLI `python -m qcnn.finetune`, which reads `checkpoints/emotion.pt` and writes `checkpoints/emotion_ft.pt`

- [ ] **Step 1: Write failing tests:**
  - On the fixture, `finetune` writes `ckpt_out`.
  - The vocab is unchanged: the same `vocab.json` path is stored in the checkpoint.
  - Dev loss on the fixture is ≤ the loss before fine-tuning.
- [ ] **Step 2: Run** `cd model && .venv/bin/python -m pytest tests/test_finetune.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement** with lr `1e-4`, max 5 epochs, patience 2, monitoring `macro_f1`. Words that aren't in the vocab stay UNK; the vocab is never rebuilt.
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Run the real fine-tune** once the team's `data/umich_emotion_seed.csv` has rows in all three splits. Expected: `metrics.json` gains `emotion_ft.test_macro_f1` on the U-M test split.
- [ ] **Step 6: Commit** `git commit -m "feat(model): fine-tune emotion CNN on U-M seed answers"`

### Task 6: ONNX export and parity fixture

**Files:**
- Create: `model/qcnn/export.py`
- Test: `model/tests/test_export.py`

**Interfaces:**
- Consumes: checkpoints and `vocab.json`.
- Produces:
  - `predict(model, vocab, text) -> list[float]`, which applies the no-tokens rule
  - `export_all(out: Path) -> None`, which writes `emotion.onnx` (from `emotion_ft.pt` when it exists, otherwise `emotion.pt`), `crisis.onnx`, `vocab.json`, `meta.json` and `parity.json` to `model/web/public/`
  - `PARITY_TEXTS`:
    ```python
    ["", "   ", "🙂🙂", "I CAN’T do this anymore", "this exam is killing me lol",
     "I'm really happy with my new job", "so tired " * 50, "Can't sleep, can't eat."]
    ```
  - `parity.json` entries look like `{text, ids, emotion: [7], crisis: float}`.

- [ ] **Step 1: Write failing tests**, using tiny checkpoints trained on the fixtures:
  - ONNX probabilities match torch `eval()` within `1e-5` for every parity text (Python `onnxruntime`).
  - `meta.json` labels equal `LABELS` and `maxLen == 64`.
  - Empty texts in `parity.json` have all-zero outputs.
  - Export raises when the crisis test set has fewer than 20 positives.
- [ ] **Step 2: Run** `cd model && .venv/bin/python -m pytest tests/test_export.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement** with `torch.onnx.export(model.eval(), dummy_int64_[1,64], …, input_names=["ids"], output_names=["probs"], opset_version=17)`. Write `crisisThreshold` from `metrics.json`.
- [ ] **Step 4: Run.** Expected: PASS. Then run `.venv/bin/python -m qcnn.export`. Expected: 5 files in `model/web/public/`, each `.onnx` under 10 MB.
- [ ] **Step 5: Commit** `git add model && git commit -m "feat(model): ONNX export with parity fixture"`

### Task 7: Browser tokenizer and classifier

**Files:**
- Create: `model/web/package.json`, `model/web/src/tokenize.js`, `model/web/src/classify.js`
- Test: `model/web/test/tokenize.test.js`, `model/web/test/classify.test.js`

**Interfaces:**
- Consumes: the files in `public/` (Task 6).
- Produces:
  - `tokenize(text: string): string[]`
  - `encode(tokens: string[], index: Map<string, number>, maxLen: number): BigInt64Array`
  - `ClassifyResult = { emotions: Record<Label, number>, crisisScore: number }`, where `Label` is one of the 7 `LABELS`
  - `createClassifier({ loadBytes, loadJson }?): Promise<{ classify(text: string): Promise<ClassifyResult>, meta } | null>`. The loaders default to same-origin `fetch('/model/…')`. It returns `null` if any load fails and never throws.

- [ ] **Step 1: Write failing tests:**
  - For every `parity.json` entry, the JS ids equal the Python ids and the probabilities are within `1e-4`. This runs onnxruntime-web in Node, with loaders reading `public/` through `fs`.
  - `classify("")` and `classify("🙂")` return all-zero emotions and `crisisScore: 0`, and the session is never run (spy on `session.run`).
  - After `createClassifier` resolves, `globalThis.fetch` is spied and `classify(text)` makes 0 calls.
  - A loader that rejects makes `createClassifier` resolve to `null`.
- [ ] **Step 2: Run** `cd model/web && npm i && npx vitest run`. Expected: FAIL.
- [ ] **Step 3: Implement.**
  - JS tokenizer: `text.normalize('NFKC').replace(/[’‘ʼ]/g, "'").toLowerCase().match(/[a-z0-9']+/g) ?? []`.
  - Run both sessions with `ort.Tensor('int64', ids, [1, 64])`.
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit** `git add model/web && git commit -m "feat(web): on-device Q1 classifier with Python parity"`

### Task 8: Routing that combines rules, keywords and model output

**Files:**
- Create: `model/web/src/route.js`
- Test: `model/web/test/route.test.js`

**Interfaces:**
- Consumes: the `classify()` result, or `null`.
- Produces:
  - `route(answers, resources, { keywordHit: boolean, model: ClassifyResult | null, crisisThreshold: number })`
  - Returns one of:
    - `{ screen: 'crisis' }`
    - `{ screen: 'browse', dimension }`
    - `{ screen: 'results', options: Array<{ id, name, url, howItDiffers }> }`
  - `answers = { audience, campus, q2: { dimensions: string[], focus }, q3: string | 'something-else', q4: string | 'not-sure', q5: string }`
  - Each resource is `{ id, name, url, howItDiffers, audience[], campus[], dimension, subtopics[], supportType[], speed[], emotions[] }`.
  - `audience` of `'prefer-not-to-say'` or `'student-and-employee'` matches every audience (deck slide 8).

- [ ] **Step 1: Write failing tests**

```js
test('keyword hit wins over low model score', () =>
  expect(route(A, R, { keywordHit: true, model: { emotions: Z, crisisScore: 0.02 }, crisisThreshold: 0.4 }).screen).toBe('crisis'))
test('model alone can open crisis screen', () => /* crisisScore 0.41 ≥ 0.4 → 'crisis' */)
test('null model → rules-only results, keyword still works', () => /* model:null → 'results'; keywordHit → 'crisis' */)
test('something-else → browse focus dimension', () => /* q3 'something-else' → {screen:'browse', dimension:A.q2.focus} */)
test('Q3 match outranks emotion-only match', () => /* sadness=1.0; res X q3 only, res Y emotions:['sadness'] only → X before Y */)
test('emotion breaks ties', () => /* two equal rule scores, sadness=0.9 → sadness-tagged first */)
test('output never exposes emotion', () => /* every option has exactly keys id,name,url,howItDiffers; JSON has no label names */)
test('max 3, filtered by audience/campus/q2.dimensions, deterministic', () => /* 5 eligible → 3; same input twice → deep-equal */)
```

- [ ] **Step 2: Run** `cd model/web && npx vitest run test/route.test.js`. Expected: FAIL.
- [ ] **Step 3: Implement** using the weights in Global Constraints. Sort by score descending, then by `id` ascending for determinism. Emotion is ignored when `model` is `null`.
- [ ] **Step 4: Run all JS tests** with `npx vitest run`. Expected: PASS.
- [ ] **Step 5: Commit** `git commit -m "feat(web): route() combining rules, keyword hit and CNN"`

### Task 9: Make the deck and brief truthful

**Files:**
- Modify: `pitch-deck/src/slides.jsx` (lines 183, 199, 213, 243, 270, 273, 280, 290, 295, 303, 451, 517–519)
- Modify: `reports/UMich wellbeing quiz safety brief.md` (lines 13–16, 49, the "Where AI is and isn't used" table, and 322)
- FigJam board `sLyoRCK0haGBDODjc6ZJDZ`: the same strings on slides 4, 5, 6, 10 and Backup 1

**Interfaces:** none (copy only). Apply these exact replacements (old → new):

| Where | Old | New |
|---|---|---|
| slides.jsx:183 note | `Q1 is optional and never scored.` | `Q1 is optional. A small on-device model reads it for crisis language and an emotion estimate; nothing is stored.` |
| slides.jsx:199 | `Not scored or stored. Only checked for crisis language.` | `Not stored. Read on your device for crisis language and an emotion estimate.` |
| slides.jsx:213 say | `“Fixed rules decide what you see. Not AI.”` | `“Fixed rules decide what you see. A small model only adds an emotion estimate.”` |
| slides.jsx:243 body | `…by dimension, sub-topic, support type, speed, audience and campus. The score is a fixed, written-down weighted match, and the same answers always give the same results.` | `…by dimension, sub-topic, support type, speed, audience, campus and emotion. The score is a fixed, written-down weighted match of your answers plus the emotion estimated from Q1, and the same inputs always give the same results.` |
| slides.jsx:270 say | `Lead with: “There is no AI in what you see.” Then crisis handling.` | `Lead with: “Nothing in this tool writes text.” Then crisis handling.` |
| slides.jsx:273 note | `Fixed rules, not AI, decide every recommendation, and the tool never talks.` | `Fixed rules decide every recommendation; one small on-device model adds an emotion estimate and a crisis check, and the tool never talks.` |
| slides.jsx:280 note | `Where AI could help later: improving the project from anonymous trends. It would never recommend and never talk to users. Mark this as growth.` | `The on-device model never writes text, and emotion adds at most 1 point while a Q3 match is worth 3. Later growth: anonymous trends only.` |
| slides.jsx:290 card | `Every recommendation is a lookup against tagged resources. The tool never talks.` | `Every recommendation is a weighted lookup. A small model on your device adds an emotion estimate; it never writes text.` |
| slides.jsx:295 card | `Clinical, privacy, legal (FERPA, health data), IT security and counsel sign-off.` | `Clinical, privacy, legal (FERPA, health data, state AI-in-mental-health laws), IT security and counsel sign-off.` |
| slides.jsx:303 strip | `There is no AI in what you see. If AI is ever added, it would only study anonymous trends. It would never recommend, and never talk to users.` | `One small model runs on your device. It flags crisis language and estimates emotion from Q1, it never writes a reply, and nothing you type leaves your device.` |
| slides.jsx:451 | `It runs on fixed rules, with no AI, and stores nothing.` | `It runs on fixed rules plus one small on-device model, and stores nothing.` |
| slides.jsx:517 | `There is no language model. Every result is a lookup against tagged resources, using a published scoring table.` | `It isn't a chatbot. A small classifier on your device scores Q1, a published scoring table decides, and nothing generates text.` |
| slides.jsx:518 | `That risk comes from generative AI, and we removed it by design. If AI is ever added, it would only analyze anonymous trends.` | `That risk comes from generative AI, which we don't use. Our model outputs scores, never words.` |
| slides.jsx:519 | `…professionals review the phrase list.` | `…professionals review the phrase list and the model’s test cases.` |
| brief:13 | `**1. No AI makes decisions.**` | `**1. Fixed rules decide; one small on-device model adds two scores.**` |
| brief:16 (append a bullet after) | none | `- A 1D CNN runs in the browser on the optional Q1 answer. Its emotion estimate adds at most 1 point (a Q3 match is worth 3), and its crisis score can open the fixed crisis screen but never hide it. It never produces text.` |
| brief:49 | `No model runs at quiz time. The logic is a lookup table:` | `No generative model runs at quiz time. A small on-device classifier only outputs scores from Q1, and the decision is a lookup table:` |
| brief table | `Letting a model score, interpret, or triage answers` | `Letting a model write text or hide the crisis screen` |
| brief table | `Letting a model choose which resources or crisis contacts appear` | `Letting a model's emotion score outweigh a person's own Q3 answer` |
| brief:322 | `This team can show that no model is in the loop, and that everything` | `This team can show that no generative model is in the loop, that the one classifier only nudges a published scoring table, and that everything` |

- [ ] **Step 1: Write the failing check.** `rg -n "There is no AI|no AI|Not AI|not AI|There is no language model|never scored|Not scored|No AI makes decisions|No model runs|no model is in the loop|Letting a model score" pitch-deck/src reports`. Expected now: 10+ matches.
- [ ] **Step 2: Apply the table.**
- [ ] **Step 3: Rerun the check.** Expected: no output.
- [ ] **Step 4: Build.** Run `cd pitch-deck && npm run build`. Expected: exits 0.
- [ ] **Step 5: Update the FigJam board.** Apply the same slide strings with `use_figma`, loading each text node's fonts first. This needs the Figma connector; reconnect it with `/mcp` if it's signed out. Then search the board's text nodes for the banned phrases and confirm there are 0 hits. Re-check slide 6 by screenshot for overflow, because the strip text is longer.
- [ ] **Step 6: Commit** `git commit -am "docs: deck and safety brief describe the on-device CNN truthfully"`

---

**Human gates outside the code:**
- **CAPS review** of `crisis_seed.csv` (Task 4, step 6) must happen before `crisis.onnx` ships.
- **Counsel question** to raise: whether state AI-in-mental-health laws (Illinois HB 1806, Nevada AB 406) reach an on-device emotion classifier that influences resource suggestions. Students may take the quiz from those states.
