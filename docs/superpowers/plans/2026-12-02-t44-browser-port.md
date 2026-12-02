# t44 Browser Emotion Model Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The quiz scores Q1 emotions in the browser with the frozen TF-IDF + logistic-regression model t44, and its output matches the Python model within 1e-4.

**Architecture:** A Python exporter (`model/qexp/browser.py`) turns the frozen `cand-t44` model into a plain JSON file holding terms, idf values, coefficients and intercepts. It also writes a deploy bundle and the parity fixtures. A dependency-free JS scorer (`model/web/src/tfidf.js`) reimplements scikit-learn's `word` and `char_wb` analyzers and the TF-IDF → logistic-regression math. `classify.js` picks the emotion engine from `meta.json` (`tfidf_lr` or the existing ONNX CNN), while crisis scoring stays on the ONNX CNN.

**Tech Stack:** Python 3.14 venv (scikit-learn 1.9.1, onnxruntime 1.32, pytest); Node 24, onnxruntime-web, vitest. No new dependencies.

**Spec:** `docs/superpowers/specs/2026-12-02-t44-browser-port-spec.md` (requirements numbered 1–8 below). Context: `docs/superpowers/plans/2026-12-01-q1-emotion-experiments.md`.

## Global Constraints

- The Q1 text never leaves the device. `classify()` makes no network request after init (the existing test `makes no network request on classify` must pass for both engines). Nothing logs text or scores.
- Parity tolerance is `protocol["production"]["ship"]["parity_tolerance"]` = 1e-4, written into `meta.json` as `parityTolerance`. Tests read it from there; no literal 1e-4 in new code.
- Label order is `qcnn.data.LABELS`. The exported JSON carries `labels`, and `classify.js` rejects a bundle whose labels differ from `meta.labels`.
- `route.js`, the crisis ONNX model, `vocab.json`, `crisisThreshold`, `qcnn/` and every experiment record stay unchanged.
- A bundle whose `meta.json` has no `emotion` field runs the CNN path exactly as today (all existing tests stay green).
- Only `tfidf_lr` configs with `tokenizer = "sklearn"` and `features` ∈ {word, char, word+char} can be exported. Anything else raises `ValueError` naming the unsupported setting.
- New tunables go in `protocol.toml` under `[browser]`: `decimals = 7`, `max_emotion_mb = 8`, `bundle_dir = "web/public"`.
- `model/web/public/` is a build output and is gitignored.
- Commands run from `model/` (Python) or `model/web/` (JS), using `.venv/bin/python` and `npx vitest run`.

## Review Focus

1. **Unicode where Python and JS disagree on word characters, whitespace, lowercasing or string length:** emoji, curly quotes, combining accents, Greek final sigma, Turkish İ, non-breaking space, BOM, `\x1c`–`\x1f` separators, CJK. JS must produce exactly sklearn's word and char n-grams. Pinned by `analyzer.json` in Tasks 1 and 3.
2. **Text with tokens but no known n-grams** ("zzqx vvbn"). The scores equal `sigmoid(intercept)`, not zero, in both languages. Text with no qcnn tokens ("", "   ", "🙂🙂") gives all zeros. Both cases are in the parity texts, Tasks 1 and 4.
3. **Very long input** (`"so tired after the exam " * 1000`). Parity holds and nothing truncates: TF-IDF uses the whole text, unlike the CNN's 64-token cap. It's in the parity texts, Task 1.
4. **A malformed or mismatched emotion file** (missing file, label order changed, coef length ≠ term count). `createClassifier` resolves `null`, never throws. Task 4.
5. **Old CNN bundles.** `web/test/fixtures/` (no `emotion` field) still passes every existing test unchanged. Task 4.

---

## File Structure

| Path | Responsibility |
|---|---|
| `model/qexp/browser.py` | Export a frozen `tfidf_lr` model to JSON; a Python reference scorer for the JSON; write a deploy bundle and the JS test fixtures; record browser parity |
| `model/tests/test_qexp_browser.py` | Python tests for export, reference scorer, bundle and parity record |
| `model/web/src/tfidf.js` | JS scorer: sklearn analyzers + TF-IDF + logistic regression |
| `model/web/src/classify.js` | Engine switch from `meta.emotion`; loads meta first |
| `model/web/test/tfidf.test.js` | Analyzer and probability parity against fixtures |
| `model/web/test/classify.test.js` | Runs over both fixture bundles (`fixtures/` CNN, `fixtures-tfidf/` TF-IDF) or `QCNN_BUNDLE_DIR` |
| `model/web/test/fixtures-tfidf/` | Committed tiny TF-IDF bundle: `emotion-tfidf.json`, `crisis.onnx`, `vocab.json`, `meta.json`, `parity.json`, `analyzer.json` |
| `model/experiments/protocol.toml` | `[browser]` section; `quiz-effect.json` becomes regenerated; `freeze.tag = "exp-freeze-2"` |
| `model/README.md`, `model/web/.gitignore` | Hosting notes; ignore `public/` |

---

### Task 1: JSON export and Python reference scorer

**Files:** Create `model/qexp/browser.py` and `model/tests/test_qexp_browser.py`. Modify `model/experiments/protocol.toml` (add `[browser]`; append `"experiments/final/quiz-effect.json"` to `freeze.regenerated`; set `freeze.tag = "exp-freeze-2"`).

**Interfaces:**
- Consumes: `qexp.models.TfidfLinear` (fitted `.pipe` = `Pipeline[("feats", vectorizer or FeatureUnion[("word", …), ("char", …)]), ("clf", OneVsRestClassifier[LogisticRegression×7])]`, `.cfg`); `qcnn.tokenize.tokenize` (no-token rule); `qcnn.export.PARITY_TEXTS`.
- Produces:
  - `ANALYZER_CASES: list[str]` (exact strings below).
  - `export_tfidf(model, decimals: int) -> dict`, the JSON document:
    `{"format": "tfidf_lr/1", "labels": [...7], "space": str, "blocks": [{"name": "word"|"char", "analyzer": "word"|"char_wb", "ngram": [min, max], "sublinear_tf": bool, "terms": [...], "idf": [...]}...], "coef": [[...]×7], "intercept": [...7]}`
    - `blocks` follow FeatureUnion order.
    - `terms` are ordered by `vocabulary_` index.
    - Each `coef` row is the concatenation of the block columns, in block order.
    - `space` is every code point `c` with `chr(c).isspace()`, so JS splits exactly like Python's `str.split()`.
  - `score_exported(doc: dict, texts: list[str]) -> np.ndarray[N×7]`, the reference scorer (the algorithm the JS port copies).
  - `analyzer_cases(model, texts) -> list[{"text", "word": [...], "char": [...]}]`, taken from each block's `build_analyzer()`.

The algorithm `score_exported` implements, for each text (the JS scorer does the same):

```
if tokenize(text) == []: return zeros(7)                     # no-token rule, qcnn tokenizer
logits = intercept.copy()
offset = 0
for block in blocks:
    terms = word_ngrams(lower(text)) if block.analyzer == "word" else char_wb_ngrams(lower(text))
    counts = {index[t]: n for t, n in Counter(terms).items() if t in index}   # unknown n-grams ignored
    v = {j: (1 + ln(n) if sublinear_tf else n) * idf[j] for j, n in counts}
    norm = sqrt(sum(x*x for x in v.values()))
    for j, x in v.items(): logits += coef[:, offset + j] * (x / norm if norm > 0 else 0)
    offset += len(block.terms)
return 1 / (1 + exp(-logits))
```

- `word_ngrams` = tokens matching sklearn's `(?u)\b\w\w+\b` (maximal runs of ≥2 word characters), then joined n-grams for n in `ngram`, unigrams first.
- `char_wb_ngrams` = sklearn `_char_wb_ngrams`: split on whitespace; pad each word as `" " + w + " "`; for n in range take every length-n slice by code point; a padded word shorter than n is counted once.

`ANALYZER_CASES` (exact):
```python
ANALYZER_CASES = ["I’m fine, really — fine.", "DON'T   stop\t\tnow\n\nplease", "naïve café", "naïve café",
                  "ΟΔΥΣΣΕΥΣ ΣΟΦΟΣ", "İstanbul IŞIK", "x² + y² = 10_000", "🙂🙂 happy 😢", "a b c d e", "日本語のテキスト",
                  " non breaking space", "﻿bom start", "sep\x1cfile\x1dgroup", "tab\tand line",
                  "zzqx vvbn", "so tired after the exam " * 1000]
```

- [ ] **Step 1: Add `[browser]` and the freeze edits to `protocol.toml`:**

```toml
[browser]
decimals = 7               # rounding of idf/coef/intercept in the exported JSON
max_emotion_mb = 8         # size budget for emotion-tfidf.json (measured ~4.2 MB for t44)
bundle_dir = "web/public"  # deploy bundle; gitignored
```

- [ ] **Step 2: Write the failing tests** in `tests/test_qexp_browser.py`. A `tfidf_model` fixture fits `build({**TF, "tokenizer": "sklearn", "features": "word+char"})` on `tests/fixtures/umich_emotion_seed.csv` train rows, using the `TF` dict from `test_qexp_models.py`.

```python
def test_reference_scorer_matches_model(tfidf_model):
    texts = PARITY_TEXTS + ANALYZER_CASES
    doc = export_tfidf(tfidf_model, decimals=7)
    assert np.abs(score_exported(doc, texts) - tfidf_model.predict_proba(texts)).max() < 1e-6

def test_export_layout(tfidf_model):
    doc = export_tfidf(tfidf_model, decimals=7)
    assert doc["format"] == "tfidf_lr/1" and doc["labels"] == LABELS and [b["name"] for b in doc["blocks"]] == ["word", "char"]
    assert all(len(r) == sum(len(b["terms"]) for b in doc["blocks"]) for r in doc["coef"]) and len(doc["intercept"]) == 7
    assert "\x1c" in doc["space"] and "﻿" not in doc["space"]

def test_unknown_ngrams_score_sigmoid_intercept(tfidf_model):
    doc = export_tfidf(tfidf_model, decimals=7)
    assert np.allclose(score_exported(doc, ["zzqx vvbn"])[0], 1 / (1 + np.exp(-np.array(doc["intercept"]))))

def test_no_token_text_scores_zero(tfidf_model):
    assert (score_exported(export_tfidf(tfidf_model, decimals=7), ["", "   ", "🙂🙂"]) == 0).all()

@pytest.mark.parametrize("bad", [{"tokenizer": "qcnn"}, {"estimator": "linear_svc"}])
def test_export_rejects_unsupported(bad):
    m = build({**TF, "tokenizer": "sklearn", "features": "word+char", **bad}).fit(*seed_xy())
    with pytest.raises(ValueError, match=next(iter(bad))):
        export_tfidf(m, decimals=7)

def test_analyzer_cases_match_sklearn(tfidf_model):
    rows = analyzer_cases(tfidf_model, ["DON'T   stop", "🙂 a"])
    assert rows[0]["word"] == ["don", "stop", "don stop"] and rows[1]["word"] == []
    assert rows[1]["char"][:4] == [" 🙂", "🙂 ", " 🙂 ", " a"]   # a padded word shorter than n counts once
```

`export_tfidf` uses the model's own estimators: `coef_` has shape (1, n) and `intercept_` shape (1,) per label. `test_export_rejects_unsupported` matches on the key name (`tokenizer`, `estimator`), so the error message must name it.

- [ ] **Step 3: Run** `.venv/bin/python -m pytest tests/test_qexp_browser.py -v`. Expected: FAIL with `ModuleNotFoundError: qexp.browser`.
- [ ] **Step 4: Implement** `ANALYZER_CASES`, `export_tfidf`, `score_exported` and `analyzer_cases` in `model/qexp/browser.py`.
  - `export_tfidf` rejects any vectorizer whose `token_pattern`, `lowercase`, `strip_accents`, `norm`, `use_idf`, `binary`, `preprocessor` or `tokenizer` differs from scikit-learn's defaults, and any analyzer other than `word` or `char_wb`.
  - It rounds `idf`, `coef` and `intercept` to `decimals` places.
- [ ] **Step 5: Run.** Expected: PASS. Then run `.venv/bin/python -m pytest -q`; the full suite should pass.
- [ ] **Step 6: Commit:** `git add model/qexp/browser.py model/tests/test_qexp_browser.py model/experiments/protocol.toml && git commit -m "feat(qexp): export tfidf_lr models to JSON with a reference scorer"`

### Task 2: Deploy bundle, JS fixtures, and freezing t44

**Files:** Modify `model/qexp/browser.py` and `model/tests/test_qexp_browser.py`. Create `model/web/test/fixtures-tfidf/` (generated, committed). Modify `model/web/.gitignore` (add `public/`).

**Interfaces:**
- Consumes: Task 1; `qexp.final.load_frozen(dir) -> (model, thresholds, meta)`; `qexp.crisis.report` threshold via `experiments/final/crisis-report.json`; `qcnn.export._to_onnx(model, path)`; `qcnn.model.load_ckpt`; `qcnn.tokenize.Vocab`.
- Produces:
  - `write_bundle(model, out: Path, crisis_onnx: Path, vocab: Path, crisis_threshold: float, version: str, protocol: dict, parity_texts: list[str]) -> dict[str, str]`, returning `{filename: sha256}`. It writes:
    - `emotion-tfidf.json`;
    - copies of `crisis.onnx` and `vocab.json`;
    - `meta.json` = `{"labels", "maxLen": 64, "crisisThreshold", "version", "opset": 18, "emotion": {"type": "tfidf_lr", "file": "emotion-tfidf.json"}, "parityTolerance"}`;
    - `parity.json` = `[{"text", "ids", "emotion": [7], "crisis"}]`, with emotion from `model.predict_proba` and crisis from Python `onnxruntime` on the copied `crisis.onnx` with `Vocab.encode(text, 64)` ids (0 when there are no tokens);
    - `analyzer.json`.

    It raises `ValueError` if `emotion-tfidf.json` exceeds `browser.max_emotion_mb`, or if `score_exported` differs from `model.predict_proba` on `parity_texts` by more than `parityTolerance / 10`.
  - `bundle(name: str, protocol: dict) -> dict[str, str]`: the real bundle for `experiments/frozen/<name>` into `browser.bundle_dir`.
    - The crisis ONNX is exported from `protocol["crisis"]["checkpoint"]` with `_to_onnx`. The vocab is that checkpoint's `vocab_path`, resolved against `_root`.
    - The threshold comes from `final/crisis-report.json`. If that file is missing, it raises `RuntimeError` telling the user to run `python -m qexp.crisis`.
    - `parity_texts` = `PARITY_TEXTS + ANALYZER_CASES + every dev_csv text`.
  - `fixture_bundle(out: Path, protocol: dict) -> None`: a tiny model trained on `tests/fixtures/umich_emotion_seed.csv` train rows (config as in Task 1's fixture), with `crisis.onnx` and `vocab.json` copied from `web/test/fixtures/`, `crisisThreshold` 0.53 (from `web/test/fixtures/meta.json`), and `parity_texts = PARITY_TEXTS + ANALYZER_CASES`.
  - CLI `python -m qexp.browser bundle NAME | fixture`.

- [ ] **Step 1: Write the failing tests:**
  - `test_fixture_bundle_files`: `fixture_bundle(tmp_path, fixture_protocol)` writes all six files. `meta["emotion"] == {"type": "tfidf_lr", "file": "emotion-tfidf.json"}`, `meta["parityTolerance"] == 1e-4`, and the parity entry count equals `len(PARITY_TEXTS + ANALYZER_CASES)`.
  - `test_parity_no_token_rows_are_zero`: the parity entries for `""` and `"   "` have `emotion == [0]*7` and `crisis == 0`.
  - `test_bundle_refuses_oversize(tfidf_model, tmp_path)`: with `protocol["browser"]["max_emotion_mb"] = 0.001`, `write_bundle` raises `ValueError` matching "max_emotion_mb".
  - `test_bundle_requires_crisis_report(fixture_protocol)`: `bundle(...)` raises `RuntimeError` matching "qexp.crisis".
- [ ] **Step 2: Run.** Expected: FAIL (`write_bundle` and `fixture_bundle` don't exist yet).
- [ ] **Step 3: Implement** as specified. `parity.json` is written with `ensure_ascii=False`, like `qcnn.export`.
- [ ] **Step 4: Run.** Expected: PASS. Then generate the committed JS fixtures:
  - Run `.venv/bin/python -m qexp.browser fixture`, which writes `web/test/fixtures-tfidf/`.
  - Expected: six files, with `emotion-tfidf.json` well under 1 MB.
- [ ] **Step 5: Freeze t44 and build the real bundle.**
  - Run `.venv/bin/python -m qexp.final freeze t44 cand-t44`.
  - Then run `.venv/bin/python -m qexp.browser bundle cand-t44`.
  - Expected: `web/public/` holds six files, `emotion-tfidf.json` is about 4–5 MB, and no `ValueError` is raised (Python self-parity within 1e-5).
  - `web/public/` is gitignored; `experiments/frozen/cand-t44/FROZEN.json` is committed.
- [ ] **Step 6: Commit:** `git add model/qexp/browser.py model/tests/test_qexp_browser.py model/web/test/fixtures-tfidf model/web/.gitignore model/experiments/frozen/cand-t44 && git commit -m "feat(qexp): browser bundle and fixtures for tfidf_lr; freeze cand-t44"`

### Task 3: JS TF-IDF scorer

**Files:** Create `model/web/src/tfidf.js` and `model/web/test/tfidf.test.js`.

**Interfaces:**
- Consumes: the `emotion-tfidf.json` document (Task 1 layout), `analyzer.json` and `parity.json` (Task 2).
- Produces:
  - `wordNgrams(text: string, ngram: [number, number]) -> string[]`
  - `charWbNgrams(text: string, ngram: [number, number], space: string) -> string[]`
  - `createTfidf(doc) -> { labels: string[], predict(text: string): Float64Array }`. It throws `Error` when `doc.format !== 'tfidf_lr/1'`, `labels.length !== 7`, a block's `terms.length !== idf.length`, or any `coef` row length ≠ total terms. `predict` doesn't apply the no-token rule; `classify.js` does.

  JS details that the tests pin:
  - Lowercasing uses `toLowerCase()`.
  - Word tokens use `text.toLowerCase().match(/[\p{L}\p{N}_]{2,}/gu) ?? []`, the JS equivalent of `(?u)\b\w\w+\b`.
  - Whitespace splitting uses a regex class built from `doc.space` (escape each character).
  - Character slicing goes through `Array.from(word)`, so emoji count as one code point, as in Python.

- [ ] **Step 1: Write the failing tests** in `web/test/tfidf.test.js`. They load `fixtures-tfidf/` (or `QCNN_BUNDLE_DIR` when set):
  - `word and char n-grams equal sklearn's for every analyzer case`: for each `analyzer.json` row, `wordNgrams(row.text, wordBlock.ngram)` equals `row.word` and `charWbNgrams(row.text, charBlock.ngram, doc.space)` equals `row.char`, with order significant.
  - `probabilities match Python within parityTolerance`: for each `parity.json` entry whose text has qcnn tokens (use `tokenize` from `../src/tokenize.js`), every label of `predict(text)` is within `meta.parityTolerance` of `entry.emotion`.
  - `unknown n-grams give sigmoid(intercept)`: `predict('zzqx vvbn')` equals `1/(1+exp(-intercept))` within 1e-12.
  - `malformed documents throw`: format `'x'`, labels sliced to 6, and one coef row with a value removed each throw.
- [ ] **Step 2: Run** `(cd web && npx vitest run test/tfidf.test.js)`. Expected: FAIL (module not found).
- [ ] **Step 3: Implement** `web/src/tfidf.js`, following Task 1's algorithm.
  - Build one `Map(term → column)` per block at creation.
  - Accumulate counts with a `Map`.
  - Compute in `Float64Array`.
- [ ] **Step 4: Run.** Expected: PASS. If an analyzer case differs, fix the JS to match Python; never edit `analyzer.json`. If a Unicode case genuinely can't match, stop and record a ruling naming the case.
- [ ] **Step 5: Commit:** `git add model/web/src/tfidf.js model/web/test/tfidf.test.js && git commit -m "feat(web): tf-idf scorer matching sklearn analyzers"`

### Task 4: `classify.js` engine switch

**Files:** Modify `model/web/src/classify.js` and `model/web/test/classify.test.js`.

**Interfaces:**
- Consumes: `createTfidf` (Task 3); the `meta.emotion` field (Task 2).
- Produces: `createClassifier({ loadBytes, loadJson })` with the same return shape as today (`{ classify, meta }` or `null`).
  - It loads `meta.json` first.
  - With `meta.emotion?.type === 'tfidf_lr'`, emotion = `createTfidf(await loadJson(meta.emotion.file))`, and it rejects (`null`) when the document's `labels` differ from `meta.labels`.
  - With no `meta.emotion`, it uses the existing `emotion.onnx` path.
  - Any other `type` → `null`.
  - Crisis always uses `crisis.onnx` + `vocab.json`.
  - `classify` keeps the no-token rule (zeros, no session run) and the `null` on session failure.

- [ ] **Step 1: Update the tests first.**
  - Wrap `classify.test.js` in `describe.each(DIRS)`, where `DIRS` = `[process.env.QCNN_BUNDLE_DIR]` when set, else `['./fixtures/', './fixtures-tfidf/']`.
  - The parity test uses `meta.parityTolerance ?? 1e-4`. The `?? 1e-4` fallback is the old CNN fixtures' value: those bundles predate the field.
  - In `returns zeros and never runs a session`, the expected run count becomes `meta.emotion ? 1 : 2`, because only crisis runs ONNX under TF-IDF.
  - Add `resolves null for a bad emotion bundle`, which applies only when `meta.emotion` is set. With the emotion JSON's `labels` reversed, an unknown `meta.emotion.type`, or the emotion file's loader rejecting, `createClassifier` resolves `null`.
- [ ] **Step 2: Run** `(cd web && npx vitest run)`. Expected: the `fixtures-tfidf` suite FAILS (`emotion.onnx` not found or wrong scores), and the `fixtures` suite passes.
- [ ] **Step 3: Implement** the switch in `classify.js` as specified. The default loaders stay `/model/${n}`.
- [ ] **Step 4: Run** `(cd web && npx vitest run)`. Expected: everything passes for both bundles, including `makes no network request on classify`.
- [ ] **Step 5: Run the real bundle.** Run `(cd web && QCNN_BUNDLE_DIR=public npx vitest run test/classify.test.js test/tfidf.test.js)`. Expected: PASS for cand-t44 over the 16 analyzer cases, the 11 parity texts and the 120 dev texts.
- [ ] **Step 6: Commit:** `git add model/web/src/classify.js model/web/test/classify.test.js && git commit -m "feat(web): classify runs the tf-idf emotion model when meta.emotion says so"`

### Task 5: Record browser parity for the production gate, docs, re-freeze

**Files:** Modify `model/qexp/browser.py`, `model/tests/test_qexp_browser.py` and `model/README.md` (the Hosting section).

**Interfaces:**
- Consumes: `bundle` (Task 2); the vitest suites (Tasks 3–4); `qexp.final.production_gate`.
- Produces: `record_parity(name: str, protocol: dict, run=subprocess.run) -> dict`.
  - It builds the bundle with `bundle(name, protocol)`.
  - It runs `npx vitest run test/classify.test.js test/tfidf.test.js` in `web/` with `QCNN_BUNDLE_DIR` set to the bundle dir.
  - It merges `{"browser_parity": {"status": "pass"|"fail", "candidate": name, "tolerance", "n_texts", "bundle_sha256": {...}, "at"}}` into `final/quiz-effect.json`, keeping other keys.
  - CLI: `python -m qexp.browser parity NAME`.

- [ ] **Step 1: Write the failing tests.**
  - `test_record_parity_writes_status`: a fake `run` returns returncode 0, then 1. `quiz-effect.json["browser_parity"]["status"]` is `"pass"`, then `"fail"`, and a pre-existing `"ranking"` key survives both writes.
  - `test_gate_reads_recorded_parity`: after a recorded `"pass"`, `production_gate(protocol)["browser_parity"]["status"] == "pass"`.
- [ ] **Step 2: Run.** Expected: FAIL. **Step 3: Implement.** **Step 4: Run.** Expected: PASS, and the full Python and JS suites pass.
- [ ] **Step 5: Record the real parity and update the docs.**
  - Run `.venv/bin/python -m qexp.browser parity cand-t44`. Expected: `browser_parity.status == "pass"`.
  - Run `.venv/bin/python -m qexp.final gate`. Expected: `browser_parity` `pass`, the emotion gates still `blocked` (no holdout), `ready: false`.
  - In the README Hosting section, describe `emotion-tfidf.json` and `meta.emotion`, the command `python -m qexp.browser bundle cand-t44`, and serving `web/public/` at `/model/` (TF-IDF bundles have no `emotion.onnx`).
- [ ] **Step 6: Commit:** `git add model/qexp/browser.py model/tests/test_qexp_browser.py model/README.md model/experiments/final/quiz-effect.json model/experiments/final/production-gate.json && git commit -m "exp: browser parity for cand-t44 recorded; hosting docs"`
- [ ] **Step 7: The owner re-freezes.** New code under `model/` changed frozen paths since `exp-freeze-1`, and `protocol.toml` now names `exp-freeze-2`. The owner reviews the diff, then runs `git tag exp-freeze-2`. Expected: `python -c "from qexp.protocol import load_protocol, check_frozen; check_frozen(load_protocol())"` passes.

## After this plan

When the real-student holdout exists, the human evaluation should be:

```
python -m qexp.final evaluate cand-t44 baseline shipped cand-t75 --holdout DIR
```

The browser candidate is scored, with the ensemble t75 alongside for comparison. Then run `qexp.final gate`.
