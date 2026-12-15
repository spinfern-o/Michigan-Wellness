# cand-t75 Browser Emotion Model Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The browser emotion model switches from cand-t44 to cand-t75, `0.5 * t44 (tf-idf LR) + 0.5 * t63 (all-MiniLM-L6-v2 + per-label LR)` with a global cutoff of 0.35. The browser output must match Python's `load_frozen("cand-t75").predict_proba` within `parityTolerance` = 1e-4. The crisis model, `crisisThreshold`, `route.js` and the teammates' contract (`createClassifier()` → `classify(text)` → `{ emotions, crisisScore }`, plus `route()`) stay as they are.

**Architecture:** The t44 member already runs in JS (`tfidf.js`). The t63 member ships as **one fp32 ONNX file**: the encoder, mean pooling, L2 normalization, the 7 logistic-regression heads and the sigmoid are all folded into one graph, so it takes `ids [1, seq]` and returns `probs [1, 7]`. A hand-written WordPiece tokenizer (`wordpiece.js`, about 45 lines, no dependency) produces `ids`. A new `classify.js` engine, `tfidf_encoder`, computes `w0 * tfidf + w1 * encoder`, with the weights taken from `meta.json`.

**Tech stack:** Everything is already installed and locked: torch 2.15 `torch.onnx.export(dynamo=True)` with onnxscript 0.7.2 and opset 18, transformers 5.25, onnxruntime 1.32, onnxruntime-web 1.31.1, vitest. No new dependency.

## Measured decisions (2026-12-15)

The scripts and outputs are in `/private/tmp/claude-501/s/082386693297/scratchpad/t75/` (`ref.py`, `export.py`, `pyparity.py`, `wide.py`, `tokcases.py`, `wordpiece.js`, `tokcheck.mjs`, `e2e.mjs`).

| Encoder file | Raw | gzip -6 | max \|Δ t75\| Python ORT, 155 parity+dev texts | max \|Δ t75\| JS (onnxruntime-web + wordpiece.js + tfidf.js) | Texts with any flipped label at 0.35 (3,386 eval+seed+augment texts) |
|---|---|---|---|---|---|
| **fp32 (chosen)** | 91.1 MB | 82.9 MB | 7.0e-7 (member 1.4e-6) | 8.9e-7 | **0 / 3,386** |
| int8 dynamic, per-tensor | 23.4 MB | 15.3 MB | 1.9e-1 | 2.4e-1 | 188 / 3,386 (5.55%) |
| int8 dynamic, per-channel | 23.5 MB | 17.9 MB | 6.4e-2 | 1.0e-1 | 39 / 3,386 (1.15%) |

- **Encoder: fp32.** It is the only option that passes the existing 1e-4 parity gate, and it reproduces the frozen model's labels exactly. Both int8 variants miss the gate by 600 to 2,400 times and turn a different model loose on students than the one that was frozen and evaluated. Shipping int8 would need a new candidate, a new evaluation and a looser tolerance. The cost of fp32 is about 83 MB on first load (see Risks). fp16 was not measured.
- **Head inside the ONNX graph.** No `head.json` is needed and JS does no float math beyond the 0.5/0.5 mix. The ONNX input is `ids` only. For a batch of one with no padding, attention mask = 1 and token types = 0, so the plain mean equals sentence-transformers' masked mean. The dynamic `seq` axis runs from 2 to 256.
- **Tokenizer: hand-written `wordpiece.js`.** Its ids were identical to HF `tokenizers` on **3,575 / 3,575** texts, which included every eval, seed and augment row, `ANALYZER_CASES`, `PARITY_TEXTS`, and 35 Unicode edge cases. The details that matter:
  - control characters (Cc/Cf/Cn/Co/Cs, except `\t\n\r`) and `\0`/`�` are removed *before* whitespace becomes a space, so `\x1c` is dropped, not split on;
  - CJK ideographs are padded with spaces;
  - NFD, then `\p{Mn}` is stripped, then text is **lowercased one code point at a time**. `String.toLowerCase()` on a whole string applies the Greek final-sigma rule and breaks parity on "ΣΟΦΟΣ";
  - punctuation means ASCII punctuation (which includes `$+<=>^`|~`) or `\p{P}`;
  - a word longer than 100 code points becomes `[UNK]`; greedy longest match with `##`; one failed piece makes the whole word `[UNK]`;
  - **truncation is 256 tokens including [CLS]/[SEP]**, which is sentence-transformers' `max_seq_length`, *not* the 128 written in `tokenizer.json`.
- **Vocab:** `encoder-vocab.json`, a JSON array of 30,522 tokens (293 KB raw, 118 KB gzip). It goes through the existing `loadJson`.
- **Correction to the brief:** the encoder weights are **not** in `model/experiments/cache`. That folder holds only `emb-c6c1836bed62.npz`, the embedding cache. The weights are in the default HF cache, `~/.cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2/snapshots/1110a243…`. The bundle command loads them with `HF_HUB_OFFLINE=1`.
- t75's member0 joblib has a different sha256 from cand-t44's, but the two are numerically the same model: the exported JSON is byte-identical in size and differs by at most 2.2e-8 from both. The bundle re-exports it from t75 regardless.
- On this laptop under Node with onnxruntime-web wasm on 1 thread, the fp32 session loads in about 200 ms, a run takes about 10 ms at the median and 120 ms at 256 tokens. Phones will be several times slower.

## Global constraints

- Q1 text never leaves the device and is never logged. `makes no network request on classify` must pass for every engine.
- Every model failure ends in `null`, both at init and per call. That rules-only fallback stays.
- Parity tolerance comes from `meta.parityTolerance`, which is `production.ship.parity_tolerance` = 1e-4.
- Frozen artifacts are never modified. `crisis.onnx`, `vocab.json` and `crisisThreshold` (0.44) are copied exactly as `bundle` does today.
- **Freeze tag:** `qexp/` and `experiments/protocol.toml` are frozen at `exp-freeze-2`. After Tasks 1, 2 and 5 are merged, the **owner** must commit and run `git tag exp-freeze-3`, then set `[freeze] tag = "exp-freeze-3"`. Until then, `trials.check_frozen` fails. The agent does not create the tag.
- Commands run from `model/` (Python, `.venv/bin/python`) or `model/web/` (`npx vitest run`).

## File map

| Path | Change |
|---|---|
| `model/qexp/browser.py` | `export_encoder`, `score_encoder`, `WORDPIECE_CASES`, ensemble support in `write_bundle`/`bundle`, `fixture_bundle_encoder`, `fixture` subcommand writes both fixtures, vitest list in `record_parity` |
| `model/experiments/protocol.toml` | `[browser] max_encoder_mb = 100` (measured 91.1); `[freeze] tag` bumped by the owner |
| `model/tests/test_qexp_browser.py` | encoder export, bundle and fixture tests |
| `model/web/src/wordpiece.js` | new: `createWordPiece(vocab, maxLen)` |
| `model/web/src/classify.js` | engine `tfidf_encoder`; optional `console.warn` |
| `model/web/test/wordpiece.test.js` | new |
| `model/web/test/classify.test.js`, `tfidf.test.js` | third fixture dir; session-count expectations by engine; `r.tfidf ?? r.emotion` |
| `model/web/test/fixtures-encoder/` | new committed fixture bundle (about 2.3 MB: tiny random BERT ONNX of about 1.2 MB, plus the real vocab) |
| `docs/q1-model-handoff.md`, `model/README.md` | cand-t75, cutoff 0.35, file list, sizes, hosting |

The root `README.md` does not name the shipped candidate, so it doesn't change.

---

### Task 1: Python encoder export and reference scorer

**Files:** `model/qexp/browser.py`, `model/tests/test_qexp_browser.py`

- [ ] Write failing tests that use a tiny seeded `BertModel(BertConfig(vocab_size=30522, hidden_size=8, num_hidden_layers=1, num_attention_heads=1, intermediate_size=16, max_position_embeddings=256))` and a `OneVsRestClassifier(LogisticRegression)` head fit on its embeddings of the seed rows. Build the tokenizer as `BertTokenizerFast` from a temporary `vocab.txt` written from `web/test/fixtures-encoder/encoder-vocab.json`. On the first run, before the fixture exists, use the HF cache snapshot `vocab.txt`.
  - `test_score_encoder_matches_torch`: for `PARITY_TEXTS + ANALYZER_CASES`, `score_encoder(onnx, encode, texts)` must be within 1e-6 of the torch wrapper.
  - `test_score_encoder_no_token_rows_zero`: `""`, `"   "` and `"🙂🙂"` give `[0]*7`.
  - `test_encode_truncates_to_256`: `"so tired after the exam " * 1000` gives 256 ids that start with 101 and end with 102.
  - `test_export_encoder_rejects_non_encoder_lr`: a `tfidf_lr` member raises `ValueError`.
- [ ] Implement:
  - `export_encoder(bert, head, path)`: the wrapper is `sigmoid(normalize(mean(bert(ids, ones, zeros).last_hidden_state, 1)) @ W.T + b)`, with W and b stacked from `head.estimators_` and checked to be 7 `LogisticRegression` heads. Export with `torch.onnx.export(..., input_names=["ids"], output_names=["probs"], dynamic_shapes=({1: Dim("seq", min=2, max=256)},), opset_version=18, dynamo=True, external_data=False)`. Use the same code as `scratchpad/t75/export.py`.
  - `score_encoder`: onnxruntime, one text at a time, zeros for rows where `qcnn.tokenize.tokenize` finds nothing.
  - `hf_encode(tokenizer)`: `tokenizer(t, truncation=True, max_length=256)["input_ids"]`.
- [ ] Check: `.venv/bin/python -m pytest tests/test_qexp_browser.py -q` passes, with 4 new tests.

### Task 2: Bundle writer for the t75 ensemble

**Files:** `model/qexp/browser.py`, `model/experiments/protocol.toml`, `model/tests/test_qexp_browser.py`

- [ ] Write failing tests:
  - `test_encoder_fixture_bundle_files`: the files are `{emotion-tfidf.json, emotion-encoder.onnx, encoder-vocab.json, encoder-cases.json, crisis.onnx, vocab.json, meta.json, parity.json, analyzer.json}`. `meta.emotion == {"type": "tfidf_encoder", "file": "emotion-tfidf.json", "encoder": "emotion-encoder.onnx", "vocab": "encoder-vocab.json", "weights": [0.5, 0.5], "maxTokens": 256}`. Every parity row has `tfidf` (7 values) and `emotion`.
  - `test_bundle_rejects_other_ensembles`: an ensemble whose members are not `[tfidf_lr, encoder_lr]` raises `ValueError`.
  - `test_bundle_refuses_oversize_encoder`: `max_encoder_mb = 0.001` raises `ValueError` matching `max_encoder_mb`.
  - Stale files: a tf-idf-only bundle deletes `emotion-encoder.onnx`, `encoder-vocab.json` and `encoder-cases.json`, and an encoder bundle deletes `emotion.onnx`. Extend `test_bundle_removes_stale_cnn_emotion_model`.
  - The existing tf-idf tests stay green and unchanged.
- [ ] Implement in `write_bundle`:
  - Branch on `model.cfg["family"]`. Ensemble needs exactly `[tfidf_lr, encoder_lr]`.
  - Export member0 with `export_tfidf` and member1 with `export_encoder`.
  - Drift check: `w0*score_exported + w1*score_encoder` against `model.predict_proba(parity_texts)` must be within `tol/10`. Measured: 7e-7.
  - Write the files and meta above. `encoder-cases.json` is `[{text, ids}]` for `WORDPIECE_CASES + parity_texts`, with HF ids, for tests only.
  - `WORDPIECE_CASES` holds the 35 edge cases from `scratchpad/t75/tokcases.py`, minus the lone-surrogate one.
  - Parity rows gain `"tfidf"`. The stale-file list covers every emotion file not written by this bundle.
- [ ] `bundle(name)` loads the encoder with `AutoModel.from_pretrained(cfg["model"], revision=cfg["revision"])` and `AutoTokenizer` (offline HF cache). Its parity texts stay `PARITY_TEXTS + ANALYZER_CASES + dev`.
- [ ] `fixture_bundle_encoder(FIXTURE_ENCODER, protocol)`: tf-idf fit on the seed rows as in `fixture_bundle`, plus the tiny BERT and head from Task 1, with the crisis side copied from `FIXTURE_CNN`. `python -m qexp.browser fixture` writes both fixtures.
- [ ] Add `max_encoder_mb = 100` under `[browser]` in `protocol.toml`.
- [ ] Check: `.venv/bin/python -m pytest tests/test_qexp_browser.py -q` passes. `.venv/bin/python -m qexp.browser fixture` prints both fixture dirs, and `du -sh web/test/fixtures-encoder` shows about 2.3M.

### Task 3: wordpiece.js

**Files:** `model/web/src/wordpiece.js`, `model/web/test/wordpiece.test.js`

- [ ] Test first: `wordpiece.test.js` loads `encoder-cases.json` and `encoder-vocab.json` from `QCNN_BUNDLE_DIR` or from `fixtures-encoder/`, and expects `enc(text)` to equal `ids` for every row. Add one explicit assertion that `"ΟΔΥΣΣΕΥΣ ΣΟΦΟΣ"` ends `… 29730 29733 102`, so final sigma is not used.
- [ ] Implement `createWordPiece(vocab, maxLen = 256)`, copied from `scratchpad/t75/wordpiece.js` (46 lines, verified 3,575/3,575). It throws if `[CLS]`, `[SEP]` or `[UNK]` is missing from the vocab.
- [ ] Check: `npx vitest run test/wordpiece.test.js` passes. `QCNN_BUNDLE_DIR=public npx vitest run test/wordpiece.test.js` passes after Task 5.

### Task 4: classify.js engine `tfidf_encoder`

**Files:** `model/web/src/classify.js`, `model/web/test/classify.test.js`, `model/web/test/tfidf.test.js`

- [ ] Tests first:
  - `classify.test.js`: `DIRS` gains `fixtures-encoder/`. The run count becomes `expect(run).toHaveBeenCalledTimes(meta.emotion?.type === 'tfidf_lr' ? 1 : 2)`. The rejecting-session index becomes `meta.emotion?.type === 'tfidf_lr' ? 0 : 1`, because crisis is created first.
  - The `bad emotion bundle` cases gain "missing encoder" and "missing vocab", both of which must resolve `null`. Add one case where the weights don't sum to 1, which must also resolve `null`.
  - `tfidf.test.js`: compare `p[k]` to `(r.tfidf ?? r.emotion)[k]`.
- [ ] Implement:
  - `ENGINES = ['cnn', 'tfidf_lr', 'tfidf_encoder']`.
  - For `tfidf_encoder`: load `meta.emotion.file`, `meta.emotion.encoder` (bytes) and `meta.emotion.vocab` alongside crisis/vocab in the existing `Promise.all`.
  - Validate the labels as for `tfidf_lr`. `weights` must be 2 finite positive numbers summing to 1 within 1e-9, and `maxTokens` must be an integer from 2 to 256. Return `null` otherwise.
  - `emotionScores = async (text) => { const a = model.predict(text); const ids = wp(text); const e = (await enc.run({ ids: new ort.Tensor('int64', BigInt64Array.from(ids, BigInt), [1, ids.length]) })).probs.data; return a.map((x, k) => w0 * x + w1 * e[k]); }`
  - The no-token early return and the per-call `try/catch → null` already cover the encoder.
- [ ] **Optional:** in the outer `catch` of `createClassifier`, add `console.warn('emotion/crisis model unavailable; quiz runs on rules only:', e?.message)`. Log no text and no scores. This makes silent fallbacks like the demo's visible. The early `return null` validation paths stay silent unless the owner wants them logged too.
- [ ] Check: `npx vitest run` passes for all three fixture dirs, and `rank-eval` and `route` stay unchanged.

### Task 5: Real bundle, browser parity, gate binding

**Files:** `model/qexp/browser.py` (`record_parity` vitest list), plus generated output in `model/web/public/` and `experiments/final/quiz-effect.json`

- [ ] `record_parity` runs `test/classify.test.js test/tfidf.test.js test/wordpiece.test.js`.
- [ ] `HF_HUB_OFFLINE=1 .venv/bin/python -m qexp.browser bundle cand-t75`. It prints hashes for the 9 files. `meta.json` has `"version": "cand-t75 <date>"`, `crisisThreshold` 0.44, and `emotion.type` `tfidf_encoder`. `ls -la web/public` shows `emotion-encoder.onnx` at about 91 MB, and there is no `emotion.onnx`.
- [ ] `cd web && QCNN_BUNDLE_DIR=public npx vitest run` passes. The measured max |Δ| is about 9e-7, against a tolerance of 1e-4.
- [ ] `HF_HUB_OFFLINE=1 .venv/bin/python -m qexp.browser parity cand-t75` prints `"status": "pass", "candidate": "cand-t75"`.
- [ ] `.venv/bin/python -m qexp.final gate` shows `browser_parity` as `blocked` until `independent-report.json` names `cand-t75` (the holdout evaluation, done by humans). That is expected. The gate's candidate binding is unchanged.

### Task 6: Docs

**Files:** `docs/q1-model-handoff.md`, `model/README.md`

- [ ] Handoff:
  - The cutoff becomes **0.35**, from `model/experiments/frozen/cand-t75/FROZEN.json`.
  - The build command becomes `HF_HUB_OFFLINE=1 .venv/bin/python -m qexp.browser bundle cand-t75`.
  - Files to serve: `meta.json`, `crisis.onnx`, `vocab.json`, `emotion-tfidf.json` (about 4 MB, 1.2 MB gzip), `emotion-encoder.onnx` (91 MB, 83 MB gzip; gzip barely helps) and `encoder-vocab.json` (0.3 MB). `parity.json`, `analyzer.json` and `encoder-cases.json` are test-only.
  - Serve `.onnx` with long-lived caching. Call `createClassifier()` early, for example on quiz start, not when Q1 is submitted.
  - `null` still means rules only.
- [ ] `model/README.md` hosting section: cand-t75 is the current model, plus the new files, `wordpiece.js`, the HF-cache requirement and the parity command. Keep the CNN and tf-idf-only paragraphs as "older bundles".
- [ ] Check: `grep -n "t44\|0.25" docs/q1-model-handoff.md model/README.md` finds only historical mentions.

## Risks

1. **Payload on phones:** about 83 MB is transferred on first visit (91 MB in memory, plus a transient copy while the session is created). On a slow or metered connection, `createClassifier` resolves late or fails, and the quiz then runs on rules only. That is safe but loses emotion tie-breaks. Only an int8 or smaller encoder would fix this, and that requires re-freezing and evaluating a new candidate.
2. **Host per-file limits and compression:** not checked. Confirm that the host serves a 91 MB static file and sets caching headers for it.
3. **Tokenizer drift** if the vocab or revision changes. This is pinned: the bundle loads the frozen `revision`, and `encoder-cases.json` plus `wordpiece.test.js` fail on any mismatch.
4. **Quantization** is ruled out by the measurements above. It is not a toggle.
5. **Failure modes:** a fetch, session-create or run error and any invalid meta all end in `null`. This is covered by the extended `classify.test.js` cases.
6. **Freeze tag:** code changes under `qexp/` need the owner's `exp-freeze-3` tag (see Global constraints).
