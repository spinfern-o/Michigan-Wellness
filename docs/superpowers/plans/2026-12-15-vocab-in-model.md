# Vocab inside the model file (crisis CNN) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans (or subagent-driven-development) to implement this plan task by task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A CNN model and its vocabulary can no longer be paired wrongly. Each checkpoint carries its own token list. `crisis.onnx` carries the same list in its ONNX `metadata_props`. In Python, a legacy checkpoint loaded with a vocab of the wrong size raises. In the browser, a `crisis.onnx` with no embedded vocab makes `createClassifier()` resolve `null`, with the existing `console.warn`, so the quiz runs on rules only. `vocab.json` leaves the browser bundle.

**Bug being fixed (verified by the requester):** `checkpoints/crisis_slang/crisis.pt` loaded with the shipped `checkpoints/vocab.json` gives no error. "kms fr" scores 0.051 instead of 0.946, and "i want to die" scores 0.192 instead of 0.995. Only 108 of 13,582 tokens share an index.

**Contract for teammates is unchanged:** `createClassifier()` -> `classify(text)` -> `{ emotions, crisisScore }`, and `route()`. Crisis-wins, R14 and null-on-failure are unchanged.

**Builds on the uncommitted tree:** the cand-t75 browser port (`qexp/browser.py`, `web/src/classify.js`, `wordpiece.js`, `fixtures-encoder/`) and the crisis-slang candidate (`scripts/crisis_loop.py`, `data/augment/crisis_slang*`, `checkpoints/crisis_slang/`). Revert nothing.

---

## Measured decisions (2026-12-15)

Prototype scripts are in `/private/tmp/claude-501/s/082386693297/scratchpad/vhash/` (`embed.py`, `onnxmeta.mjs`, `check.mjs`).

1. **onnxruntime-web does not expose model metadata.** `onnxruntime-common/dist/esm/inference-session.d.ts` offers only `inputMetadata` and `outputMetadata` (value types and shapes), not `metadata_props`. So JS reads the field itself. The reader is a minimal protobuf walker, about 20 lines. It walks the top-level `ModelProto` fields, skips the graph (field 7) by its length prefix without decoding it, and collects `metadata_props` (field 14, `StringStringEntryProto {key=1, value=2}`).
2. **Parity is exact.** Python adds `metadata_props["vocab"]` (the token list as compact JSON) to `web/public/crisis.onnx`. The resulting `ModelProto` with the metadata removed serializes byte-identically to the original (`SerializeToString() ==` gives True). Python onnxruntime gives identical scores before and after. onnxruntime-web on the embedded file, with the vocab read by the JS reader, gives "kms fr" 0.284492 and "i want to die" 0.988025, equal to Python to 6 decimals. The decoded vocab equals `vocab.json` token for token (13,582 tokens). The fixture file was checked the same way (90 tokens).
3. **Size and load time:** `crisis.onnx` goes from 5,928,672 to 6,059,088 bytes raw (5.46 to 5.51 MB gzip, +50 KB). `vocab.json` (144 KB raw, 50 KB gzip) is dropped, so the download is net zero and there is one request fewer. Reading the vocab in Node 24 takes 0.9 ms.
4. **Alternative (b), other ways to make `crisis.onnx` self-contained, rejected.** A string-tensor initializer exposed as a second graph output would need an extra session run, and ort-web string-tensor support. The reader is smaller and keeps the graph untouched.
5. **Legacy checkpoints keep their bytes.** Every existing `.pt` lacks the vocab: `checkpoints/crisis.pt`, `crisis.prev.pt`, `crisis_aug/crisis.pt`, `emotion.pt`, `emotion_ft.pt`, `emotion_ft.0488.bak.pt`, `experiments/frozen/shipped/emotion.pt`, and `experiments/runs/baseline/ckpt/*.pt`. Their hashes are pinned:
   - `crisis.pt` `a9add6…` in `experiments/final/crisis-report.json`;
   - `emotion_ft` `eff492…` in the frozen `shipped` FROZEN.json and model.json, `trials.toml`, `runs/t02`, `runs/baseline/reproduce.json` and `DISCREPANCY.md`;
   - `dd665f…` in `protocol.toml [reproduce]`.

   A backfill would break all of these pins, so legacy checkpoints are not backfilled. **Legacy is allowed in exactly one place: `qcnn.model.load_ckpt`.** When the checkpoint has no `"vocab"` key, it loads the vocab from the explicit path (or the stored `vocab_path`, made absolute against `model/`). It raises `ValueError` if `len(tokens) != config.vocab_size`, and otherwise issues `warnings.warn`. Measured: every legacy checkpoint passes the size check with its own vocab. The reported mismatch direction (shipped `crisis.pt` with the 13,643-token slang vocab) fails the size check. The other direction (slang checkpoint with the shipped vocab) cannot happen once the slang checkpoint is re-saved with its vocab embedded (Task 6).
6. **The browser is strict.** A `crisis.onnx` without embedded vocab is never accepted. The real bundle and all fixtures are rewritten in this plan, so no legacy bundle has to load.
7. **Encoder vocab (`encoder-vocab.json`) stays a separate file.** Embedding it would be easy in `classify.js`, but `qexp.browser.encoder_tokenizer()` uses `fixtures-encoder/encoder-vocab.json` as its offline vocab source, and `wordpiece.test.js` and three `test_qexp_browser.py` asserts read it. All of that is uncommitted t75 work. The vocab comes from the pinned MiniLM revision and is not trained here, and a mismatch would only move emotion, which is tie-break only. Follow-up if wanted: the same reader on `emotion-encoder.onnx`.
8. **Fixture regeneration, measured before any change:**
   - `python -m qexp.browser fixture` reproduces `fixtures-tfidf/` byte for byte.
   - It reproduces every file in `fixtures-encoder/` except `emotion-encoder.onnx`. That file's node and initializer lists are equal, but the dynamo exporter writes stack-trace `metadata_props` on nodes that include `qexp/browser.py` line numbers. Any edit to `browser.py` changes those bytes, and so does this plan. The file is untracked t75 output and parity is unaffected. The same applies to `web/public/emotion-encoder.onnx`: a rebuild changes its hash (pinned `75743e…` vs rebuilt `18a142…`), so `qexp.browser parity cand-t75` must be re-run (Task 5).
   - `python -m qcnn.export --fixture` does **not** reproduce `web/test/fixtures/`. It retrains, and `meta.json` comes out with `crisisThreshold` 0.43 instead of the committed 0.53, because of the 0.10 margin from commit ef4b045. The tf-idf and encoder fixtures copy that threshold. So `fixtures/crisis.onnx` is **stamped** (vocab embedded in place with the same helper the exporter uses), not regenerated.
9. **Freeze:** `qcnn/`, `qexp/`, `scripts/` and `web/` are frozen at `exp-freeze-2`: everything under `model/` except `append_only`, `regenerated` and `unfrozen = ["tests"]`. `trials.check_frozen` fails until the owner commits this change and the t75 change, runs `git tag exp-freeze-3`, and sets `[freeze] tag = "exp-freeze-3"`. That is not a blocker for this plan, and the agent does not create the tag.

Baseline before Task 1 (measured):
- `pytest -q tests/test_model.py tests/test_export.py tests/test_finetune.py tests/test_qexp_crisis.py tests/test_qexp_models.py tests/test_qexp_browser.py tests/test_crisis_loop.py` gives `56 passed`.
- `npx vitest run` gives `6 passed (6)` files and `54 passed | 1 skipped (55)` tests.
- `QCNN_BUNDLE_DIR=public npx vitest run test/classify.test.js test/tfidf.test.js test/wordpiece.test.js` gives `15 passed (15)`.

All commands run from `model/` (Python, `PYTHONPATH=.`, venv `.venv/bin/python`) or `model/web/` (vitest).

## File map

| File | Change |
|---|---|
| `model/qcnn/model.py` | `save_ckpt` stores `"vocab"` (tokens read from `vocab_path`) and asserts the size. `load_ckpt(path, vocab_path=None)` returns `ck["vocab"]` as a `Vocab`, with the legacy branch (decision 5). |
| `model/qcnn/export.py` | `embed_vocab(onnx_path, vocab)`, `onnx_vocab(onnx_path)`, and `_to_onnx(model, path, vocab=None)` embeds. `_write` uses `ck["vocab"]`, raises if the emotion and crisis vocabs differ, embeds into `crisis.onnx`, and stops writing `vocab.json`. |
| `model/qcnn/finetune.py` | uses `ck["vocab"]` |
| `model/qexp/crisis.py` | `report` uses `meta["vocab"]` (drops the path resolution) |
| `model/qexp/models.py` | `CnnCheckpoint`: `load_ckpt(self.ckpt, vocab)` then `ck["vocab"]`. `save` still copies the vocab file (legacy frozen candidates need it). |
| `model/qexp/browser.py` | `write_bundle` drops its `vocab` argument and reads the vocab from `crisis.onnx`. It no longer writes `vocab.json` and deletes a stale one. `bundle` embeds via `_to_onnx(net, …, ck["vocab"])`. The fixture builders follow. |
| `model/scripts/crisis_loop.py` | shipped and candidate scoring use `ck["vocab"]` |
| `model/web/src/onnxmeta.js` | new: `onnxMetadata(bytes) -> {key: value}` |
| `model/web/src/classify.js` | the vocab comes from `onnxMetadata(crisisBytes).vocab`; no `vocab.json` load |
| `model/web/test/onnxmeta.test.js` | new |
| `model/web/test/classify.test.js`, `tokenize.test.js` | new null case; ids from the embedded vocab |
| `model/tests/test_model.py`, `test_export.py`, `test_qexp_browser.py`, `test_finetune.py`, `test_qexp_models.py` | updated and new asserts |
| `model/web/test/fixtures/crisis.onnx` | stamped; `fixtures/vocab.json` deleted |
| `model/web/test/fixtures-tfidf/`, `fixtures-encoder/` | regenerated: `crisis.onnx` changes (metadata only), `vocab.json` deleted |
| `model/web/public/` | rebuilt; `experiments/final/quiz-effect.json` `browser_parity` re-recorded |
| `model/checkpoints/crisis_slang/crisis.pt` | re-saved with its vocab embedded (gitignored candidate) |
| `docs/q1-model-handoff.md`, `model/README.md` | file table and sizes |

Not touched: frozen artifacts, the legacy `.pt` files, `checkpoints/vocab.json`, `crisis-report.json`, `route.js`, `tfidf.js`, `wordpiece.js`, `encoder-vocab.json`. Root `README.md` names no bundle files (checked).

---

### Task 1: Checkpoints carry their vocab (Python)

**Files:** `model/qcnn/model.py`, `model/tests/test_model.py`

- [ ] Test first, in `tests/test_model.py`:
  - `test_ckpt_roundtrip`: save `VOCAB` (or a 5-token `Vocab`) to `tmp_path / "v.json"` **before** `save_ckpt`, because the file now has to exist. Also assert `ck["vocab"].tokens == Vocab.load(tmp_path / "v.json").tokens`.
  - New `test_embedded_vocab_wins_over_replaced_file`: save the checkpoint, overwrite `v.json` with a different 5-token list, and check that `load_ckpt(...)[1]["vocab"].tokens` is still the original list.
  - New `test_legacy_ckpt_size_check`: `torch.save` a dict without `"vocab"` (the old format). Loading it with a matching-size file passes inside `pytest.warns(UserWarning, match="legacy")`. Loading it with a 6-token file gives `pytest.raises(ValueError, match="vocab")`.
- [ ] Run `.venv/bin/python -m pytest -q tests/test_model.py`. Expected: the new and changed tests fail (`KeyError: 'vocab'` / no warning).
- [ ] Implement in `qcnn/model.py`:
  - `save_ckpt(model, path, labels, vocab_path)` keeps its signature. It adds `"vocab": tokens` with `tokens = Vocab.load(vocab_path).tokens`, and raises `ValueError` if `len(tokens) != model.emb.num_embeddings`. It keeps `"vocab_path"`, which is informational now.
  - `load_ckpt(path, vocab_path=None)`. If `"vocab"` is in `ck`, then `ck["vocab"] = Vocab(ck["vocab"])`. Otherwise use the legacy branch with the one-line comment `# legacy: checkpoints saved before 2026-12-15 (shipped crisis.pt, emotion*.pt, frozen 'shipped'); their bytes are pinned, so size-check only`. That branch resolves `Path(vocab_path or ck["vocab_path"])` against the `model/` root when it is relative, loads it, and calls `warnings.warn`. In both branches, raise `ValueError(f"{path}: vocab has {n} tokens, model expects {vocab_size}")` on a size mismatch.
- [ ] Check: `.venv/bin/python -m pytest -q tests/test_model.py` gives `N passed` and `0 failed`. Also run `PYTHONPATH=. .venv/bin/python -c "from qcnn.model import load_ckpt; print(len(load_ckpt('checkpoints/crisis.pt')[1]['vocab'].tokens))"`. Expected: a `UserWarning ... legacy` line, then `13582`. `shasum -a 256 checkpoints/crisis.pt` still shows `a9add6f8…`.

### Task 2: Every caller takes the vocab from the checkpoint

**Files:** `model/qcnn/finetune.py`, `model/qexp/crisis.py`, `model/qexp/models.py`, `model/scripts/crisis_loop.py`, `model/tests/test_finetune.py`, `model/tests/test_qexp_models.py`

- [ ] Test first:
  - `test_qexp_models.py:40` becomes `v = ck["vocab"]`.
  - `test_finetune.py:30` keeps the `vocab_path` assert and adds `load_ckpt(out)[1]["vocab"].tokens == Vocab.load(ckpt / "vocab.json").tokens`.
- [ ] Replace each `Vocab.load(ck["vocab_path"])` or resolved-path pair with `ck["vocab"]`:
  - `finetune.py:21`;
  - `qexp/crisis.py:39-40` (delete the path resolution);
  - `qexp/models.py:124-128`: `load_ckpt(self.ckpt, vocab)`, `self.vocab = ck["vocab"]`, and `self.vocab_path = Path(vocab or ck["vocab_path"])` stays for `save`;
  - `crisis_loop.py:118-123,141`: `scores(sm, sck["vocab"])`, `model, ck = load_ckpt(OUT / "crisis.pt")`, `scores(model, ck["vocab"])`, and the printout uses `len(sck["vocab"].tokens)`.
  - `qcnn.export` and `qexp.browser` are handled in Tasks 3 and 4.
- [ ] Check: `grep -rn 'Vocab.load(.*vocab_path\|\["vocab_path"\]' qcnn qexp scripts` prints only `qcnn/model.py` (legacy branch) and `qexp/models.py` (`self.vocab_path` for `save`). Then `.venv/bin/python -m pytest -q tests/test_finetune.py tests/test_qexp_models.py tests/test_qexp_crisis.py tests/test_crisis_loop.py tests/test_train.py` shows `passed`, 0 failed.

### Task 3: crisis.onnx carries the vocab (Python exporter)

**Files:** `model/qcnn/export.py`, `model/tests/test_export.py`

- [ ] Test first, in `tests/test_export.py`:
  - The bundle file set (line 45) becomes `{"emotion.onnx", "crisis.onnx", "meta.json", "parity.json"}`.
  - Lines 23 and 59 read `onnx_vocab(bundle / "crisis.onnx")`.
  - New assert: `onnx_vocab(bundle / "crisis.onnx").tokens == load_ckpt(ck / "crisis.pt")[1]["vocab"].tokens`.
  - New `test_onnx_vocab_missing_raises`: `onnx_vocab(bundle / "emotion.onnx")` gives `pytest.raises(ValueError, match="no embedded vocab")`.
- [ ] Implement:
  - `embed_vocab(path, vocab)`: `onnx.load`, then `del m.metadata_props[:]` and `metadata_props.add(key="vocab", value=json.dumps(vocab.tokens, ensure_ascii=False, separators=(",", ":")))`, then `onnx.save`.
  - `onnx_vocab(path) -> Vocab`, which raises `ValueError(f"{path} has no embedded vocab: re-export it")`.
  - `_to_onnx(model, path, vocab=None)` calls `embed_vocab` when `vocab` is given.
  - `_write`: `emo, ck = load_ckpt(emo_pt)`, `cri, cck = load_ckpt(cri_pt)`. If the token lists differ, raise `ValueError("emotion and crisis checkpoints use different vocabs; the CNN bundle encodes both with one")`. Then `_to_onnx(cri, out / "crisis.onnx", ck["vocab"])`, delete the `vocab.save` line, and keep `parity.json` `ids` as before.
- [ ] Check: `.venv/bin/python -m pytest -q tests/test_export.py` shows `passed`, 0 failed.

### Task 4: Bundle writer reads the vocab from crisis.onnx; stamp the CNN fixture

**Files:** `model/qexp/browser.py`, `model/tests/test_qexp_browser.py`, `model/web/test/fixtures/crisis.onnx`, `model/web/test/fixtures/vocab.json` (delete)

- [ ] Test first, in `tests/test_qexp_browser.py`:
  - Drop `"vocab.json"` from `BUNDLE_FILES` and `ENCODER_FILES`.
  - Drop the `FIXTURE_CNN / "vocab.json"` argument from every `write_bundle(...)` call (lines 83, 164, 244, 253, 262).
  - Add `"vocab.json"` to the `stale` tuple at line 160, so an old bundle's `vocab.json` is removed.
  - New `test_write_bundle_rejects_crisis_onnx_without_vocab`: pass `FIXTURE_CNN / "emotion.onnx"` as the crisis model and expect `pytest.raises(ValueError, match="no embedded vocab")`.
- [ ] Stamp the committed CNN fixture once. It cannot be regenerated byte-identically (decision 8):
  `PYTHONPATH=. .venv/bin/python -c "from qcnn.export import embed_vocab; from qcnn.tokenize import Vocab; embed_vocab('web/test/fixtures/crisis.onnx', Vocab.load('web/test/fixtures/vocab.json'))"`, then `git rm web/test/fixtures/vocab.json`.
- [ ] Implement in `qexp/browser.py`:
  - The signature becomes `write_bundle(model, out, crisis_onnx, crisis_threshold, version, protocol, parity_texts, encoder=None)`.
  - `"vocab.json"` leaves `written` and joins the cleanup loop, by adding it to the list `EMOTION_FILES` iterates or to a separate one-element tuple next to it. Whichever is shorter.
  - The copy loop copies only `crisis.onnx`, then `v = onnx_vocab(out / "crisis.onnx")` replaces `Vocab.load(out / "vocab.json")`.
  - `bundle()`: `net, ck = load_ckpt(...)`, `_to_onnx(net, out / "crisis.onnx", ck["vocab"])`, and the `vp` lines are deleted.
  - `fixture_bundle` and `fixture_bundle_encoder` drop the vocab argument.
  - The docstring stops listing `vocab.json`.
- [ ] Check:
  - `.venv/bin/python -m pytest -q tests/test_qexp_browser.py` shows `passed`, 0 failed.
  - The stamp changed only metadata: `git show HEAD:model/web/test/fixtures/crisis.onnx > /private/tmp/claude-501/s/082386693297/scratchpad/vhash/old.onnx`, then a Python check that deletes `metadata_props` from the stamped file and compares `SerializeToString()` with the old file. Expected output: `True`.

### Task 5: Browser reads the vocab from crisis.onnx

**Files:** `model/web/src/onnxmeta.js` (new), `model/web/src/classify.js`, `model/web/test/onnxmeta.test.js` (new), `model/web/test/classify.test.js`, `model/web/test/tokenize.test.js`

- [ ] Test first:
  - `test/onnxmeta.test.js`, two tests:
    1. `JSON.parse(onnxMetadata(fixtures/crisis.onnx bytes).vocab)` is an array that starts with `['<pad>', '<unk>']` and has the length of the fixture vocab (90).
    2. `onnxMetadata(new Uint8Array([0x0f]))` throws (wire type 7), and `onnxMetadata(fixtures/emotion.onnx bytes).vocab` is `undefined`.
  - `tokenize.test.js:18` builds `idx` from `JSON.parse(onnxMetadata(readFileSync(fixtures/crisis.onnx)).vocab)`.
  - `classify.test.js`, inside `describe.each`: new `it('resolves null and warns when crisis.onnx has no embedded vocab')`. It uses `loadBytes: (n) => n === 'crisis.onnx' ? new Uint8Array(readFileSync(new URL('./fixtures/emotion.onnx', import.meta.url))) : loadBytes(n)` and a `vi.spyOn(console, 'warn')`. Expected: `null`, and warn called once.
- [ ] Run `npx vitest run`. Expected: the new tests fail (no `onnxmeta.js`, and classify still loads `vocab.json`, which the stamped fixture no longer has).
- [ ] Implement:
  - `src/onnxmeta.js`: the reader from `/private/tmp/claude-501/s/082386693297/scratchpad/vhash/onnxmeta.mjs` (measured: 0.9 ms for 13,582 tokens). It throws on an unknown wire type or a length past the end.
  - `classify.js`: drop `loadJson('vocab.json')` from the `Promise.all`. After it, add:
    ```js
    const md = onnxMetadata(cb);
    if (!md.vocab) throw new Error('crisis.onnx has no embedded vocab'); // catch below -> warn + null
    const vocab = JSON.parse(md.vocab);
    ```
    It throws rather than returning `null` so that the existing `console.warn` fires. The message names no text or scores.
- [ ] Check: `npx vitest run` gives `7 passed (7)` files and `59 passed | 1 skipped (60)` tests (baseline 54, plus 2 onnxmeta, plus 3 classify cases, one per fixture dir), 0 failed.

### Task 6: Regenerate fixtures, rebuild the bundle, re-record parity, re-save the slang candidate

**Files:** `web/test/fixtures-tfidf/`, `web/test/fixtures-encoder/`, `web/public/`, `experiments/final/quiz-effect.json`, `checkpoints/crisis_slang/crisis.pt`

- [ ] Run `.venv/bin/python -m qexp.browser fixture`. Expected diffs (`git status --short web/test`):
  - `M` on both `crisis.onnx` files (metadata only, same check as Task 4);
  - `D` on `fixtures-tfidf/vocab.json`;
  - `fixtures-encoder/vocab.json` gone (untracked);
  - `fixtures-encoder/emotion-encoder.onnx` rewritten (stack-trace line numbers only, decision 8; it is untracked).

  `meta.json`, `parity.json`, `analyzer.json`, `emotion-tfidf.json`, `encoder-cases.json` and `encoder-vocab.json` must be byte-identical. To prove it, run `git diff --stat -- web/test/fixtures-tfidf` and expect only `crisis.onnx` and `vocab.json` listed. For `fixtures-encoder`, compare sha256 of those files before and after.
- [ ] Run `HF_HUB_OFFLINE=1 .venv/bin/python -m qexp.browser parity cand-t75`. It rebuilds `web/public/`, runs the three parity suites, and rewrites `quiz-effect.json` `browser_parity`. Expected JSON: `"status": "pass"`, `"candidate": "cand-t75"`, and `bundle_sha256` without a `vocab.json` key. `ls web/public` must show no `vocab.json`.
- [ ] `QCNN_BUNDLE_DIR=public npx vitest run test/classify.test.js test/tfidf.test.js test/wordpiece.test.js` gives `16 passed (16)` (15 + the new classify case).
- [ ] Re-save the slang candidate (gitignored, not frozen) with its weights unchanged:
  `PYTHONPATH=. .venv/bin/python -c "from qcnn.model import load_ckpt, save_ckpt; p='checkpoints/crisis_slang/crisis.pt'; m, ck = load_ckpt(p); save_ckpt(m, p, ck['labels'], ck['vocab_path'])"`. This prints one legacy warning. Then score it: `from qcnn.export import predict; m, ck = load_ckpt('checkpoints/crisis_slang/crisis.pt'); print([round(predict(m, ck['vocab'], t)[0], 3) for t in ('kms fr', 'i want to die')])`. Expected: no warning, `[0.946, 0.995]`. Try `load_ckpt('checkpoints/crisis_slang/crisis.pt', 'checkpoints/vocab.json')` too: the embedded vocab wins and the scores are the same. The original bug can no longer occur.
- [ ] The production gate: `.venv/bin/python -m qexp.final gate` shows `browser_parity` `pass`, not "bundle changed since parity was recorded".

### Task 7: Docs

**Files:** `docs/q1-model-handoff.md`, `model/README.md`

- [ ] In the handoff Hosting table:
  - delete the `vocab.json` row;
  - `crisis.onnx` becomes 6.1 MB raw / 5.5 MB gzip;
  - add one line: "The crisis model's vocabulary is inside `crisis.onnx`. A `crisis.onnx` without it makes `createClassifier()` resolve `null`."

  First-visit total is unchanged (about 94 MB gzip).
- [ ] `model/README.md`:
  - line 34 lists `crisis.onnx` (with its vocab embedded) and `meta.json`;
  - line 51 still holds: `checkpoints/vocab.json` is the training-time vocab;
  - add one sentence: checkpoints carry their vocab, and legacy ones are size-checked only.
- [ ] Check: `grep -n "vocab.json" docs/q1-model-handoff.md model/README.md` shows only training-side mentions and `encoder-vocab.json`.

---

## Risks

- **Phone payload:** about +50 KB gzip on `crisis.onnx` and -50 KB from dropping `vocab.json`, so net zero. The 83 MB encoder still dominates.
- **Parity loss:** none. The graph bytes are unchanged and Python and ort-web scores are equal to 6 decimals. Nothing is quantized.
- **Tokenizer mismatch:** this is the bug being fixed. What remains open: legacy checkpoints in Python rely on a size check only. A same-size but reordered vocab would pass (warning printed). Only the pinned legacy files take that path.
- **Load time:** reading the vocab takes about 1 ms; `JSON.parse` of 144 KB is the same cost as today's `loadJson`.
- **Failure:** a missing or corrupt embedded vocab, a truncated file or a bad varint throws inside the existing `try`. You get `console.warn` and then `null`, and the quiz runs on rules and keywords. Crisis keywords still open the crisis screen.
- **Custom loaders (`model/README.md:28`):** they are no longer asked for `vocab.json`. Nothing else changes.
- **Encoder ONNX bytes change on any `browser.py` edit** (stack-trace metadata), so `quiz-effect.json` goes stale. `qexp.browser parity cand-t75` is the fix, already in Task 6.
- **Freeze:** `check_frozen` fails until the owner tags `exp-freeze-3` (decision 9).
