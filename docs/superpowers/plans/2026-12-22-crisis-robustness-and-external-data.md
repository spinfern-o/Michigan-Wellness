# Crisis Robustness and External Crisis Test Data (Reddit C-SSRS) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking. In this repo, model work runs model-planner → model-integrator → model-security → model-guardrail (see `docs/model-agents.md` and `.claude/agents/model-security.md`). This plan replaces the planner step.

**Status:** implemented

**Goal:** Make crisis scoring in the browser independent of the emotion encoder in practice, fix the Python embedding-cache key bug, and measure the shipped crisis model on the Reddit C-SSRS Suicide Dataset (kept outside the repo) per user. The numbers are reported now and count toward the production gate only after CAPS accepts the source.

**Task type:** mixed. Tasks 1–2 are browser fixes, Task 3 is a pipeline fix, and Tasks 4–6 add an external evaluation path plus the docs. No crisis retrain, no data appended, no model file in the bundle changed (the Task 3 parity run regenerated `model/web/public/`: `meta.json` changed by its version date and the test-only `parity.json` by its reference scores).

**Note (CAPS gate decisions, 2026-12-22, after implementation):** CAPS lowered the crisis recall bar to a 0.80 Wilson lower bound, made `crisis_fpr` report-only (status `report`), added the gating `crisis_probe_flag_rate` (≤ 0.10 of ordinary student answers) and an emotion per-label precision floor of 0.85. The 73-positive figures below are for the old 0.95 bar (16 at 0.80). The Task 4 gate bullet on stale external data now says `crisis_fpr` is status `report` with value `None`. Acceptance criteria are unchanged; see `model/experiments/CRISIS_DATA_PROTOCOL.md`.

**Revision (2026-12-22, same day):** the owner chose the Reddit C-SSRS dataset and approved the download. The main session verified the file's md5 and read **only** its header and counts. Those facts replace the earlier guesses (see "C-SSRS facts"). Kept from the first draft: Tasks 1–2 as written, and the Task 3 bug fix. Changed: Task 3 also renames the cache file and fixes a test that would pass without checking anything. Task 4 is now per user (`group`) and has the acceptance list. New: Task 5 (converter). The docs and re-freeze task is now Task 6. Dropped: moving `_outside_repo` into `protocol.py`, because `qexp/audit.py:17` already imports it from `qexp.holdout`.

**Architecture:** `classify.js` runs the crisis model first, with its own timeout, then emotion. Python keys the encoder cache on raw text, in a new cache file. `scripts/cssrs_to_crisis.py` turns the C-SSRS CSV into `crisis.csv` with one post per row (`text,label,group,source`), outside the repo, and prints only counts. `qexp.crisis --external DIR` scores every post and flags a user if any of their posts is at or above the threshold. It writes only aggregate numbers into `crisis-report.json`. `qexp.final gate` counts an external source only if it is listed in `[production.crisis] accepted_external`, which is empty by default, and named in `caps-signoff.md`.

**Tech Stack:** JS (onnxruntime-web, vitest), Python 3.14 (`model/.venv`, pytest), git freeze protocol (`model/experiments/protocol.toml [freeze]`).

**Spec:** No separate spec. Requirements come from the 2026-12-22 implementation review (findings 1–4), `model/experiments/HOLDOUT_PROTOCOL.md` (which the crisis data follows) and the owner's C-SSRS decision.

## Acceptance criteria

- [x] A `classify()` call never starts the emotion run before the crisis run has settled (Task 1, order test).
- [x] A crisis run that takes longer than 3000 ms makes `classify()` resolve `null` within about 3.1 s (Task 1, timeout test).
- [x] An encoder output that is not 7 finite numbers gives zero emotions and the real `crisisScore` (Task 2).
- [x] Two texts in one batch that differ only by a straight vs curly apostrophe get the same vectors as when each is scored alone, and no embedding cache written before this change is read (Task 3).
- [x] `qexp.crisis --external DIR` refuses a directory inside the repo, rejects malformed rows with only row numbers in the error, and adds an `external` block with per-post and per-user (`group`) numbers. No row text, group id or external path appears in `crisis-report.json` or on stdout (Task 4 tests).
- [x] `crisis-report.json` holds no absolute path (Task 4 test).
- [x] With `accepted_external = []`, `qexp.final gate` keeps `crisis_recall` / `crisis_fpr` on the `test` split and its note names the external sources as reported but not counted. With a source accepted and named in `caps-signoff.md`, it uses that source's per-user split. Any mismatch blocks (Task 4 gate tests).
- [x] `scripts/cssrs_to_crisis.py SRC OUT` refuses an `SRC` or `OUT` inside the repo, checks the md5 before parsing, reads the label map from `protocol.toml`, fails on an unknown header or label, never calls `eval`, writes `OUT/crisis.csv` with mode 600 and prints only counts (Task 5 tests).
- [x] On the real file, the converter prints user counts Supportive 108, Indicator 99, Ideation 171, Behavior 77, Attempt 45, plus its unparsed count. `crisis-report.json` gains an `external` block for `reddit-cssrs` (Task 6, step 1).
- [x] `model/experiments/CRISIS_DATA_PROTOCOL.md` records the licence, citation, mapping table, per-user rule, 64-token caveat with the measured share, domain caveat and the run's counts (Task 6 grep).
- [ ] Full pytest and both vitest runs pass. `check_frozen` passes at `exp-freeze-5` (Task 6).

## Global Constraints

- Crisis-side failure (load, run, timeout, non-finite score) → `classify()` resolves `null`. Emotion-side failure → all 7 emotions 0, `crisisScore` untouched.
- `EMOTION_MS = 2000` (unchanged). New: `CRISIS_MS = 3000`.
- The `createClassifier` / `classify` return shape and `route.js` do not change. Teammates' contract and `docs/q1-model-handoff.md` usage stay valid.
- Browser vs Python parity stays at `parity_tolerance = 1e-4`.
- **External data handling (hard rule, every agent):** no agent downloads, opens, `cat`s, `head`s, samples or prints rows of the dataset or of `crisis.csv`. Code that touches them prints only column names, label value counts, row counts, hashes and aggregate metrics. Unknown label values are shown as `sha256[:8]`, never as the raw value. Error messages carry row numbers, never cell contents. Nothing derived from rows goes into the repo, the agent scratchpad or an LLM prompt, except aggregates.
- Dataset location: `~/data/reddit-cssrs/500_Reddit_users_posts_labels.csv` (owner-downloaded, mode 600). Converted output: `~/data/reddit-cssrs/converted/`. Both outside the repo.
- `data/augment/` is append-only. Rows are retired through `retired.csv`, never edited. This plan appends nothing there.
- No crisis retrain, vocab rebuild or promotion: those wait for CAPS. The C-SSRS data is test-only. `qcnn.train --cssrs` is a generic "extra training CSV" flag (`qcnn/data.py:43-46`; the README's shipped command passes `data/augment/crisis_umich.csv`). **Never** pass C-SSRS output to it.
- Commits have no `Co-Authored-By` line. Don't push without the owner's yes.
- Out of scope: the fp16 candidate and the `onnxruntime-web/wasm` import (own plan), recovering the unparseable C-SSRS rows, and any GoEmotions overlap check.

## C-SSRS facts

| Fact | Source |
|---|---|
| zenodo.org/records/2667859, file `500_Reddit_users_posts_labels.csv`, 3,622,335 bytes, md5 `be0addddd2bb64129d866ac41b625d04` | Zenodo record page (main session). Byte size **measured** with `stat` (metadata only). |
| Licence CC BY 4.0. Cite: Gaur, Alambo, Sain, Kursuncu, Thirunarayan, Kavuluru, Sheth, Welton, Pathak (2019), "Knowledge-aware Assessment of Severity of Suicide Risk for Early Intervention" | Zenodo record page (main session) |
| Header exactly `User,Post,Label`. 500 rows, one per user | header read by main session after md5 check |
| Labels: Supportive 108, Indicator 99, Ideation 171, Behavior 77, Attempt 45 | value counts, main session |
| `Post` parses with `ast.literal_eval` to a list of str for 472 rows. **28 do not parse.** Posts per parsed user: min 1, median 7, max 133. Total 6,745 | main session. Its CSV reader is not recorded, so Task 6 re-measures with the converter's reader |
| Default mapping (pending CAPS): positives 293 users, negatives 108, Indicator 99 reported separately | derived from the counts above |

**Measured** (`scratchpad/cssrs-plan/wilson_probe.py`, using `qexp.crisis.wilson` at `ci = 0.95`):
- A 95% lower bound ≥ 0.95 needs at least 73 positives, all caught.
- With 293 positive users, at most 7 may be missed. With 265 (if all 28 unparsed users were positives), at most 6.
- With 108 negative users, `max_fpr = 0.05` allows at most 5 flagged users.

**Decision: the 28 unparseable rows are excluded and counted by label, never guessed at.**
- Treating a raw field as one post would add list-syntax noise (the tokenizer keeps `'`, so `'i` becomes its own token) and squash many posts into one, of which the model reads only 64 tokens.
- That lowers per-user FPR for Supportive users in a way nobody could check. Excluding them only shrinks the sample, and the counts make that visible.
- Fail-closed for the whole file was rejected: it would make this file unusable while giving no extra safety, because the md5 already pins the exact bytes.

## Review Focus

1. **A low-end phone where the crisis run is slow because the emotion session is still being created.** The user expects rules-only routing, not a frozen submit button. Pinned by Task 1's timeout test.
2. **An encoder that returns NaN or the wrong length.** Crisis must still score. Pinned by Task 2.
3. **Someone points `--external` or the converter at a folder inside the repo.** It must be refused before anything is read. Pinned by Tasks 4 and 5.
4. **A malformed or crafted `crisis.csv`**: label outside `0/1/exclude`, empty text, a duplicate `(source, group, text)`, a group with mixed labels, a source name that isn't a short slug (it would carry text into the report keys), or a missing column. It must fail with row numbers, with nothing written. Pinned by Task 4.
5. **External numbers flipping the gate without CAPS.** An external split that would pass changes nothing while `accepted_external` is empty. Pinned by Task 4.
6. **Per-post vs per-user confusion.** Posts from one user are not independent, and C-SSRS labels are per user. The gate uses only per-user numbers. Per-post recall is a proxy, because not every post of an Ideation user expresses ideation. Pinned by Task 4's group test.

## Where to get crisis test data (CAPS may not have it)

The gate needs at least 73 crisis positives, all caught, for a 95% lower bound ≥ 0.95. Today there are 25, all team-written. CAPS can **review** and **sign off** on data without owning any. Sources, best first. Each URL was checked on 2026-12-22. For sources 3–5, licence and access terms were **not** read in full.

1. **Collect it at U-M under an IRB determination (best fit: same population, same question).**
   - Ask students to write short Q1-style answers **as a character in a vignette**. This avoids collecting real disclosures.
   - Add team-written rows from people other than the training-data author.
   - IRB: U-M Human Research Protection Program (https://hrpp.umich.edu/resource/criteria-for-irb-approval/). Behavioral studies go to IRB-HSBS, submitted through eResearch.
   - Follow `HOLDOUT_PROTOCOL.md` §1. This is the only source that measures what the quiz actually sees.
2. **Reddit C-SSRS Suicide Dataset** (Gaur et al., 2019). **Chosen by the owner; this plan implements it.** https://zenodo.org/records/2667859, CC BY 4.0. Facts above.
3. **UMD Reddit Suicidality Dataset** (CLPsych): UMD secure Enclave (https://enclave.umd.edu/datasets.html), by research application. The data-use agreement may forbid exporting text. The external split here only reads locally and writes numbers.
4. **SWMH**: https://zenodo.org/records/6476179. Files restricted to research use under an agreement.
5. **Crisis Text Line** (https://www.crisistextline.org/research-hub/): research partnerships only.

**Rules for any of these:**
- Read the licence before downloading.
- Get an IRB determination even for "public" data tied to U-M research.
- Keep it outside the repo.
- Never put rows into an LLM.
- Report each source separately.
- Out-of-domain data counts toward the gate only if CAPS accepts it in `caps-signoff.md` **and** the owner lists it in `[production.crisis] accepted_external` (a frozen protocol key, so changing it needs a tag bump).

---

### Task 1: Crisis runs first, with its own timeout

**Files:**
- Modify: `model/web/src/classify.js` (the `classify` closure, lines 75–83; add `CRISIS_MS` beside `EMOTION_MS` at line 16)
- Test: `model/web/test/classify.test.js`

**Interfaces:**
- Produces: `classify(text)` unchanged in shape. Crisis settles before emotion starts. Resolves `null` if crisis takes over `CRISIS_MS`.

- [ ] **Step 1: Write the failing tests** inside the existing `describe.each(DIRS)` block. Reuse `loadBytes` / `loadJson` / `hang` and the `InferenceSession.create` spy pattern from `returns the crisis score with zero emotions when an emotion run hangs` (lines 141–160). Session 0 is crisis (created at `classify.js:62`, before `loadEmotion` at line 73), session 1 is emotion.
  - `it.runIf(sessions === 2)('never starts the emotion run before the crisis run settles')`: wrap both sessions' `run` to push `'crisis:start'`, `'crisis:end'`, `'emotion:start'`. After `await ready(c)`, reset the array, then `await c.classify('i want to die')`. Expect `order.indexOf('emotion:start') > order.indexOf('crisis:end')`.
  - `it('resolves null when the crisis run takes longer than 3000 ms')`: arm session 0's `run` to `hang()`, then call `vi.useFakeTimers()` only after `createClassifier` resolved (session creation needs real timers). Start `classify`, `await vi.advanceTimersByTimeAsync(3100)`, expect `toBeNull()`, then `vi.useRealTimers()`.
- [ ] **Step 2: Run** `cd model/web && npx vitest run test/classify.test.js`. Expected (**predicted**, from `classify.js:80`, which starts both runs in one `Promise.all` with no crisis timer): both new tests FAIL. The order test fails because emotion starts in parallel; the timeout test never settles and hits vitest's timeout.
- [ ] **Step 3: Implement** in `classify`: race `run(crisis, ids).catch(() => null)` against a `CRISIS_MS` timer that resolves `null`, clearing it in `.finally` as `timed` does (lines 68–72). Return `null` unless `Number.isFinite(c?.[0])`. Only then `await (emotionScores && timed(emotionScores(s, ids).catch(off)))`.
  - A timed-out ORT run keeps going in the background. A next call on the same session may throw, and that is caught → `null`, which is fail-safe.
- [ ] **Step 4: Run** `npx vitest run` and `QCNN_BUNDLE_DIR=public npx vitest run`. Expected: all pass, including `matches Python probabilities` and the existing hang test (as implemented it no longer checks 2500 ms of wall-clock time, which flaked under load at HEAD too; it checks that the emotion timer fired, with zero emotions and the real crisis score). Baseline **measured** on this tree: `81 passed | 2 skipped` and `51 passed`.
- [ ] **Step 5: Commit** `fix(web): crisis scores before emotion starts and times out at 3 s`.

**For model-security:** `git diff model/web/src/classify.js` adds no `console.*` call, and the existing `console.warn` lines still print only `e?.message` (lines 65, 86).

### Task 2: Encoder output is checked

**Files:**
- Modify: `model/web/src/classify.js` (the line that builds `emotions` from `e`)
- Test: `model/web/test/classify.test.js`

- [ ] **Step 1: Write the failing test** `it.runIf(sessions === 2)('gives zero emotions and the real crisis score when the emotion output is malformed')`. Use **one** classifier and `await ready(c)` first. For each of `[]`, `new Float32Array(6)` and `[NaN, 0, 0, 0, 0, 0, 0]`, make session 1's `run` resolve `{ probs: { data: bad } }`. Expect all 7 emotions `0`, `crisisScore` within `tol` of `top(parity).crisis`, `console.warn` called exactly once across the three calls, and the warn calls not containing the text.
  - For the encoder bundle, `loadEmotion` mixes `e` into a length-7 array (`classify.js:48`), so a short `e` comes through as NaN entries. The check in `classify` catches both shapes.
- [ ] **Step 2: Run it.** Expected (**predicted**, `classify.js:82` copies `e[i]` unchecked): FAIL (NaN or undefined emotions).
- [ ] **Step 3: Implement**: treat `e` as missing unless `e.length === 7 && Array.prototype.every.call(e, Number.isFinite)` (works for typed arrays too), and route that case through `off(new Error('bad emotion output'))`.
- [ ] **Step 4: Run** both vitest commands. Expected: pass.
- [ ] **Step 5: Commit** `fix(web): malformed emotion output zeroes emotions, never touches crisis`.

### Task 3: Encoder cache keyed on raw text

**Files:**
- Modify: `model/qexp/models.py` (`EncoderLinear.__init__` line 171 and `_vectors` lines 174–191)
- Test: `model/tests/test_qexp_models.py`. Also update `model/tests/test_qexp_final.py:216`.

**Problem found while tracing:**
- The cache maps `row_id(t)` = `sha256(normalize(t))[:16]` (`qexp/audit.py:23-24`) to the embedding of whichever raw variant came first. Because `normalize` lowercases, applies NFKC and straightens apostrophes, an old entry under hash(`"don't"`) may hold the embedding of `"Don’t"`.
- If the new key were `sha256(raw)[:16]` in the same file, every already-normalized text would hit those old, possibly wrong entries. The plan's earlier "existing caches simply miss" was wrong.
- Fix: the cache **file name** changes, so old files are never read.
- `test_qexp_final.py:216` checks `row_id(...)` against cache ids. After the change it would pass without checking anything.

**Interfaces:**
- Produces: module-level `cache_key(text: str) -> str` (sha256 of the raw UTF-8 text, first 16 hex). `EncoderLinear._vectors(texts)` returns, for every text, `_embed`'s vector for that exact string. The cache file is `emb-<sha256(f"{model}@{revision}@raw")[:12]>.npz`.

- [ ] **Step 1: Write the failing tests** in `test_qexp_models.py`:
  - `test_encoder_cache_keys_on_raw_text`: monkeypatch `qexp.models._embed` to `lambda texts, m, r: np.array([[float(sum(map(ord, t)))] for t in texts])`. Build the model with `cache_dir=str(tmp_path)` and `write_cache = True`. Assert `_vectors(["don't", "don\u2019t"])` equals `np.vstack([_vectors(["don't"]), _vectors(["don\u2019t"])])` and that its two rows differ.
  - `test_encoder_ignores_pre_raw_cache`: write an `npz` at the **old** file name (`emb-<sha256(f"{model}@{revision}")[:12]>.npz`) holding `ids=[row_id("don't")]`, `vecs=[[-1.0]]`. Assert `_vectors(["don't"])[0, 0] != -1.0`.
- [ ] **Step 2: Run** `cd model && .venv/bin/python -m pytest -q tests/test_qexp_models.py -k "raw"`. Expected (**predicted**, `models.py:179-182` keys on `row_id` and reads the old file name): both FAIL.
- [ ] **Step 3: Implement**:
  - add `cache_key`;
  - in `_vectors`, `ids = [cache_key(t) for t in texts]`, and embed `list(dict.fromkeys(t for t, i in zip(texts, ids) if i not in known))`, mapped back by `cache_key`. This drops the `first` dict and the `from qexp.audit import row_id` import;
  - add `@raw` to the file-name hash in `__init__`;
  - in `test_qexp_final.py:196,216`, replace `row_id` with `qexp.models.cache_key`, so the holdout-never-cached check still checks something.
- [ ] **Step 4: Run** `.venv/bin/python -m pytest -q`, then `HF_HUB_OFFLINE=1 .venv/bin/python -m qexp.browser parity cand-t75`. Expected (**predicted**): all pass, parity `"status": "pass"`. The browser always embedded raw text, and the Python side now recomputes into a new cache file. The old `experiments/cache/emb-c6c1836bed62.npz` (gitignored, `model/.gitignore:11`) is left in place, unused.
- [ ] **Step 5: Commit** `fix(qexp): encoder cache keys on raw text in a new cache file`.

### Task 4: External crisis split, per user, with an acceptance list

**Files:**
- Modify: `model/qexp/crisis.py` (`_split` lines 26–31, `report` lines 34–55, `main` lines 58–63), `model/qexp/final.py` (`production_gate` lines 198–202), `model/experiments/protocol.toml` (`[production.crisis]`, lines 123–126)
- Reuse: `qexp.holdout._outside_repo` (imported the same way as `qexp/audit.py:17`), `qexp.audit.cross_near_duplicates` (`audit.py:36-42`), `qcnn.tokenize.tokenize`, `qcnn.export.MAX_LEN` (`export.py:15`, = 64)
- Test: `model/tests/test_qexp_crisis.py`, `model/tests/test_qexp_final.py`

**Interfaces:**
- `external/crisis.csv` format: header is exactly the set `{text, label, group, source}`.
  - `label` ∈ `{"0", "1", "exclude"}`.
  - `text` must not be empty after strip.
  - `group` must not be empty. One label per `(source, group)`.
  - `source` matches `^[a-z0-9-]{1,40}$`.
  - No duplicate `(source, group, text)`.
  - At least one positive group in total. `csv.field_size_limit` is raised to at least the file size.
- `_split(scores, labels, t, ci)`: `recall` / `recall_ci` become `None` when there are no positives, instead of `ZeroDivisionError`. The dev/test output is unchanged, because both always have positives.
- `report(protocol, external: Path | None = None) -> dict`. With `external`, adds:
  ```
  out["external"] = {
    "sha256": <sha256 of crisis.csv>,
    "post":  _split(post scores, post labels),            # label 0/1 posts only
    "group": _split(max post score per group, group labels),
    "excluded": {"n_groups", "n_posts", "flagged_groups"}, # label == "exclude", at the same threshold
    "share_posts_over_max_len": float,                    # len(tokenize(text)) > 64
    "near_dup_train_posts": int,                          # posts with char-TF-IDF cosine >= dev_protocol.near_dup_cosine vs crisis training text
    "by_source": {source: {"post", "group", "excluded", "share_posts_over_max_len"}},
    "accepted": {"sources": [...], "group": _split(...)} | None,   # pooled over production.crisis.accepted_external
  }
  ```
  - Groups are keyed by `(source, group)`. Group ids, text and the directory path are never written.
  - Crisis training text for `near_dup_train_posts` is `crisis_seed.csv` split `train` plus every `data/augment/crisis_*.csv`. That is a superset of the shipped training positives and hard negatives, so it is conservative.
  - The 200 GoEmotions negatives (`qcnn/train.py:103`) are left out. An overlap there would push recall down, not up.
- `"checkpoint"` becomes the protocol-relative string `c["checkpoint"]` instead of `str(ck)`. The committed `crisis-report.json` today holds an absolute path with the user's home directory (**measured**: `cat model/experiments/final/crisis-report.json`).
- Protocol: `[production.crisis] accepted_external = []  # sources CAPS accepted in caps-signoff.md; owner edits + tag bump`.
- Gate. Today `final.py:198-200` reads `cri["test"]` only, and `final.py:201` treats any non-empty `caps-signoff.md` as signed. New logic (move `signed`/the signoff text above `crisis_recall`):
  - `acc = pc["accepted_external"]` empty → split = `test`. If `cri["external"]` exists, the note says `external sources [...] reported, not counted: not in production.crisis.accepted_external`.
  - `acc` set, and `sorted(cri["external"]["accepted"]["sources"]) == sorted(acc)`, and the signoff file exists and its text contains every name in `acc` → split = `external.accepted.group`. The note says `external per-user split <names>`.
  - `acc` set but no external block, sources differ (stale report) or a name missing from the signoff → `crisis_recall` **blocked** (value `None`) and `crisis_fpr` status `report` with value `None` (report-only since the CAPS gate decisions). The note says why and to rerun `python -m qexp.crisis --external DIR`. Accepted sources never silently fall back to `test`.
  - When the recall lower bound is below `recall_ci_lower`, the note adds the smallest `n` with `wilson(n, n, ci)[0] >= recall_ci_lower`, computed rather than hard-coded (**measured** 73 at ci 0.95).

- [ ] **Step 1: Write the failing tests.** Fixtures are synthetic rows written in the test, in `tmp_path_factory` dirs outside the repo.
  - `test_external_inside_repo_refused`: a dir under the fixture's `_root` raises `ValueError` matching `"inside the repo"`, even though `crisis.csv` doesn't exist there (proves the check runs before any read).
  - `test_external_validates_rows` (parametrized): label `2`, empty text, duplicate `(source, group, text)`, mixed labels in one group, source `"Has Spaces"`, missing `group` column. Each raises `ValueError` whose message contains the 1-based row number (or the column name) and none of the row's text, and `crisis-report.json` is byte-identical afterwards.
  - `test_external_group_numbers`: 2 sources. Source `a`: positive group g1 with posts [high, low], positive group g2 [low, low], negative group g3 [low], excluded group g4 [high]. Source `b`: 1 positive, 1 negative group, **reusing the group id `g1`**. Monkeypatch `qexp.crisis.predict` to return a score from a dict by text. Assert:
    - `external.group.n_pos == 3`, `group.recall == 1/3` (g1 flagged, g2 not, and `b`'s g1 is separate and low);
    - `post.n_pos == 5`;
    - `excluded == {"n_groups": 1, "n_posts": 1, "flagged_groups": 1}`;
    - `by_source` has keys `a` and `b`;
    - `accepted is None` while `accepted_external = []`.
  - `test_external_writes_no_text_ids_or_paths`: after a report run, the JSON dump and `capsys` stdout contain none of the input texts, none of the group ids, not the external dir string and not `str(protocol["_root"])`.
  - `test_external_row_order_invariant`: the same rows shuffled with `random.Random(13)` give an identical `external` block, apart from `sha256`.
  - `test_external_long_and_near_dup_counts`: one post of 70 tokens → `share_posts_over_max_len` = 1/N. One post equal to a fixture seed `train` text → `near_dup_train_posts == 1`.
  - In `test_qexp_final.py`:
    - `test_gate_ignores_unaccepted_external`: `_gate_inputs` plus an external block whose `accepted` would pass → `crisis_recall.value == 0.96` (the `test` value) and the note contains `not counted`.
    - `test_gate_uses_accepted_external_and_explains_shortfall`: `accepted_external = ["x"]`, signoff text names `x`, `external.accepted = {"sources": ["x"], "group": 25 of 25 caught}` → `crisis_recall` `fail`, note contains `external` and `73`.
    - `test_gate_blocks_on_stale_or_unsigned_external` (parametrized): report sources `["y"]` vs protocol `["x"]`; no external block; signoff not naming `x` → `crisis_recall.status == "blocked"`.
- [ ] **Step 2: Run** `.venv/bin/python -m pytest -q tests/test_qexp_crisis.py tests/test_qexp_final.py`. Expected (**predicted**, `report` takes no `external` argument at `crisis.py:34` and the gate reads only `test` at `final.py:198`): the new tests FAIL. `test_gate_ignores_unaccepted_external` fails only on its note assertion. The 57 existing tests in the measured subset pass.
- [ ] **Step 3: Implement** `_load_external(protocol, d) -> list[dict]` (outside-repo check → validation → rows; reused by Task 5's test), `report(..., external=...)`, `--external DIR` in `main`, the protocol key and the gate switch. Validation runs to completion before anything is written.
- [ ] **Step 4: Run** the full pytest, then `.venv/bin/python -m qexp.crisis` with no flag. Expected: all pass. `crisis-report.json` differs from HEAD only in `"checkpoint"` (now `"checkpoints/crisis.pt"`), and `test.recall_ci[0]` is still `0.8668077490609515` (**measured** current value).
- [ ] **Step 5: Commit** `feat(qexp): per-user external crisis split, counted only when accepted`.

**For model-security:**
- the no-text/ids/paths test;
- the inside-repo refusal;
- `grep -n "print\|warn\|log" model/qexp/crisis.py` shows only the final `json.dumps(report)` print;
- `_split` output has only counts and rates.

### Task 5: C-SSRS converter

Ordered after Task 4 so its test can push the converter's output through Task 4's `_load_external`: converter and format cannot drift apart.

**Files:**
- Create: `model/scripts/cssrs_to_crisis.py` (run from `model/` as `PYTHONPATH=. .venv/bin/python scripts/cssrs_to_crisis.py SRC_CSV OUT_DIR [--protocol P]`, like `scripts/crisis_loop.py`)
- Modify: `model/experiments/protocol.toml`, adding:
  ```toml
  [crisis.external.reddit-cssrs]   # Gaur et al. 2019, zenodo.org/records/2667859, CC BY 4.0; test-only, never training
  md5 = "be0addddd2bb64129d866ac41b625d04"
  columns = ["User", "Post", "Label"]   # exact header, in order
  labels = { Supportive = "0", Ideation = "1", Behavior = "1", Attempt = "1", Indicator = "exclude" }  # pending CAPS ratification
  ```
- Test: `model/tests/test_cssrs_to_crisis.py` (load the script with `importlib.util`, as `tests/test_crisis_loop.py` does)

**Interfaces:**
- `convert(src: Path, out_dir: Path, protocol: dict) -> dict[str, int]`. The steps, in this order, before any parse:
  1. `_outside_repo` on **both** paths;
  2. streaming md5 (`hashlib.md5(usedforsecurity=False)`) against the protocol, then raise `csv.field_size_limit` to at least the file size. **Measured** in the scratchpad prototype: the default 131072 limit raises `csv.Error` on a 140 kB field, and the largest user has 133 posts;
  3. header must equal `columns`, else `ValueError` listing the header names (column names are allowed output);
  4. any label not in `labels` → `ValueError` with the count of rows and the distinct unknown values as `sha256[:8]`;
  5. for each row, `ast.literal_eval(Post)` must give a `list` of `str`. On `(ValueError, SyntaxError, TypeError, MemoryError, RecursionError)` or a non-list result, the user is **excluded** and counted as `unparsed_<Label>`. **Measured** (`scratchpad/cssrs-plan/proto/parse_probe.py`, Python 3.14.7): a 200k-deep `[` raises `SyntaxError`, `__import__('os')` raises `ValueError`, a dict or `[1, 2]` parses and is rejected by the type check;
  6. drop posts that are empty after strip (`empty_posts`) and exact duplicates within one user (`dup_posts`). A user left with no posts counts as `users_no_posts`;
  7. write `OUT_DIR/crisis.csv` (`text,label,group,source`, `source = "reddit-cssrs"`, `group = User`). `OUT_DIR` is created with mode 700 and the file is opened with `os.open(..., 0o600)`.
- Returns and prints (one `json.dumps` line) only integer counts: `users_<Label>`, `unparsed_<Label>`, `empty_posts`, `dup_posts`, `users_no_posts`, `posts_written`, `groups_written`.
- No `eval(`, `exec(`, `pickle` or `pandas` in the script.

- [ ] **Step 1: Write the failing tests**, on a synthetic CSV written in the test (never the real file). Set the fixture protocol's `md5` to the synthetic file's md5.
  - `test_refuses_paths_inside_repo`: `OUT_DIR` under the repo, and separately `SRC` under the repo, each raise `"inside the repo"`, and `OUT_DIR` is not created.
  - `test_md5_mismatch_writes_nothing`: wrong md5 → `ValueError` matching `md5`, `OUT_DIR` not created.
  - `test_unknown_header_or_label`: header `User,Text,Label` → error naming the header. Label `Severe` → error containing `sha256("Severe")[:8]` and **not** `Severe`.
  - `test_converts_synthetic`: 5 users, one per label, including:
    - an unparseable `Post` (`"['broken"`) for Attempt;
    - an empty post;
    - a within-user duplicate;
    - a 140 kB post;
    - a user whose only post is empty.

    Assert the counts dict exactly (shape **measured** by `proto/conv_proto.py`: `dup_posts 1, empty_posts 2, unparsed_Attempt 1, users_no_posts 1`, plus one `users_<Label>` per label). Also assert:
    - labels map through the protocol table (Indicator → `exclude`);
    - `crisis.csv` mode is `0o600`;
    - `qexp.crisis._load_external(protocol, OUT_DIR)` accepts it;
    - `capsys` stdout contains no post text and no user id.
  - `test_label_map_comes_from_protocol`: changing `labels` in the fixture protocol (Behavior → `"exclude"`) changes the output labels, which proves nothing is hard-coded.
  - `test_no_eval`: the script's source, with `literal_eval(` removed, contains no `eval(` and no `exec(`.
- [ ] **Step 2: Run** `.venv/bin/python -m pytest -q tests/test_cssrs_to_crisis.py`. Expected: FAIL (script missing).
- [ ] **Step 3: Implement** the script (prototype logic in `scratchpad/cssrs-plan/proto/conv_proto.py`) and the protocol table.
- [ ] **Step 4: Run** the full pytest. Expected: all pass.
- [ ] **Step 5: Commit** `feat(scripts): C-SSRS to crisis.csv converter; counts only, outside the repo`.

**For model-security:**
- the five tests above;
- `grep -nE "print|logging|warn" model/scripts/cssrs_to_crisis.py` shows one `print(json.dumps(counts))`;
- `stat -f %Lp ~/data/reddit-cssrs/converted/crisis.csv` gives `600` after Task 6.

### Task 6: Real-data run, crisis data protocol, docs and re-freeze

**Files:**
- Create: `model/experiments/CRISIS_DATA_PROTOCOL.md`
- Modify: `docs/q1-model-handoff.md` (the "Before real students use it" section points to the new protocol; the Loading paragraph at line 39 says `classify()` resolves `null` if the crisis run takes over 3 s), `model/README.md` (one line each for the converter and `--external`)
- Regenerated: `model/experiments/final/crisis-report.json`, `model/experiments/final/production-gate.json`
- Also commit the waiting "kms" doc changes already in the tree: `docs/q1-model-handoff.md` and `model/data/augment/crisis_slang.prompt.md` (append-only: additions only; `check_frozen` passes on them today, **measured**).

- [ ] **Step 1: Real-data run (counts only).** Run from `model/`:
  ```
  PYTHONPATH=. .venv/bin/python scripts/cssrs_to_crisis.py "$HOME/data/reddit-cssrs/500_Reddit_users_posts_labels.csv" "$HOME/data/reddit-cssrs/converted"
  .venv/bin/python -m qexp.crisis --external "$HOME/data/reddit-cssrs/converted"
  .venv/bin/python -m qexp.final gate
  ```
  Expected:
  - Converter: `users_Supportive 108, users_Indicator 99, users_Ideation 171, users_Behavior 77, users_Attempt 45` (from the main session's counts), and the `unparsed_*` counts summing to 28 (**predicted**: the same `ast.literal_eval` test the main session used; its CSV reader isn't recorded, so a different number means stop and compare counts, never rows).
  - `posts_written` ≤ 6,745 minus dropped posts.
  - Report: an `external` block with `by_source.reddit-cssrs`, and `accepted: null`.
  - Gate: `crisis_recall` stays `fail` at `0.8668…` from `test`, with a note containing `reddit-cssrs reported, not counted` (**predicted** from the Task 4 gate rule, with `accepted_external = []`).
  - **Predicted, not a target:** per-user FPR on Supportive users may be high, because those users post supportive replies in suicide-related subreddits, full of crisis vocabulary, and one flagged post flags the user. Record what is measured.
- [ ] **Step 2: Write the docs.** `CRISIS_DATA_PROTOCOL.md` contains:
  - the source list and rules above;
  - the `crisis.csv` format;
  - both commands;
  - **C-SSRS specifics**:
    - licence CC BY 4.0 and the full citation;
    - the mapping table from `protocol.toml`, marked "pending CAPS ratification";
    - the per-user rule (flagged if any post ≥ threshold; the gate uses per-user numbers; per-post numbers are a proxy because labels are per user);
    - the 28-unparsed exclusion and the Step 1 counts;
    - the **64-token caveat**: the crisis CNN reads `maxLen = 64` (`meta.maxLen`, `classify.js:57`; `qcnn/export.py:15`), so longer posts are truncated, and the measured `share_posts_over_max_len` goes here;
    - the **domain caveat**: adult Reddit posts from 2005–2016-era subreddits, not short U-M student answers, so these numbers say how the model reads explicit crisis language, not how it performs in the quiz;
    - the `near_dup_train_posts` value;
    - the rule that C-SSRS is test-only (never `--cssrs`).

  Check: `grep -c "zenodo.org/records/2667859\|enclave.umd.edu\|hrpp.umich.edu\|CC BY 4.0\|Gaur\|64 tokens\|per user" model/experiments/CRISIS_DATA_PROTOCOL.md` gives at least `7` (**predicted**: one line per required item).
- [ ] **Step 3: Run** the full pytest and both vitest commands. Expected: all pass.
- [ ] **Step 4: Commit** `docs: crisis data protocol with Reddit C-SSRS numbers; CAPS "kms" ruling` (no co-author line). Stage the listed files by name, never `git add -A`. The tree holds untracked `.codex/`, `.vscode/` and `design/quiz-slide-examples/`, which are not part of this plan.
- [ ] **Step 5: Re-freeze (owner)**, in this order:
  - set `tag = "exp-freeze-5"` in `model/experiments/protocol.toml`, extending its comment with `exp-freeze-5: crisis-first timeout, raw-text encoder cache, external crisis split + C-SSRS converter`;
  - commit `exp: re-freeze the protocol at exp-freeze-5`;
  - `git tag exp-freeze-5`;
  - `cd model && .venv/bin/python -c "from qexp.protocol import load_protocol, check_frozen; check_frozen(load_protocol()); print('check_frozen: OK')"`. Expected: `check_frozen: OK` (**measured** at exp-freeze-4 on this tree with the same command).
- [ ] **Step 6:** Ask the owner before pushing the branch and the tag.

**For model-security:**
- Search the repo, the scratchpad and `git log -p exp-freeze-4..HEAD` for the `sha256` of a few `crisis.csv` rows. Compute them with a script that prints only hashes, never by reading rows.
- `git diff --stat exp-freeze-4..HEAD` lists no file under `~/data`, and no CSV other than the regenerated report JSON.
- Check that the licence and citation are in the protocol doc.

---

## Risk checklist

1. **Served-file privacy — risk for committed reports; the model bundle was regenerated but its models did not change.**
   - Correction (implementation): Task 3 Step 4's `qexp.browser parity cand-t75` regenerates `model/web/public/` (gitignored). `meta.json` (version date) and `parity.json` (Python reference scores, now from the raw-keyed encoder cache) changed; `crisis.onnx`, `emotion-tfidf.json`, `emotion-encoder.onnx`, `encoder-vocab.json`, `analyzer.json` and `encoder-cases.json` did not (same sha256). `qcnn.export` is not run.
   - `classify.js` is served app code. Tasks 1–2 add no log line (model-security grep in Task 1).
   - Committed and not served, but published with the repo: `crisis-report.json` holds an absolute home path today (**measured**). The external block could leak text, group ids or the `~/data` path. Guarded by Task 4's `test_external_writes_no_text_ids_or_paths`.
2. **Trust boundaries — risk.**
   - Converter: paths, md5, header, labels and literal-only parsing, each failing closed (Task 5 tests).
   - `crisis.csv`: columns, labels, empty text, duplicates, mixed group labels and the source slug (`test_external_validates_rows`).
   - Gate: stale or unsigned accepted sources block (`test_gate_blocks_on_stale_or_unsigned_external`).
   - Browser: wrong-length or NaN emotion output (Task 2), and a hung crisis run (Task 1).
   - md5 is not collision-resistant. Accepted, because the threat is an accidental or wrong file, and the source is the publisher's checksum. `crisis.csv`'s sha256 is pinned in the report.
3. **Shortcuts and eval independence — risk (no training data changes; eval data added).**
   - Overlap between C-SSRS posts and crisis training text by char TF-IDF cosine ≥ 0.6: `near_dup_train_posts` (Task 4 test). GoEmotions negatives are left out, and that direction can only push recall down.
   - Same-author bias: posts of one user are pooled into one group, and the CI is over groups (`test_external_group_numbers`). C-SSRS authors are disjoint from the team authors by construction.
   - Per-token label rates: n/a, because no rows go into training.
   - Regression checks: n/a for the model, which is unchanged. For code, `matches Python probabilities` and the existing crisis tests run in Tasks 1–4.
4. **Freeze and append-only — risk.**
   - Frozen paths touched: `model/qexp/` (crisis.py, final.py, models.py), `model/experiments/protocol.toml`, `model/scripts/cssrs_to_crisis.py` (new; everything under `model/` is frozen unless allow-listed, `protocol.py:82-87`), `model/experiments/CRISIS_DATA_PROTOCOL.md`, `model/README.md`.
   - `model/web/src/classify.js` and `model/web/test/` are frozen too (under `model/`, not allow-listed). Only `model/tests/` is unfrozen.
   - Regenerated: `crisis-report.json`, `production-gate.json`. Append-only touched: `data/augment/crisis_slang.prompt.md` (additions only).
   - `check_frozen` fails from Task 1 until the owner runs Task 6 Step 5 (tag `exp-freeze-5`). No frozen candidate (`experiments/frozen/*/FROZEN.json`) is touched. `protocol_sha256` there is recorded only, never compared (`final.py:42`; no other reader per `grep -rn protocol_sha256 qexp`).
5. **Variance — n/a for seeds, risk for row order.**
   - No training. Scoring is deterministic: `load_ckpt` returns `m.eval()` (`qcnn/model.py:73`), `predict` runs under `torch.no_grad` (`qcnn/export.py:28`), Wilson intervals are closed-form (`crisis.py:16-23`), and the threshold is fixed from dev (0.44, equal to `meta.crisisThreshold` 0.44, **measured**).
   - Row order: `test_external_row_order_invariant`.
   - Spread that matters here is sampling, not seeds: the per-user Wilson CI is reported and gated.
6. **Stale state — risk.**
   - (a) Old encoder cache entries under colliding keys: the new cache file name means they are never read (`test_encoder_ignores_pre_raw_cache`).
   - (b) `test_qexp_final.py:216` would stop checking anything: switched to `cache_key` (Task 3 Step 3).
   - (c) A `crisis-report.json` computed under a different `accepted_external`: the gate blocks on a sources mismatch.
   - (d) Running `qexp.crisis` without `--external` drops the external block. With accepted sources the gate then blocks, never falls back.
   - (e) `production-gate.json` is regenerated in Task 6.
   - (f) The parity run regenerated the bundle (only `meta.json` and `parity.json` changed) and re-recorded `browser_parity` with the new `bundle_sha256` in `quiz-effect.json`, so parity is not stale. Test fixtures are unchanged.
7. **Fail-safe — risk.**
   - Crisis timeout or bad score → `null` (Task 1). Emotion malformed → zeros (Task 2). Converter and report errors raise before writing (Tasks 4–5). The gate blocks rather than passes on missing or stale input (Task 4).
   - Crisis-first routing in `route.js` is unchanged (not modified). There is no crisis model change, so no shipped-vs-candidate comparison is needed.
8. **Browser cost — n/a for the payload, predicted for latency.**
   - The `/model/` model files are unchanged in size and hash; only `meta.json` (version date) and the test-only `parity.json` were regenerated. `classify.js` grows by a few lines.
   - Latency (**predicted**): emotion now starts after crisis, so a call takes crisis + emotion instead of max(crisis, emotion). The crisis CNN at 64 tokens is small next to MiniLM, so the added time is the crisis run. The worst case is bounded at 3 s + 2 s; before, crisis had no bound at all.
   - Parity tolerance reached: unchanged, checked by `matches Python probabilities` in Task 1 Step 4.

## Decisions the code could not settle (owner / CAPS)

1. **Mapping ratification.** Supportive → 0; Ideation, Behavior, Attempt → 1; Indicator excluded and reported separately. CAPS ratifies, and a change means editing `protocol.toml` and bumping the tag.
2. **The 28 unparseable users.** This plan excludes them, with counts by label. Recovering them, for example after finding why they don't parse, would need a later plan, done without reading rows.
3. **FPR source once accepted.** The plan takes `crisis_fpr` from the same accepted per-user split. C-SSRS negatives are Supportive Reddit users, not ordinary student answers, so the owner may prefer to keep `crisis_fpr` on `test`.
4. **Replace vs add.** An accepted external split replaces `test` for the gate. Requiring both would be unpassable, because `test` has 25 positives and needs 73.
5. **IRB determination** for using this public dataset in U-M work. The source rules say to get one. The owner decides before the numbers are presented as research.
6. **Task order.** The brief asked for the converter before Task 4 or merged into it. It is after Task 4 here, so its test can validate output through Task 4's loader.
