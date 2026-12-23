**Status:** approved (owner, 2026-12-23; see "Owner decisions")

# Crisis head on the MiniLM encoder the bundle already downloads, OR-ed with the shipped crisis CNN

> **For agentic workers:** model work runs model-planner → model-integrator → model-security → model-guardrail (`docs/model-agents.md`). This plan replaces the planner step. Steps use `- [ ]` checkboxes.

**Goal (one sentence):** train a CANDIDATE crisis head (one logistic unit, max-pooled over each user's posts) on frozen all-MiniLM-L6-v2 embeddings, combine it with the shipped crisis CNN as "flag if either flags", score that combination with the repo's production gate on the same held-out Reddit C-SSRS users, and, only if it passes, make the browser read the head from the encoder run it already does for emotion. Do **not** promote it.

**Task type:** crisis retrain/data (Tasks 1–4). It also covers the format/pipeline change (Task 5: a second output on `emotion-encoder.onnx`) and the browser port (Task 6) that the candidate needs. Neither changes a served file.

**Not in scope:** promotion (a separate gated step, listed at the end), fine-tuning the encoder, scoring windows, applying the emoji map to the encoder, new data rows, and any change to `route.js`, the MCQs, the keyword matcher or the resource catalog.

## Acceptance criteria

- [ ] `qexp.crisis.report` scores a `crisis-head.json` checkpoint as `max(shipped CNN, calibrated head)`. Its threshold is the CNN's own dev-rule cutoff. For a plain CNN checkpoint it writes exactly what it wrote before. Every crafted or mismatched `crisis-head.json` in the Task 1 list raises before anything is scored or written (Task 1 tests).
- [ ] `scripts/crisis_head.py` refuses in-repo dirs, a changed converted file and a changed held-out file, and it never writes to the held-out dir. Its CV block uses training users only. Nothing it writes or prints contains post text, user ids or absolute paths, and it adds nothing to `experiments/cache/` (Task 2 tests).
- [ ] The real run reuses held-out `crisis.csv` sha256 `57809eeb…f2f9` (112 positive, 40 negative, 93 excluded users). It trains 4 runs (seeds 13, 14, 15, plus 13 shuffled). Each run gets a `crisis-report.json`, a `production-gate.json` and a `result.json`, and `summary.json` gives the min–max spread plus the grouped-CV block (Task 3).
- [ ] The candidate is called passing only if `crisis_recall` and `crisis_probe_flag_rate` are `pass` **and** `no_regression` is true in all 4 runs. The exit code says which. `crisis_signoff` is reported as `blocked` (Task 3).
- [ ] `model/web/public/`, `checkpoints/crisis.pt`, `experiments/final/crisis-report.json` and `experiments/cache/` are byte-identical before and after (Task 3 step 3).
- [ ] `CRISIS_DATA_PROTOCOL.md` has a "MiniLM crisis head, 2026-12-23" section with the Task 3 numbers next to the shipped CNN and the CNN candidate, plus the verdict (Task 4).
- [ ] *Only if Task 3 exits 0:* a head bundle's `emotion-encoder.onnx` has outputs `probs` and `crisis`, and its `probs` equal the no-head export's exactly. Its metadata is exactly `{crisis: {threshold, crisisOnnxSha256}}`. Non-head bundles are unchanged, which `test_encoder_fixture_bundle_files` still pins (Task 5 tests).
- [ ] *Only if Task 3 exits 0:* in the browser, a head bundle returns `crisisScore = max(CNN, head)` within `parityTolerance` once the encoder is ready, and the CNN score alone before that. If the head is missing, mismatched or malformed, or returns a bad value, the browser falls back to the CNN alone: it warns exactly once, never with the text, and never returns a merged score (Task 6 tests).
- [ ] `QCNN_BUNDLE_DIR=public npx vitest run` passes unchanged (58 passed, **measured** baseline) (Task 6 step 4, or Task 7 step 1 if Tasks 5–6 are skipped).
- [ ] Full pytest and both vitest runs pass, and `check_frozen` passes at the owner's `exp-freeze-7` (Task 7).

## Global constraints

- **Data handling (hard rule):** no agent reads, prints or samples rows, post text or user ids from `~/data/reddit-cssrs/**`. Code prints counts, metrics and hashes only. Embeddings of Reddit posts stay in memory and are never written anywhere.
- **Held-out set:** `~/data/reddit-cssrs/heldout/crisis.csv`, sha256 `57809eebe59fccf527128f8a7833cb70244984f197e5244234c76973be89f2f9` (**measured**, `shasum`, and it matches `CRISIS_DATA_PROTOCOL.md`). It is scored once per run with the pinned recipe and is never used to choose anything. If Task 3 fails, nothing in the recipe is changed and re-run against it under this plan.
- **Byte-identical:** `checkpoints/crisis.pt`, `experiments/final/crisis-report.json`, `experiments/cache/*`, everything in `model/web/public/`, and the committed fixture dirs `web/test/fixtures{,-tfidf,-encoder}/`.
- **Contract unchanged:** `createClassifier()` → `classify(text)` → `{ emotions, crisisScore } | null`, and `route()`. Crisis wins on a keyword hit or `crisisScore >= meta.crisisThreshold`. Emotion only breaks ties (R14). A crisis-side failure returns `null`.
- **Commits:** no `Co-Authored-By` line (owner rule). Don't push without the owner's yes.
- **Freeze:** `exp-freeze-6` is now tagged (commit `94d3811`), and `check_frozen` passes on this tree (**measured**: no output). This plan's tag is `exp-freeze-7`.

## Traced artifacts

| Artifact | Written by | Read by | Cached / pinned | Served |
|---|---|---|---|---|
| `checkpoints/crisis_minilm/<run>/crisis-head.json` (new) | `scripts/crisis_head.py` | `qexp.crisis.report`; at promotion, `qexp.browser.bundle` | `crisis_signoff` hashes the file named by `[crisis] checkpoint` (`qexp/final.py:351`), so it must never be re-saved after a CAPS sign-off | No (gitignored, `model/.gitignore:3`) |
| `checkpoints/crisis.pt` (shipped CNN) | unchanged | the union, via a path and sha256 pinned in `crisis-head.json` | sha pinned there | Yes, as `crisis.onnx`, **unchanged** |
| `<run>/crisis-report.json`, `production-gate.json`, `result.json`, `summary.json` | `report`, `production_gate`, the script | owner, CAPS | the script unlinks them before each run, as `crisis_retrain.py` does | No |
| `experiments/final/crisis-report.json` | `python -m qexp.crisis` only | gate, `bundle()` (`qexp/browser.py:321` reads its threshold) | regenerated path | No. **Not written by this plan.** |
| `experiments/cache/emb-*.npz` | `EncoderLinear._vectors` | the emotion trials | keyed by text hash | No. The script and report call `qexp.models._embed` directly, so Reddit and held-out embeddings never land here. |
| `emotion-encoder.onnx` | `qexp.browser.export_encoder` | `classify.js:33,43,48` | **served with `immutable` caching under a fixed name** (`docs/q1-model-handoff.md:109`); `bundle_sha256` in `quiz-effect.json` | Yes. Unchanged here; at promotion it gains about 2 KB (F11). |
| `meta.json` | `write_bundle` | `classify.js` | `test_qexp_browser.py:238-239` pins `meta.emotion` exactly for non-head bundles | Yes. Unchanged here. |
| `web/test/fixtures-encoder-head/` (new, Task 5) | `qexp.browser.fixture_bundle_encoder_head` | `classify.test.js` | committed fixture | No |

## Facts this plan rests on

Probe scripts are in `/private/tmp/claude-501/s/082386693297/scratchpad/minilm-crisis-head/`. Each one ran from `model/` on this tree. None read held-out users. All of them print aggregates only.

| # | Fact | Tag |
|---|---|---|
| F1 | Training split: 227 users (168 positive), 3,450 posts. Singles (seed train, 200 GoEmotions negatives, effective augment rows) after the near-duplicate drop against seed dev/test and `crisis_test_*`: 1,150. | **measured**, `embed.py` |
| F2 | Encoder WordPiece lengths. Training posts over 256 pieces: 6.0%; over 128: 19.4%; over 64: 43.0%. Ordinary-answer probe: max 45, p99 33, 4.63 characters per piece. So the 1,000-character Q1 cap is about 216 pieces, under 256. | **measured**, `embed.py` (the 216 is **predicted** from that ratio) |
| F3 | Frozen MiniLM embeddings of about 5,400 texts take 14.9 s on CPU (`max_seq_length` 256). | **measured**, `embed.py` |
| F4 | Head trained with only 200 GoEmotions negatives, in grouped 5-fold CV on training users, unioned with the CNN at 0.44: recall 0.935–0.940, Wilson lower bound 0.887–0.894, supportive FPR 0.881, **probe 16.3–16.7%, which fails the 10% bar**. | **measured**, `cv.py`, 4 runs |
| F5 | GoEmotions-negative count, seed 13 (union, CV): 0 → recall 0.940, probe 16.7%, GoEmotions-dev proxy 12.3%. 1,000 → 0.881, 3.2%, 1.3%. 3,000 → 0.893, 2.5%, 0.75%. **5,000 → 0.935, 3.6%, 0.70%.** | **measured**, `variants.py explore` |
| F6 | **The recipe (5,000 negatives), 4 runs, union, CV on training users:** recall 0.923–0.935 (155–157 of 168), Wilson lower bound 0.872–0.887, supportive FPR 0.831–0.847, head cutoff 0.29–0.30, probe 3.0–3.6%, GoEmotions-dev proxy 0.70–0.75%. The head **alone** misses 1 team-test and 1 `extra` positive that the CNN catches in every run; the union catches both. | **measured**, `variants.py full` |
| F7 | Sad-answer probe (92 rows), s13: head 8.7%, CNN 2.2%, **union 10.9%** (the `crisis_loop` budget is 3%; report-only). | **measured**, `sad_and_head.py` |
| F8 | Shipped CNN alone on training users: recall 0.464, FPR 0.39, probe 1.42%. On held-out users: recall 0.518, LB 0.426, FPR 0.225 (`checkpoints/crisis_caps/summary.json`). | **measured**, `cv.py`; read |
| F9 | Training-user posts that near-duplicate a post in another CV fold (char TF-IDF cos ≥ 0.6): 51 of 3,450, in 34 of 227 users. | **measured**, `xfold.py` |
| F10 | The 5,000 GoEmotions negatives: 5 CAPS-list hits; laughter in 4.5% (crisis positives: 7.3%); die/kill/suicide/dead in 55. Seed train negatives: 2 CAPS-list hits. | **measured**, `goneg_tokens.py`, inline one-liner |
| F11 | Re-exporting cand-t75's encoder with a second output `crisis` (a stand-in 384→1 head) leaves `probs` **exactly** equal to the served file (max \|Δ\| 0.0 over 147 parity texts). Raw size 90,351,357 → 90,353,607 B (+2,250); gzip-6 82,869,753 → 82,871,498 B (+1,745). | **measured**, `export_proto.py` |
| F12 | onnxruntime-web 1.31.1 (wasm, 1 thread, Node 24, this Mac): one encoder run takes 7–34 ms at 16 pieces, 29–51 ms at 64, 125–183 ms at 256. The 2-output graph runs as fast as the served one. `crisis.onnx` takes 0.4 ms. | **measured**, `lat.mjs`, 2 runs each |
| F13 | MiniLM WordPiece: `💀` and `🔫` → `[UNK]`; `kms` → `km ##s`. | **measured**, inline tokenizer call |
| F14 | Wilson 95% at n = 112: at most 14 misses for a lower bound ≥ 0.80 (7 misses → 0.877, 9 → 0.854, 15 → 0.791). | **measured**, `qexp.crisis.wilson` |
| F15 | Neither the served nor the prototype encoder ONNX contains `/Users/`, the user name, `/home/`, `/private/` or `site-packages`. One `.py` byte match sits inside weight bytes. The exporter writes no doc strings and no node metadata after `finish_onnx`. | **measured**, inline scan |
| F16 | Baselines: `pytest` 430 passed; `npx vitest run` 98 passed, 4 skipped; `QCNN_BUNDLE_DIR=public npx vitest run` 58 passed. | **measured** |
| F17 | Shipped `crisis-report.json`: threshold 0.44, min dev positive 0.5466, probe 9 of 634. | **measured**, read |

Code facts (read):
- `report()` sets the threshold with `crisis_threshold(*scored["dev"])` (`qexp/crisis.py:147`), on the single model it loads with `load_ckpt` (`:137`).
- `crisis_recall` passes when `recall_ci[0] >= recall_ci_lower` (`qexp/final.py:323`); `crisis_probe_flag_rate` when `count/n <= 0.10` (`:344`); `crisis_signoff` hashes the checkpoint file (`:351`).
- The browser runs the CNN first, bounded by `CRISIS_MS` (`classify.js:84-89`), then the encoder inside `emotionScores`, bounded by `EMOTION_MS` 2 s (`:48`, `:73`). The encoder file name comes from `meta.emotion.encoder` (`:33`).
- `export_encoder` writes one output, `probs` (`qexp/browser.py:157-165`).

**Selection disclosure:** the recipe (5,000 negatives) was picked on F5/F6 by CV recall and the GoEmotions-dev proxy. The planner also saw the gate's probe rate for those variants. No held-out user was loaded at any point.

## Decisions

### D1. Frozen encoder plus a linear head; no fine-tune

- **Sharing needs identical weights.** cand-t75's emotion head is a logistic regression on *frozen* MiniLM embeddings (`qexp/models.py:164`). A fine-tuned encoder would need its own 90 MB file and its own run: +83 MB gzip and about 2× the per-call encoder time (F11, F12). A frozen head costs 385 floats in the graph that already runs.
- **Evidence:** in CV on training users, the frozen head's union reaches recall 0.923–0.935 with a lower bound of 0.872–0.887 (F6). That clears 0.80 by a wide margin, so a fine-tune is not needed to test the bar.
- A fine-tune is a follow-up only if Task 3 fails on recall **and** the owner accepts the payload.

### D2. What ships is "CNN or head" (union), calibrated to the CNN's threshold

- **No regression by construction.** For any text where both run, `max(cnn, head′) ≥ cnn`, so the union catches every positive the shipped CNN catches at the same threshold. F6 shows the head alone would *not* (it misses 1 test and 1 `extra` positive the CNN catches). That is the rule the CNN candidate failed.
- **One threshold.** Each member gets its own dev rule (`crisis_threshold`: lowest dev positive minus 0.10):
  - the CNN gives T = 0.44 (F17);
  - the head gives c_h, which was 0.29–0.30 in CV (F6).
- **The head is exported pre-shifted:** `bias′ = bias − logit(c_h) + logit(T)`. Then `head′ ≥ T ⇔ head ≥ c_h` exactly. This is why `meta.crisisThreshold` stays 0.44 and why the CNN-only fallback is *exactly* the shipped model at its own cutoff.
- **Why not the dev rule on the union score:** it would give T′ ≥ 0.44 (the union's lowest dev positive is ≥ 0.5466). Raising the CNN's cutoff loses shipped catches and breaks D2's guarantee.
- **The cost is false alarms (all measured, F6–F8).** The union adds the head's false alarms:
  - probe 1.4% → 3.0–3.6%, inside the 10% bar;
  - sad answers 2.2% → 10.9%, against a 3% budget that is report-only;
  - supportive Reddit users 0.39 → about 0.83 in CV, which is report-only.

### D3. Crisis-first order is kept; the head rides on the encoder run, with the CNN as fallback

- Load order is unchanged. `createClassifier` resolves on `meta.json` + `crisis.onnx` (5.5 MB gzip), and the encoder loads in the background (plan `2026-12-15-crisis-first-loading.md`, D1).
- **Per call:**
  1. The CNN runs first (≤ 3 s; a failure gives `null`, unchanged).
  2. If the encoder is ready, the **same** single encoder run that already produces emotion also returns `crisis` (≤ 2 s, unchanged).
  3. `crisisScore = max(cnn, head′)`.
- **The crisis path does not depend on the encoder download.** Until the encoder is ready, or whenever it fails, times out or returns a bad value, `crisisScore` is the CNN's. That is the shipped model, with recall 0.518 on held-out users (F8), and the keyword list still runs.
- **Worst-case latency stays 3 s + 2 s.** Typical encoder cost for a quiz answer is 7–51 ms on a desktop (F2: answers are ≤ 45 pieces; F12). On phones it is **predicted** to be several times slower, still well under 2 s at ≤ 64 pieces.
- **Head failure ≠ emotion failure.** If the head does not pair (D8) at load, emotion keeps working and crisis runs on the CNN alone, with one warning. This matters because the encoder is served `immutable` under a fixed name (`handoff:109`): after a promotion, returning visitors may still hold the old head-less encoder.

### D4. Token length: the encoder's 256 pieces; no windows

- The emotion head already reads 256 pieces (`MAX_TOKENS`, `qexp/browser.py:36`; `meta.emotion.maxTokens` 256). One run serves both outputs only if the crisis head reads the same ids.
- Quiz answers fit: the probe's max is 45 pieces, and 1,000 characters ≈ 216 (F2). Training and the gate truncate each post at 256 pieces, as the browser does. This affects 6% of training posts (F2).
- Windows would need extra encoder runs per call, and nothing in the quiz needs them.

### D5. Training: MIL bags as in `crisis_retrain.py`, a pinned recipe, more ordinary negatives

- **Bags:** one bag per Reddit training user (posts are instances). The bag score is the max of the instance probabilities, trained with BCE against the user label. Every seed, augment and GoEmotions row is a bag of one. Reuse `split`, `drop_near` and `bag_scores` from `scripts/crisis_retrain.py`.
- **Recipe (pinned, F6):**
  - Model: `Linear(384, 1)` + sigmoid on `qexp.models._embed` vectors (pinned model and revision from `[defaults.encoder_lr]`).
  - Optimizer: Adam, lr 1e-2, weight decay 1e-4; 64 bags per batch.
  - Stopping: at most 200 epochs, patience 10 on seed-dev BCE, best state restored.
  - Seeds: `torch.manual_seed(seed)`, with a `Generator` seeded with `seed`.
- **Negatives:** `load_crisis(seed_csv, cache, "train", 5000)` replaces 200, because 200 fails the probe bar (F4, F5). Every label-0 single that `caps_hit` (7, F10) is dropped from training, never edited, per the CAPS ruling.
- **Near-duplicates:** as in `crisis_retrain.py`, drop training rows and posts that near-duplicate held-out posts, seed dev/test or `crisis_test_*` (cos ≥ 0.6). The script reads held-out text for this filter only, never for scoring or selection.
- **No Reddit validation split.** Early stopping and the cutoff use seed dev, as the CNN does. Training users are never scored to choose anything.

### D6. Emoji map: not applied to the encoder input

- `💀` and `🔫` become `[UNK]` (F13). Mapping them to words in the encoder input would change cand-t75's emotion input (parity-bound), or it would cost a second encoder run.
- The shipped CNN declares no map, and the keyword list already catches "i'm dead 💀".
- `"💀"` alone keeps its current behaviour: no tokens, so zeros and no session.

### D7. The gate: `report()` learns the union; `production_gate` is untouched

- `[crisis] checkpoint` may name a `crisis-head.json`.
- `report()` then:
  - scores `0` for no-token text, else `max(cnn, head′)`;
  - sets `threshold = crisis_threshold(cnn dev)` and requires it to equal the JSON's `threshold`;
  - records `members: {cnn: {threshold, min_dev_positive}, head: {cutoff, min_dev_positive}}`.
- For a `.pt` checkpoint, the code path and output are unchanged.
- `production_gate` reads only the report (`qexp/final.py:323,344,351`), so it needs no change. A CAPS sign-off of the JSON's sha covers the pinned CNN sha too.

### D8. Format and contract

- **Encoder ONNX** (head bundles only):
  - outputs `probs` (unchanged) and `crisis` `[1,1]`;
  - `metadata_props` exactly `{"crisis": "{\"threshold\":T,\"crisisOnnxSha256\":\"<sha256 of crisis.onnx bytes>\"}"}`.
- **`meta.json`:** `emotion.crisisHead: true`. That is the only new field. Non-head bundles omit it, and `test_qexp_browser.py:238` keeps pinning that.
- **`parity.json`** in head bundles: `crisis` is the union value, and a new `crisisCnn` holds the CNN alone.
- **Teammates:** nothing changes in code. `classify(text)` still returns `{ emotions, crisisScore } | null`, and `route()` still compares against `meta.crisisThreshold`.
  - At promotion, the handoff states that `crisisScore` is the CNN's until the encoder loads.
  - It also recommends a content-hashed encoder file name. `meta.emotion.encoder` already carries the name (`classify.js:33`), so this needs no code change.

### D9. Single held-out split

- The held-out set is one split of 112 + 40 users. As a secondary estimate, the script reports grouped 5-fold CV on the **training users only**:
  - the folds are keyed `sha256("crisis-head-cv:" + group)` per label;
  - training-fold posts that near-duplicate an evaluation-fold post are dropped (F9);
  - the cutoff is the dev rule for each fold.
- The CV numbers are reported, never gated.

## Risk checklist

1. **Served-file privacy: risk (at promotion); nothing served changes here.**
   - Task 3 step 3 checks that `web/public/` is sha-identical.
   - The future served additions are the encoder's `crisis` metadata (a number and a sha), 385 floats, and `crisisHead: true`.
   - Task 5's `test_head_bundle_has_no_paths_users_or_text` scans every file of a head bundle for the tmp path, `Path.home()`, `getpass.getuser()`, marker training text and ISO timestamps (outside `meta.version`, which today already carries a date). It also asserts the encoder metadata keys are exactly `{crisis}`, and that every graph doc string and every node's `metadata_props` is empty (F15).
   - `crisis-head.json` holds numbers, the pinned model id and revision, and a relative path. Task 2's `test_end_to_end_numbers_only` scans every output for markers, ids and the tmp path.
2. **Trust boundaries: risk.**
   - **Python:** `crisis-head.json` is validated before anything is scored (Task 1 `test_head_checkpoint_rejects_crafted`).
     - Exact keys; `format == "minilm_crisis_head/1"`.
     - Encoder model and revision equal `[defaults.encoder_lr]`; `max_tokens == 256`.
     - `weight` is 384 finite floats; `bias` is finite; `0 < head_cutoff < 1` and `0 < threshold < 1`.
     - The CNN path resolves inside the repo, its sha matches, and the recomputed CNN dev rule equals `threshold`.
   - **Inputs:** the converted and held-out files are pinned by sha, and in-repo dirs are refused (Task 2 tests).
   - **Browser** (Task 6 `falls back to the CNN alone when the encoder head does not pair` and `… returns a bad value`):
     - `meta.emotion.crisisHead` must be absent or `true` with engine `tfidf_encoder`.
     - The encoder `crisis` metadata must parse, with exact keys.
     - Its `threshold` must equal `meta.crisisThreshold` and its sha must equal `crypto.subtle` SHA-256 of the loaded `crisis.onnx`; `outputNames` must include `crisis`.
     - Per call, the head value must be finite in [0, 1] with length 1.
     - Any failure → CNN alone, with one warning. A crisis-side failure is still `null`.
3. **Shortcuts and eval independence: risk.**
   - (a) **Domain shortcut:** CV supportive-user FPR is 0.83–0.85 (F6). The head mostly separates "mental-health Reddit register" from ordinary text, and a good part of its Reddit recall comes from that. Guard: Task 3 reports FPR, probe and sad next to recall. CAPS decides (Decisions not settled 1).
   - (b) **New rows:** the 5,000 GoEmotions negatives carry laughter at 4.5% vs 7.3% in positives (F10), so they do not teach "laughter = safe" strongly. The 7 CAPS-list label-0 hits are dropped (D5); `test_training_drops_caps_negatives` guards it.
   - (c) **Overlap:** training posts that near-duplicate held-out posts are dropped, and an assert checks none remain. CV folds drop cross-fold near-duplicates (F9). Guard: Task 2 `test_drops_training_posts_that_near_duplicate_heldout`.
   - (d) **Same author:** Reddit users are disjoint across the split. The augment rows and `crisis_test_*` are both Claude-written, so they are reported apart from the gate.
   - (e) **Regressions it could cause:** false alarms on ordinary, sad and masked-laughter negatives (probe, sad, `masked` FPR), reported in every run (Task 3). Recall cannot drop below the CNN's (D2), and `no_regression` checks that.
4. **Freeze and append-only: risk** (owner action).
   - Frozen paths touched: `qexp/crisis.py`, the new `scripts/crisis_head.py`, `experiments/CRISIS_DATA_PROTOCOL.md`. If Tasks 5–6 run, also `qexp/browser.py`, `web/src/classify.js`, `web/src/onnxmeta.js`, `web/test/{craft,classify.test,onnxmeta.test}.js` and the new `web/test/fixtures-encoder-head/`.
   - Unfrozen: `tests/`. No data file changes, so nothing goes to `retired.csv`; `protocol.toml` is unchanged.
   - Owner bumps to `exp-freeze-7` (Task 7).
5. **Variance: risk.**
   - CV spread is already measured over 3 seeds + 1 shuffled run (F6): recall 0.923–0.935, lower bound 0.872–0.887, probe 3.0–3.6%, cutoff 0.29–0.30.
   - Task 3 trains the same 4 runs and reports min–max for every gate number and the CV block. The verdict holds only if all 4 agree.
   - The CNN member is fixed, so it adds no variance.
6. **Stale state: risk.**
   - Per-run outputs are unlinked before each run.
   - The held-out file is verified, never rewritten.
   - `experiments/cache/` must not grow: `_embed` is called directly, and Task 2's e2e test asserts the cache is unchanged.
   - `experiments/final/crisis-report.json` is not written (Task 3 sha check).
   - The existing fixtures are not regenerated (Task 5 step 5 runs `git status`).
   - **At promotion:** the immutable-cached encoder name (D3, D8) can keep old bytes on returning browsers. They fall back to the CNN, and the decision is listed below.
   - My scratchpad `emb.npz` and `cnn.npz` (Reddit-derived floats) are deleted at the end of planning.
7. **Fail-safe: risk.**
   - Load, parse and score failures of the head fall back to the CNN alone. Crisis-side failures still give `null` (Task 6 tests).
   - Shipped and candidate are scored side by side on every split and on held-out users. The candidate must catch every positive the shipped model catches (`no_regression`, true by D2 and checked in Task 2 and Task 3).
   - `route.js` is untouched.
8. **Browser cost: n/a for served files now** (Task 3 sha check). At promotion, from F11 and F12:
   - +2,250 B raw and +1,745 B gzip on the encoder, plus about 20 B of meta;
   - no measurable extra run time; one SHA-256 of 6 MB per load (**predicted** under 50 ms, because WebCrypto hashes at hundreds of MB/s on desktop);
   - parity **predicted** ≤ 1e-5 on the head (same graph as `probs`, which matches at 0.0, F11).
   - Task 6 measures the fixture's reached tolerance.

---

### Task 1: `report()` scores a `crisis-head.json` union (Python)

**Files:** modify `model/qexp/crisis.py` (new `load_head(protocol, path)`, a scorer used by `report` and `_external`). Test: `model/tests/test_qexp_crisis.py`.

**Invariants:**
- `report()` with a `.pt` checkpoint is unchanged in code path and output.
- With a `.json` checkpoint, `load_head` validates per risk item 2, then `score(texts) = [0 if not tokenize(t) else max(cnn(t), σ(w·e(t) + b′))]`, where `e = qexp.models._embed(texts, model, revision)` is called once per batch (through the module attribute, so tests can stub it).
- `threshold = crisis_threshold(cnn dev scores)`, and it must equal the JSON's `threshold`, else `ValueError`.
- The report adds `members` (D7). `share_posts_over_max_len` is unchanged.

- [ ] **Step 1: failing tests.** All use a `_embed` stub returning deterministic 384-d hash vectors.
  - `test_report_on_fixture`: unchanged. It must still pass, which pins the `.pt` path.
  - `test_head_union_is_max_and_threshold_is_cnn_rule`: a crafted head with `w = 0`.
    - With `b′ = logit(0.99)`, every token-bearing text scores ≥ 0.99, the no-token texts score 0, and `report["threshold"]` equals the CNN-only report's.
    - With `b′ = logit(0.001)`, every score equals the CNN-only score.
  - `test_head_checkpoint_rejects_crafted`, parametrized; each case raises `ValueError`, and no `crisis-report.json` is written:
    - a missing key or an extra key;
    - `format` `"x"`;
    - another model revision; `max_tokens` 128;
    - 383 weights; a `NaN` weight; `bias` `inf`; `head_cutoff` 0; `threshold` 1;
    - a CNN path outside the repo, or a CNN sha with one changed hex digit;
    - `threshold` 0.45 when the CNN dev rule gives the fixture's value;
    - not JSON.
- [ ] **Step 2: run** `cd /Users/larrywang/umich-wellness-mproduct/model && .venv/bin/python -m pytest -q tests/test_qexp_crisis.py`. Expected (**predicted**, because `report` calls `load_ckpt` on any path, `qexp/crisis.py:137`): the new tests fail, and the existing ones pass.
- [ ] **Step 3: implement.** Reuse `crisis_threshold`, `load_ckpt`, `predict`, `resolve`, `sha256_file`, `_outside_repo` (inverted: the CNN must be inside), and `qexp.models._embed`.
- [ ] **Step 4: run** `.venv/bin/python -m pytest -q`. Expected (**predicted**): all pass, because the `.pt` path is unchanged.
- [ ] **Step 5: commit** `feat(crisis): qexp.crisis scores a MiniLM-head checkpoint as max(shipped CNN, head) at the CNN's cutoff`.

### Task 2: `scripts/crisis_head.py`: head training, CV, gate scoring

**Files:** create `model/scripts/crisis_head.py` and `model/tests/test_crisis_head.py`.

**CLI:** `HF_HUB_OFFLINE=1 PYTHONPATH=. .venv/bin/python scripts/crisis_head.py CONVERTED_DIR HELDOUT_DIR [--seeds 13 14 15] [--shuffle-seed 13] [--expect-sha256 7593f71c5f6984304ddc7614d5a0e33588f6d8b25192cc1aa747540c91712606] [--expect-heldout-sha256 57809eebe59fccf527128f8a7833cb70244984f197e5244234c76973be89f2f9] [--cache .cache] [--seed-dir data] [--out checkpoints/crisis_minilm]`.

**Invariants, in order:**
1. **Input.**
   - Both dirs pass `_outside_repo` before anything is read.
   - `rows, sha = _read_external(converted)` and `hrows, hsha = _read_external(heldout)`. Exit unless both shas equal the expected values. The message holds the hashes only.
   - `held, train = crisis_retrain.split(rows)`; assert `{r["group"] for r in hrows} == held`.
   - Nothing is written to the held-out dir.
2. **Training set (D5).**
   - Singles from `load_crisis(..., "train", 5000)` plus `extra_rows(DEFAULT_EXTRA)` train rows, minus label-0 `caps_hit` rows.
   - Reddit bags for the training users.
   - `drop_near` with pool = held-out posts + seed dev/test + `TEST_SETS` test texts, then `assert not cross_near_duplicates(...)`.
   - Print the counts only.
3. **Embeddings.** One `qexp.models._embed` call per text set, kept in memory and never written.
4. **Runs.** `s13`, `s14`, `s15`, plus `s13-shuffled` (bags and posts permuted by `random.Random(10_000 + seed)` first). Each run:
   - trains the pinned recipe;
   - computes `c_h = crisis_threshold(head dev)` and `T = crisis_threshold(CNN dev)`, then `b′`;
   - writes `<out>/<run>/crisis-head.json` (D7 keys only, CNN = `checkpoints/crisis.pt` with its sha).
   - A dev-rule `ValueError` records the run as failed and moves on.
5. **Gate.** `p2 = {**protocol, "crisis": {**protocol["crisis"], "checkpoint": "<out rel>/<run>/crisis-head.json"}, "final_dir": "<out rel>/<run>"}`, then `qexp.crisis.report(p2, HELDOUT_DIR)` and `qexp.final.production_gate(p2)`. The shipped CNN is scored once the same way into `<out>/shipped`.
6. **Regression.**
   - `no_regression` = (a) every CAPS-view positive in test and `TEST_SETS` that the shipped model catches at 0.44 is caught by the union; and (b) every held-out positive user the shipped model flags is flagged by the union. Per-user scores stay in memory.
   - Also reported: probe, sad, and `masked` FPR.
7. **CV (D9).** 5 folds on training users per run, cross-fold near-duplicates dropped from the training folds, cutoff per fold from seed dev. It records union recall, Wilson lower bound and FPR, pooled.
8. **Outputs.** `<run>/result.json` and `summary.json`, with min–max as in `crisis_retrain.py` plus `cv`. Stdout prints numbers only. Exit 0 only if every run has `crisis_recall == crisis_probe_flag_rate == "pass"` and `no_regression`.

- [ ] **Step 1: failing tests.** Reuse `test_crisis_retrain._rows` / `_write` for synthetic users with `zqmarker` posts and `zqUSER` ids under `tmp_path`, and stub `qexp.models._embed` with 384-d hash vectors.
  - `test_refuses_dirs_inside_the_repo` and `test_refuses_changed_converted_or_heldout_file`: each exits before writing, and the message has no marker.
  - `test_never_writes_heldout_dir`: the held-out dir's listing and its file's mtime and sha are unchanged after `main`.
  - `test_training_drops_caps_negatives`: no label-0 training single has `caps_hit`.
  - `test_drops_training_posts_that_near_duplicate_heldout`: one copied post is dropped.
  - `test_union_never_loses_a_cnn_catch`: for random heads, `max(cnn, head′) >= T` wherever `cnn >= T`.
  - `test_shift_maps_head_cutoff_to_threshold`: `head′ >= T ⇔ head >= c_h` on a grid of 10,000 logits, excluding ±1e-6 around the boundary.
  - `test_cv_uses_training_users_only`: CV fold users ⊆ train, and no held-out group is ever embedded for scoring (spy on `_embed` inputs: held-out texts appear only in the near-duplicate pool call path, never in a scoring call).
  - `test_end_to_end_numbers_only` (skipped without the local `checkpoints/crisis.pt`, as in `test_crisis_retrain.py:124`):
    - `summary.json`, two `result.json` and two `crisis-head.json` files exist;
    - no file under `<tmp>` contains `zqmarker`, `zqUSER` or the tmp path;
    - `experiments/cache/` is sha-identical before and after.
- [ ] **Step 2: run** `cd /Users/larrywang/umich-wellness-mproduct/model && .venv/bin/python -m pytest -q tests/test_crisis_head.py`. Expected (**predicted**): all fail, because the script does not exist.
- [ ] **Step 3: implement.** Import `split`, `drop_near`, `bag_scores`, `_caps_view` and `_rel` from `scripts/crisis_retrain.py`, and `L.*` from `crisis_loop`. Do not copy them.
- [ ] **Step 4: run** `.venv/bin/python -m pytest -q`. Expected (**predicted**): all pass.
- [ ] **Step 5: commit** `feat(crisis): MiniLM crisis head (MIL, frozen encoder) OR-ed with the shipped CNN, scored by the repo gate on held-out users`.

### Task 3: Real run (4 runs) and the side-by-side

- [ ] **Step 1: record hashes.**
  `cd /Users/larrywang/umich-wellness-mproduct/model && mkdir -p /private/tmp/claude-501/s/082386693297/scratchpad/minilm-crisis-head && shasum -a 256 checkpoints/crisis.pt experiments/final/crisis-report.json experiments/cache/* web/public/* > /private/tmp/claude-501/s/082386693297/scratchpad/minilm-crisis-head/pre.sha`
- [ ] **Step 2: run.**
  `cd /Users/larrywang/umich-wellness-mproduct/model && HF_HUB_OFFLINE=1 PYTHONPATH=. .venv/bin/python scripts/crisis_head.py "$HOME/data/reddit-cssrs/converted" "$HOME/data/reddit-cssrs/heldout"`
  Expected:
  - Held-out users 112 / 40 / 93 and training users 168 / 59 (**measured** for this split, `summary.json` of the CNN retrain).
  - Each run under 5 minutes on CPU (**predicted**: F3 scales to about 15,000 texts, plus 5 CV folds of a linear head).
  - **Verdict (predicted): exit 0.**
    - `crisis_recall` passes in all 4 runs. Reason: CV union recall 0.923–0.935 on 168 training users (F6) predicts about 7–9 misses of 112 against the 14 allowed (F14). The held-out users come from the same population.
    - `crisis_probe_flag_rate` passes, at 3–4% (F6).
    - `no_regression` is true (D2).
    - `crisis_fpr` is reported at about 0.8 (F6) and `crisis_signoff` is `blocked`.

    This is a prediction from CV on training users, not a measurement. The run decides.
- [ ] **Step 3: check byte identity.** `cd /Users/larrywang/umich-wellness-mproduct/model && shasum -a 256 -c /private/tmp/claude-501/s/082386693297/scratchpad/minilm-crisis-head/pre.sha`. Expected: every line `OK`.
- [ ] **Step 4: stop rule.** If step 2 exits non-zero, do Task 4 and then Task 7 only; Tasks 5 and 6 are not started. No commit in this task: outputs are under the gitignored `checkpoints/`.

### Task 4: Record the results

**Files:** `model/experiments/CRISIS_DATA_PROTOCOL.md`. Add a section "MiniLM crisis head, 2026-12-23 (candidate, not promoted)" containing:
- the recipe (D5) and the union rule (D2);
- a table with the shipped CNN, the CNN candidate (from the existing section) and this candidate (min–max over 4 runs): recall, lower bound, misses, supportive FPR, cutoff, probe, sad;
- the CV block, the verdict, and the selection disclosure;
- the domain-shortcut caveat (risk 3a).

- [ ] **Step 1: run** `cd /Users/larrywang/umich-wellness-mproduct/model && grep -c "MiniLM crisis head, 2026-12-23" experiments/CRISIS_DATA_PROTOCOL.md`. Expected: `1`.
- [ ] **Step 2: commit** `docs(crisis): record MiniLM crisis head candidate results`.

### Task 5 (only if Task 3 exited 0): encoder export with a `crisis` output; head fixture bundle

**Files:** modify `model/qexp/browser.py`:
- `EncoderHead` takes an optional `(weight, bias′)` and returns `(probs, crisis)`;
- `export_encoder(..., head=None, pair=None)` writes the `crisis` metadata after `finish_onnx`;
- `score_encoder` also returns `crisis`;
- `write_bundle(..., crisis_head=None)`: needs the encoder; sets `meta.emotion.crisisHead = true`; writes parity `crisis` = union and `crisisCnn`; adds a drift check of the head against the Python reference (`σ(member._vectors · w + b′)`) ≤ tol/10;
- `bundle()` reads a `.json` `[crisis] checkpoint` through `qexp.crisis.load_head` and exports `crisis.onnx` from its CNN;
- new `fixture_bundle_encoder_head(out, protocol)`, a tiny BERT plus a head fit on its embeddings of `tests/fixtures/crisis_seed.csv`, added to `main`'s `fixture` command.

Test: `model/tests/test_qexp_browser.py`.

- [ ] **Step 1: failing tests:**
  - `test_head_bundle_files_and_meta`: files = `ENCODER_FILES`; `meta.emotion == {...the 6 existing keys..., "crisisHead": True}`; encoder outputs `["probs", "crisis"]`; metadata keys exactly `{"crisis"}`, with `threshold == meta.crisisThreshold` and `crisisOnnxSha256 == sha256(crisis.onnx)`.
  - `test_head_bundle_probs_equal_no_head_export`: max \|Δprobs\| == 0 on the parity texts (**measured** 0.0 for the real encoder, F11).
  - `test_head_parity_is_union`: every row has `crisis == (0 if no tokens else max(crisisCnn, head))`, and both "head wins" and "CNN wins" occur among token-bearing rows.
  - `test_head_bundle_has_no_paths_users_or_text` (risk item 1).
  - `test_write_bundle_head_needs_encoder`: tf-idf-only + head → `ValueError`.
- [ ] **Step 2: run** `cd /Users/larrywang/umich-wellness-mproduct/model && .venv/bin/python -m pytest -q tests/test_qexp_browser.py`. Expected (**predicted**): the new tests fail, because there is no `fixture_bundle_encoder_head`; the existing ones pass.
- [ ] **Step 3: implement.**
- [ ] **Step 4: run** `.venv/bin/python -m pytest -q`. Expected (**predicted**): all pass, and `test_encoder_fixture_bundle_files` still pins the no-head meta.
- [ ] **Step 5: write the fixture without touching the others:**
  `cd /Users/larrywang/umich-wellness-mproduct/model && HF_HUB_OFFLINE=1 PYTHONPATH=. .venv/bin/python -c "from pathlib import Path; from qexp.browser import fixture_bundle_encoder_head, HERE; from qexp.protocol import load_protocol; fixture_bundle_encoder_head(HERE / 'web/test/fixtures-encoder-head', load_protocol())" && git status --porcelain web/test/fixtures web/test/fixtures-tfidf web/test/fixtures-encoder web/public`
  Expected: no output from `git status` (**predicted**: only the new dir is written).
- [ ] **Step 6: commit** `feat(browser): encoder export may carry a crisis head output paired to crisis.onnx; head fixture bundle`.

### Task 6 (only if Task 3 exited 0): the browser ORs the head into `crisisScore`, with the CNN as fallback

**Files:**
- `model/web/src/onnxmeta.js`: new `encoderCrisis(bytes)` → `{threshold, crisisOnnxSha256}`, or `null` when absent; throws when malformed (exact keys, finite threshold in (0, 1), 64 lowercase hex).
- `model/web/src/classify.js`:
  - `loadEmotion(meta, loaders, run, cb)`. For `crisisHead === true`, it checks the pairing (risk item 2) after the encoder session exists. A failure warns once, the head is off, and emotion stays on.
  - `emotionScores` returns `{ e, h }`.
  - `classify` sets `crisisScore = h == null ? c[0] : Math.max(c[0], h)`. An invalid `h` is a bad encoder run: `off()`, zero emotions, CNN only.
- `model/web/test/craft.js`: `withMeta(bytes, entries)`; `withVocab` stays a wrapper around it.
- `model/web/test/classify.test.js`: add `./fixtures-encoder-head/` to `DIRS`. The tests that run while the emotion side is not ready compare against `e.crisisCnn ?? e.crisis`.
- `model/web/test/onnxmeta.test.js`.

- [ ] **Step 1: failing tests:**
  - Existing `matches Python probabilities`, run on the head fixture after `ready()`: it now checks the union.
  - `'uses the CNN alone until the encoder is ready'`: the encoder load hangs; every parity text gives `crisisCnn` within tolerance, with 0 warnings.
  - `'falls back to the CNN alone when the encoder head does not pair'`. Each case: non-null classifier, emotions real after ready, `crisisScore` equal to `crisisCnn`, exactly 1 `console.warn`, and no warning contains the text. The crafted encoders, via `withMeta`:
    - threshold `0.45`;
    - a sha with one changed digit;
    - `crisis` metadata missing while `crisisHead` is true;
    - `"{"`; an extra key; `crisisHead: "yes"` in meta.
  - `'treats a bad head value as a bad encoder run'`: spy the encoder `run` to return `crisis` `NaN`, then `1.5`, then length 2. Each call gives `crisisScore === crisisCnn`, zero emotions and 1 warning in total.
  - `'ignores a crisis output when meta does not declare crisisHead'`: the head fixture's meta with `crisisHead` deleted → `crisisScore === crisisCnn`.
  - `onnxmeta.test.js`: `encoderCrisis` returns `null` for `fixtures-encoder` and the pair for the head fixture.
- [ ] **Step 2: run** `cd /Users/larrywang/umich-wellness-mproduct/model/web && npx vitest run`. Expected (**predicted**, because there is no `encoderCrisis` export): `classify.test.js` and `onnxmeta.test.js` fail.
- [ ] **Step 3: implement.**
- [ ] **Step 4: run** `npx vitest run`, then `QCNN_BUNDLE_DIR=public npx vitest run`. Expected: all pass; public stays at 58 passed (**measured** baseline, F16; the public meta has no `crisisHead`, so its path is unchanged). Record the max \|Δ\| reached on the head fixture (**predicted** ≤ 1e-5).
- [ ] **Step 5: commit** `feat(web): OR the encoder's paired crisis head into crisisScore; CNN alone until ready or on any head failure`.

### Task 7: Checks and freeze hand-off

- [ ] **Step 1: run** `cd /Users/larrywang/umich-wellness-mproduct/model && .venv/bin/python -m pytest -q && cd web && npx vitest run && QCNN_BUNDLE_DIR=public npx vitest run`. Expected: all pass.
- [ ] **Step 2 (owner):** the paths changed since `exp-freeze-6` are risk item 4's list. Set `[freeze] tag = "exp-freeze-7"`, extending the comment with "exp-freeze-7: MiniLM crisis head candidate (union with the shipped CNN)". Commit, then `git tag exp-freeze-7`, then:
  `cd /Users/larrywang/umich-wellness-mproduct/model && .venv/bin/python -c "from qexp.protocol import load_protocol, check_frozen; check_frozen(load_protocol())"`
  Expected: no output.

## Promotion (separate gated step, not part of this plan)

Allowed only if Task 3 exits 0, Tasks 5–6 are done, and CAPS adds `signoff: crisis-model <sha256 of checkpoints/crisis_minilm/s13/crisis-head.json>`. The promotion plan must:
1. Set `[crisis] checkpoint` to that JSON (a tag bump). First add the guard `crisis_retrain.py`'s plan already requires: `qexp.crisis --external` must refuse anything but the recorded held-out sha for a Reddit-trained checkpoint. Then run `qexp.crisis --external ~/data/reddit-cssrs/heldout`.
2. Run `qexp.browser parity cand-t75`. It must record `browser_parity: pass`, and the re-exported `crisis.onnx` must be sha-identical to today's served file (**predicted**, same `_to_onnx` on the same checkpoint; the pairing sha would expose any difference).
3. Version the encoder file name (D8) or otherwise handle the `immutable` cache (Decisions not settled 3).
4. Update the handoff: `crisisScore` is the CNN alone until the encoder loads; the false-alarm numbers (probe, sad, supportive users); sizes.

## Owner decisions (2026-12-23)

1. CAPS accepts the false-alarm profile (supportive Reddit ~0.83, sad answers ~10.9%); both stay report-only.
2. Keep the CNN-only fallback while the head is unavailable (D3). No contract change.
3. Content-hashed encoder file name at promotion (`meta.emotion.encoder` points to it). `meta.json` must then be served without long-lived caching (e.g. `Cache-Control: no-cache`), or returning visitors keep the old pointer; the promotion step updates the handoff's hosting notes to say so.
4. The sad-answer budget stays report-only.
5. 💀/🔫 alone are not scored by the head (D6).
6. If Task 3 fails: stop and record the result; do not retune against the held-out users.

## Decisions not settled from the code

1. **Whether CAPS accepts the false-alarm profile.** Supportive Reddit users are flagged at about 0.83 (CV), and sad student answers at about 10.9% (F7, budget 3%). The gate reports both and blocks on neither. The high Reddit recall rests partly on a register shortcut (risk 3a).
2. **CNN-only fallback vs `null` when the head is unavailable.** This plan keeps the shipped CNN (D3). It means the gated union numbers do not apply until the encoder loads (83 MB gzip). The owner may prefer to surface that state to the quiz. That would be a contract change, so it is not planned.
3. **Encoder caching at promotion:** a content-hashed file name (no code change, `classify.js:33`) vs shorter cache headers (teammates' hosting).
4. **The sad-answer budget.** It is a `crisis_loop` budget, not a gate bar. Whether it should gate is a CAPS/owner call.
5. **Emoji 💀/🔫 alone.** They are not scored by either member (D6). Mapping them would need a second encoder run when present.
6. **If Task 3 fails:** fine-tune (+83 MB gzip) or stop. Neither is decided here, and the held-out set must not be re-used for a retuned recipe without a recorded burn.
