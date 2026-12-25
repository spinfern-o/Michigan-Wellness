**Status:** implemented

# CAPS-approved crisis retrain: a candidate CNN scored on held-out Reddit C-SSRS users

> **For agentic workers:** in this repo, model work runs model-planner → model-integrator → model-security → model-guardrail (`docs/model-agents.md`). This plan replaces the planner step. Steps use `- [ ]` checkboxes.

**Goal:** Train a CANDIDATE crisis CNN on CAPS-approved data (training-split Reddit C-SSRS users, plus the existing crisis rows with CAPS's joking-slang relabel, with the CAPS slang words forced into its vocabulary and 💀/🔫 mapped to words for the crisis model only). Score it with the repo's production gate on held-out Reddit users only, across 3 seeds plus a shuffled run. Do **not** promote it.

**Task type:** crisis retrain/data. It also includes a small format change (the emoji map travels inside the checkpoint and the ONNX file) and the browser code that reads that map. No served file changes.

**Not in scope:** promotion (a separate gated step, described at the end), 64-token windowing, spelling tricks (they stay with the keyword list), recovering the 28 unparseable C-SSRS users, and new emoji training rows.

> **Edit (2026-12-22, CAPS gate decisions):** the target is now `crisis_recall` lower bound ≥ **0.80** (was 0.95) and `crisis_probe_flag_rate` ≤ **0.10** (new). Supportive-user FPR is report-only: `crisis_fpr` has status `report` and is no longer part of the verdict. One acceptance criterion changed, only in its target (the verdict line: `crisis_fpr` → `crisis_probe_flag_rate`); Task 4 step 9, the verdict list under "Sign-off parsing" and the F6/F15 notes are updated to match. No other criterion was reworded.

## Acceptance criteria

- [x] `Vocab(tokens, {"💀": "skull", "🔫": "gun"})` maps both emoji to words before tokenizing. A `Vocab` without a map tokenizes exactly as before. The map round-trips through `save_ckpt`/`load_ckpt` and through `finish_onnx`/`onnx_vocab`. A legacy checkpoint loads with no map (Task 1 tests).
- [x] `onnx_vocab` rejects every malformed emoji map in the Task 1 list (Task 1 test).
- [x] In the browser, a `crisis.onnx` that declares an emoji map changes the crisis score of `💀` texts and nothing else: emotions of `"💀"` are all 0 and no emotion session runs. Without the map, `"💀"` still returns zeros and runs no session (Task 2 tests).
- [x] A malformed emoji map in `crisis.onnx` makes `createClassifier` resolve `null` with exactly one warning that contains no text (Task 2 test).
- [x] `QCNN_BUNDLE_DIR=public npx vitest run` passes unchanged. The served bundle declares no map (Task 2, step 4).
- [x] `data/augment/retired.csv` gains exactly the label-0 augment rows that hit the CAPS list (53, measured). They are re-appended with label 1 in the new `crisis_caps_relabel.csv`. No existing augment line is edited, and `test_augment_csvs_only_grow_since_freeze_tag` passes (Task 3).
- [x] Across the effective training rows (after retirement, with the relabel and laughter files), laughter tokens differ by at most 5 between label 0 and label 1 (Task 3 test).
- [x] `scripts/crisis_retrain.py` refuses a converted or held-out dir inside the repo, and refuses a converted file whose sha256 differs from the pinned value. Its split is deterministic and stratified, and no user is on both sides. It drops every training row or post that near-duplicates a held-out post. The vocabulary holds no token that appears only in Reddit text. Nothing it writes contains row text, user ids or absolute paths (Task 4 tests).
- [x] The real run writes held-out `crisis.csv` with 112 positive, 40 negative and 93 excluded users. It trains 4 runs (seeds 13, 14 and 15, plus seed 13 with shuffled rows). Each run gets a `crisis-report.json` and `production-gate.json` scored by `qexp.crisis.report` and `qexp.final.production_gate`, plus a `summary.json` with the min–max spread (Task 5).
- [x] The candidate is called passing only if `crisis_recall` and `crisis_probe_flag_rate` are `pass` **and** `no_regression` is true in all 4 runs. The script's exit code says which. `crisis_signoff` is reported as `blocked` for every run, never raised (Task 4 end-to-end test, Task 5).
- [x] `checkpoints/crisis_caps/s13/crisis.onnx` exists with the vocab and emoji map embedded. Its onnxruntime scores match torch within `parity_tolerance / 10` on `PARITY_TEXTS` plus the emoji cases. `model/web/public/` and `checkpoints/crisis.pt` are byte-identical to before, and so is `experiments/final/crisis-report.json`, apart from what the in-flight sign-off work writes (Task 5).
- [x] `CRISIS_DATA_PROTOCOL.md` and the `protocol.toml` comment state that the training split of reddit-cssrs users may be used for training under CAPS approval and the held-out users never may. The results table is recorded (Task 6).
- [ ] Full pytest passes, both vitest runs pass, and `check_frozen` passes at the owner's new tag (Task 6).

## Global constraints

- **Do this first:** the in-flight CAPS sign-off change (`accepted_external = ["reddit-cssrs"]`, `accept: reddit-cssrs`, the `signoff: crisis-model <sha>` rule in `qexp/final.py`) is committed. Today it is in the working tree: `qexp/final.py production_gate`, lines 199–231.
- **Data handling (hard rule):** no agent reads, prints or samples rows of `~/data/reddit-cssrs/**`. Code prints counts, metrics and hashes only. The held-out file goes to `~/data/reddit-cssrs/heldout/` (mode 600), never into the repo. The in-repo augment rows may be read; they are Claude-written.
- **Byte-identical:** `checkpoints/crisis.pt`, `experiments/final/crisis-report.json` (the shipped 0.44 report), and everything in `model/web/public/`. The candidate lives in `checkpoints/crisis_caps/`, which is gitignored (`model/.gitignore:3`).
- **Contract unchanged:** `createClassifier()` → `classify(text)` → `{ emotions, crisisScore }`, and `route()`. Crisis always wins. Any model failure returns `null`.
- **Commits:** no `Co-Authored-By` line (owner rule). Don't push without the owner's yes.

- **Sign-off parsing (in flight, planned against; not yet in the tree when this plan was written):** the implementation agent is tightening `qexp/final.py` so that every non-blank line of `caps-signoff.md` must be a `#` comment, `accept: <slug>` or `signoff: crisis-model <64 hex>`, and `crisis_signoff` passes only if the report's `checkpoint_sha256` also equals the sha256 of the checkpoint file on disk. What this plan relies on:
  - The plan never writes `caps-signoff.md`. Each candidate run's `production_gate(p2)` reads the real file. A malformed line there blocks or fails every run the same way, so Task 5 records `crisis_signoff` as reported, not as part of the verdict (the verdict is `crisis_recall`, `crisis_probe_flag_rate` and `no_regression` only).
  - `p2` overrides `crisis.checkpoint` with the candidate path. The on-disk check must therefore hash `checkpoints/crisis_caps/<run>/crisis.pt`, the same file `report(p2)` hashed, and `crisis_signoff` is `blocked` (no CAPS line for that sha). Task 4's end-to-end test asserts `crisis_signoff.status == "blocked"`, not an exception. If the tightened code resolves the checkpoint from anything other than `protocol["crisis"]["checkpoint"]`, Task 4 must pass that path the same way; check this when the change lands.
  - At promotion, CAPS adds exactly `signoff: crisis-model <sha256 of checkpoints/crisis_caps/s13/crisis.pt>` (64 lowercase hex). The checkpoint must not be re-saved after that, or the on-disk check fails.

## Facts this plan rests on

Scripts are in `<scratchpad>/retrain-plan/`. Each was run from `model/` with `PYTHONPATH=.`.

| # | Fact | Tag |
|---|---|---|
| F1 | Converted file sha256 `7593f71c…12606` (matches `CRISIS_DATA_PROTOCOL.md`). 6,745 posts, 472 users: 280 label 1, 99 label 0, 93 exclude. | **measured**, `probe_cssrs.py` |
| F2 | Posts per user, median / p90 / max: label 1 8 / 36 / 133, label 0 5 / 30 / 116. Users with exactly 1 post: 30 positive, 17 negative. | **measured**, `probe_cssrs.py` |
| F3 | Share of posts over 64 tokens: label 1 0.360, label 0 0.353, exclude 0.419. Over 128 tokens: 0.157 / 0.145 / 0.182. Mean 64-token windows per post: 1.73 / 1.65 / 1.90. | **measured**, `probe_cssrs.py` |
| F4 | **Label noise.** A post containing an explicit crisis phrase (suicide, suicidal, kill myself, want to die, overdose, …; list in the script): 12.4% of positive-user posts, 9.3% of negative-user posts. Users with any such post: 72.1% positive, 50.5% negative. Counting only the first 64 tokens: 60.7% and 42.4%. | **measured**, `probe_cssrs.py` |
| F5 | **CAPS list** (the handoff table, `docs/q1-model-handoff.md:73-74`), users with any hit: positive 105/280, negative 9/99, exclude 13/93. In the recommended split, held-out negatives: 2/40 with a hit anywhere, **0/40 within the first 64 tokens**. Training negatives: 7/59, and 5 within the first 64 tokens. | **measured**, `probe_cssrs.py`, `caps_heldout.py` |
| F6 | Wilson 95% lower bound ≥ 0.95 needs n ≥ 73 with 0 misses, n ≥ 110 for 1 miss, n ≥ 142 for 2 misses. **This corrects the brief:** 140 held-out positives allow 1 miss, not 0. | **measured**, `split_table.py` (uses `qexp.crisis.wilson`) **At the 0.80 bar (2026-12-22): n ≥ 16 with 0 misses.** |
| F7 | Held-out posts that near-duplicate a training-user post (char TF-IDF cosine ≥ 0.6, `qexp.audit.cross_near_duplicates`) at the recommended split: 39 posts in 22 of 152 held-out users, 6 of them exact matches. | **measured**, `overlap.py` |
| F8 | Label-0 augment rows that hit the CAPS list (unretired): `crisis_slang.csv` 46, `crisis_umich.csv` 7, so 53 to relabel. Label-0 hits in test files: seed dev 1, seed test 1, extra 1, slang 12, masked 1. Ordinary-answer probe (634 rows): **0 hits**. | **measured**, `probe_repo.py`, `relabel_sim.py` |
| F9 | After the relabel, effective laughter rows (the test's `LAUGH` set) are 12 at label 0 and 39 at label 1, up from about balanced. Adding 22 or more laughter-only negatives restores \|diff\| ≤ 5. | **measured**, `relabel_sim.py` |
| F10 | Shipped vocab: 13,582 tokens, missing 13 of the 15 forced tokens (`skull` and `gun` are present). The recipe vocab with augment (`checkpoints/crisis_slang/vocab.json`): 13,648. Using Reddit training text would add 724 new tokens with count ≥ 2 (at a 0.5 split). | **measured**, `probe_repo.py`, `misc_probe.py`, `split_table.py` |
| F11 | Rows containing 💀 or 🔫: 2 in `crisis_slang.csv` (training), 4 in `crisis_test_masked.csv`, 0 elsewhere. | **measured**, `misc_probe.py` |
| F12 | Quiz length: 5.12 characters per token in the U-M answers, so the 1,000-character Q1 cap is about 195 tokens. The longest probe answer is 33 tokens; 0 of 634 are over 64. | **measured**, `misc_probe.py` |
| F13 | Served `crisis.onnx`: 6,050,310 B raw, 5,508,975 B gzip. Metadata keys `['vocab']` only, so it declares no emoji map. | **measured**, `misc_probe.py` |
| F14 | Max-pooled MIL on qcnn's `TextCNN` with `scatter_reduce(amax)`: 3 epochs over 6,014 instances take 15.2 s on CPU. The gradient reaches only the arg-max instance of a bag. | **measured**, `mil_proto.py` (synthetic) |
| F15 | Gate conditions: `crisis_recall` passes when `recall_ci[0] >= recall_ci_lower` (0.95), and `crisis_fpr` when the point `fpr <= max_fpr` (0.05), on `external.accepted.group` when `accepted_external` is non-empty. **Superseded 2026-12-22:** `recall_ci_lower` = 0.80, `crisis_fpr` report-only, `crisis_probe_flag_rate` ≤ 0.10 gates. | read: `qexp/final.py` lines 201–215 (split), 216, 224, 225 (working tree) |
| F16 | `qexp.crisis.report` takes its cutoff from the seed dev split (`crisis_threshold`: lowest dev positive minus 0.10, `qcnn/train.py:25-40`; raises if no cutoff from 0.01 to 0.99 catches every dev positive). It writes `<final_dir>/crisis-report.json` with `"checkpoint": c["checkpoint"]` as given. A user's score is the max over their posts. | read: `qexp/crisis.py:97,138,145,152` |
| F17 | `crisis_loop.extra_rows` drops retired rows by `(file name, text)` (`scripts/crisis_loop.py:49-55`). A relabelled row re-appended to the **same** file would be dropped too, so it must go to a new file. | read |
| F18 | The no-token rule uses the plain tokenizer in `classify.js:78-79`, `qcnn/export.py:26` and `qexp/browser.py:233`. The emotion CNN engine gets the crisis `ids` (`classify.js:86`). | read |
| F19 | `tests/test_qexp_browser.py:71` pins the committed fixture's `parity.json` length to `PARITY_TEXTS + ANALYZER_CASES`, so changing `PARITY_TEXTS` would make the fixtures stale. | read |

## Decisions

### D1. Train/held-out split: hold out 40% of users per label

Each user is keyed by `sha256("reddit-cssrs-split:13:" + group)`. Within each label (0, 1), users are sorted by that key and the first `round(0.40 · n)` are held out. Excluded (Indicator) users always go to the held-out file, where they are reported but never counted, and never into training. The split uses one fixed salt for every training seed, so all runs are scored on the same users.

| Held-out fraction | Held-out positives | Misses allowed | Held-out negatives | FPs allowed (fpr ≤ 0.05) | Training positives / negatives |
|---|---|---|---|---|---|
| 0.26 | 73 | 0 | 26 | 1 | 207 / 73 |
| 0.30 | 84 | 0 | 30 | 1 | 196 / 69 |
| **0.40** | **112** | **1** | **40** | **2** | **168 / 59** |
| 0.50 | 140 | 1 | 50 | 2 | 140 / 49 |
| 0.60 | 168 | 2 | 59 | 2 | 112 / 40 |
| 0.75 | 210 | 4 | 74 | 3 | 70 / 25 |

**measured**, `split_table.py`: the real per-label counts under this hash.

**Recommendation: 0.40.** It allows the same 1 miss and 2 false positives as 0.50, but trains on 28 more positive and 10 more negative users.
- 112 is just over the 110 that 1 miss needs (F6).
- The cost is a noisier FPR on 40 negatives: 2/40 = 0.05 passes, 3/40 fails.

### D2. Label noise: max-pooled multiple-instance learning, one bag per user

- **Per post with the user's label is ruled out** (F4). Positive-user posts carry an explicit crisis phrase only 12.4% of the time, against 9.3% for supportive users. Most "1" labels would sit on non-crisis posts, and the model would learn the subreddit's style.
- **Concatenating a user's posts is ruled out** (F2, F3). Median 8 posts at about 43 tokens each, so the first 64 tokens would mostly be the first post.
- **Max-pooled MIL** gives each user a bag, with each post an instance (its first 64 tokens). The bag score is the max of the post probabilities, trained with BCE against the user label.
  - This is exactly the gate's unit: a user is flagged if any post scores at or above the cutoff (F16).
  - A negative bag pushes **every** post down, which is what per-user FPR needs. A positive bag only pushes its strongest post up, so a crisis user's non-crisis posts are not mislabelled.
  - Every non-Reddit row (seed, augment, GoEmotions negatives) is a bag of one, so a single loop trains on all of it.
  - Gradient behaviour and speed: F14.
- Early stopping uses BCE on the seed dev rows, as `qcnn.train` does for crisis. The cutoff is the repo's dev rule (F16). Neither looks at Reddit held-out users.

### D3. Truncation: score the first 64 tokens of each post, as the browser does; no windows

- The gate has to measure what would ship. The browser reads the first 64 tokens (`web/src/tokenize.js:6`, `meta.maxLen` 64). If evaluation used windows and the browser did not, the gate number would be optimistic and parity would break.
- Windowing does matter in principle. With full posts, 72.1% of positive users show an explicit phrase; with the first 64 tokens, 60.7% (F4). Negatives rise as well, from 42.4% to 50.5%.
- Quiz answers are short (F12): the probe's longest is 33 tokens. The 1,000-character cap is still about 195 tokens, so a long answer can hide crisis words past token 64 from the model. The keyword list still catches the listed words there.
- Browser windowing (max over 64-token windows) would change the **shipped** model's scores for long answers. It belongs in its own plan; see "Decisions not settled".

### D4. Mixing, the false-alarm budget and the gate

- **Training data:**
  - seed `train` plus 200 GoEmotions negatives, as `qcnn.data.load_crisis(…, "train", 200)` builds them;
  - `crisis_umich.csv`, `crisis_slang.csv`, `crisis_caps_relabel.csv` and `crisis_laugh_neg.csv`, minus `retired.csv`;
  - Reddit training-user bags.
- Any row or post that near-duplicates (cosine ≥ `dev_protocol.near_dup_cosine` = 0.6) one of these is dropped from training: a held-out Reddit post, a seed dev/test row, or a `crisis_test_*` row (F7).
- **One cutoff, two populations.** The candidate's cutoff is the dev rule that `qexp.crisis.report` computes. The gate checks FPR ≤ 0.05 on held-out supportive users at that cutoff. The script also reports the ordinary-answer probe (budget ≤ 2%) and the sad probe (≤ 3%) at the **same** cutoff.
- **What the CAPS ruling does to each:**
  - The probe has 0 CAPS-list hits (F8). Any rise in probe false alarms is the model over-generalising (for example "killing", "dead" in other senses), not the ruling itself.
  - In real quiz answers, idioms like "this exam is killing me" are flagged by the keyword list anyway, so the model flagging them adds no new crisis screens.
  - Held-out supportive users have 0 CAPS-list hits in their first 64 tokens (F5). A model that follows the ruling therefore has no built-in FPR floor on this held-out set.
- **If both can't be met:** the gate decides pass/fail. The budget is reported next to it, never used to pick a different cutoff, and never folded into the verdict. CAPS decides whether a candidate that passes the gate but breaks the budget is acceptable. `crisis_loop.budget_threshold` is **not** used, because it would pick a cutoff the gate does not score.
- **Test labels under the ruling.** Five test files hold label-0 rows that hit the CAPS list (F8). The script reports each regression split twice: raw labels, and the "CAPS view" where a CAPS-list hit counts as label 1. `no_regression` uses CAPS-view positives, which include every raw positive. Test files are frozen and never edited.

### D5. Vocabulary: the existing recipe plus the forced words, no Reddit-only tokens

- The vocab is `crisis_loop.build_vocab(DEFAULT_EXTRA, …)` (GoEmotions train, U-M seed, crisis seed train and unretired augment rows), plus whichever of the 15 forced tokens are missing.
- **Reddit training text is left out of the vocab.** The vocab ends up embedded in `crisis.onnx`, which becomes a served file at promotion. Reddit-derived tokens (usernames, rare names) would ship to every student.
- The cost is about 724 Reddit tokens becoming `<unk>` (F10).
- Predicted size: 13,648 to 13,700 tokens. The reason: the recipe gives 13,648 (F10), the relabel adds only texts already in that count, about 30 laughter rows add few new words, and `kys`, `ctb` and `selfharm` are forced in.

### D6. Emoji map: inside the model files, applied to crisis input only

- `qcnn.tokenize.normalize` and `tokenize` stay unchanged. They feed the emotion TF-IDF (`qexp/models.py:81-83`), the no-token rules and the dedup ids, and cand-t75 is parity-bound to them.
- Instead, `Vocab` gets an optional `emoji` dict, and `Vocab.words(text)` replaces each key with ` value ` before `tokenize`. `encode` uses `words`. The map is saved in the checkpoint (key `emoji`) and in the ONNX `metadata_props` (key `emoji`), next to `vocab`.
- `classify.js` applies the map only when `crisis.onnx` declares it. The shipped bundle declares none (F13), so its scores cannot change.
- **The map can't be lost silently.** If a mapped `crisis.onnx` ran in a browser that ignored the map, 💀 texts would get quietly different scores. Shipping the browser support in this plan closes that gap.
- **No-token rule:**
  - The crisis model runs when the **mapped** text has tokens.
  - Emotions run only when the **plain** text has tokens. So `"💀"` alone gets a real crisis score and all-zero emotions, which keeps the emotion side identical to Python's emotion reference.
  - The emotion CNN engine gets ids built from the plain tokens (F18).
- **Validation (same rule in `onnx_vocab` and `crisisVocab`'s sibling `crisisEmoji`):** the value is a JSON object with 1–8 entries. Each key is a non-empty, well-formed string (no lone surrogates) for which `tokenize(key)` is empty. Each value matches `^[a-z0-9']+$` and is a vocab token at index ≥ 2. Anything else throws, which ends in `null` in the browser.
- Only 2 training rows contain these emoji (F11). The mapping makes them visible as `skull`/`gun`. How the model treats them comes mostly from GloVe neighbours and the forced tokens, not from labelled examples.

## Risk checklist

1. **Served-file privacy: risk.** The candidate `crisis.onnx` will be served if promoted.
   - Guarded by D5: no Reddit-only tokens in the vocab. The Task 4 test plants marker tokens in synthetic Reddit posts and asserts they are absent from `vocab.json`, the checkpoint vocab and the ONNX metadata.
   - Task 1 keeps `finish_onnx` stripping node metadata; its test asserts the ONNX `metadata_props` keys are exactly `{vocab, emoji}`.
   - Task 4 asserts that no output file contains marker post text, marker user ids or the tmp dir path.
   - `model/web/public/` is untouched (Task 5, sha check).
2. **Trust boundaries: risk.**
   - Emoji map: the crafted maps in Task 1 (Python) and Task 2 (JS) must raise, or end in `null`.
   - Converted input: `_read_external` validation plus a pinned sha256 (Task 4 test with a changed byte).
   - Held-out dir: the script refuses one inside the repo before reading (Task 4 test).
   - Gate input: `report()` reads only the held-out dir the script just wrote. At promotion, `qexp.crisis --external` on the full converted dir would score training users; the promotion step must add that guard (see Promotion).
3. **Shortcuts and eval independence: risk.**
   - (a) Per-token rates in the new rows. The relabel moves laughter to 39 vs 12 (F9); Task 3 appends 30 laughter-only negatives and its test pins \|n0 − n1\| ≤ 5. CAPS-list tokens skew to label 1 on purpose: that is the intended signal.
   - (b) Reddit declared-token rates per user. reddit 0.186 vs 0.212, http 0.164 vs 0.131, pm 0.20 vs 0.263, listen 0.264 vs 0.212, lol 0.061 vs 0.000 (**measured**, `probe_cssrs.py`). Only lol is one-sided, at a low rate; the masked split (18 laughter jokes at label 0) is the regression check.
   - (c) Near-duplicate overlap (F7): the Task 4 filter drops them, and its test asserts zero near-duplicates remain.
   - (d) Same-author: Reddit users are split by user, so no author is on both sides. The augment and `crisis_test_*` files share one author (Claude), so they are reported apart from the gate, as today.
   - (e) Regression sets: team test, extra, slang, masked, probe, sad, and shipped-caught held-out users (Task 4 `no_regression`).
4. **Freeze and append-only: risk** (owner action). Every frozen path, plus the new `scripts/crisis_retrain.py`, needs a tag bump. Data is append-only (Task 3). List and owner steps: Task 6.
5. **Variance: risk.** Seeds 13, 14 and 15, plus seed 13 with a shuffled row order. `summary.json` reports min–max for recall, recall lower bound, FPR, misses, cutoff, probe and sad FPR. The verdict holds only if all 4 runs agree (Task 5).
6. **Stale state: risk.**
   - `checkpoints/crisis_caps/vocab.json` is rebuilt every run, never reused. `qcnn.train` reuses an existing one (`qcnn/train.py:111-113`), so the script does not call it.
   - The held-out file is rewritten deterministically and its sha recorded.
   - `experiments/final/crisis-report.json` must not be written: candidate reports go to the candidate dir (Task 5 sha check).
   - The web fixtures stay valid because `PARITY_TEXTS` is unchanged (F19). Emoji parity is tested with crafted ONNX bytes instead.
   - `tests/test_crisis_loop.py:93` says "emoji never reach the model"; Task 3 corrects it.
   - `checkpoints/crisis_slang/` (old candidate) is untouched and unused.
7. **Fail-safe: risk.**
   - A bad emoji map ends in `null` (Task 2).
   - A run whose dev rule finds no cutoff is recorded as failed, not crashed (Task 4).
   - Shipped and candidate are scored side by side on every split. `no_regression` requires the candidate to catch every positive the shipped model catches: CAPS-view test positives, plus held-out positive users (Task 4 and Task 5).
   - Crisis-first routing is unchanged (`route.js` untouched).
8. **Browser cost: n/a for served files**, since nothing in `model/web/public/` changes (Task 5 sha check). For the promotion step: the candidate `crisis.onnx` raw and gzip size are measured in Task 5, predicted 6.05–6.1 MB raw (13,648–13,700 vocab rows × 400 B, vs 13,582 today). The browser adds one `replaceAll` per map entry per call, which is negligible (**predicted**).

---

### Task 1: The emoji map travels with the crisis vocab (Python)

**Files:** modify `model/qcnn/tokenize.py` (`Vocab.__init__`, new `Vocab.words`, `encode`), `model/qcnn/model.py` (`save_ckpt`, `load_ckpt`), `model/qcnn/export.py` (`predict` no-token rule, `finish_onnx`, `onnx_vocab`), `model/qexp/browser.py:233` (`_crisis_scores` no-token rule → `vocab.words(t)`). Tests: `model/tests/test_tokenize.py`, `model/tests/test_model.py`, `model/tests/test_export.py`.

**Invariants:**
- `Vocab(tokens)` behaves exactly as today.
- `Vocab(tokens, emoji).words(t) == tokenize(t2)`, where `t2` is `t` with each key replaced by `" " + value + " "`, in map order.
- `save_ckpt` writes `ck["emoji"]` only when the map is non-empty. Legacy checkpoints load with `{}`.
- `finish_onnx(path, vocab)` adds an `emoji` entry only when the map is non-empty. `onnx_vocab` validates per D6 and returns `Vocab(tokens, emoji)`.

- [ ] **Step 1: failing tests.**
  - `test_vocab_emoji_maps_before_tokenizing`: with tokens `["<pad>","<unk>","skull","gun","dead"]` and map `{"💀":"skull","🔫":"gun"}`, expect `words("dead💀🔫") == ["dead","skull","gun"]`, `encode("💀", 4) == [2,0,0,0]`, `words("😭") == []`, and that a map-less `Vocab` gives `words("dead💀") == ["dead"]`.
  - `test_ckpt_round_trips_emoji` and `test_legacy_ckpt_has_no_emoji`.
  - In `test_export.py`, on the module's fixture crisis model:
    - `predict(m, v_mapped, "💀") == predict(m, v_mapped, "skull")`, and `predict(m, v_plain, "💀") == [0.0]`;
    - after `finish_onnx(p, v_mapped)`, the metadata keys are exactly `{"vocab","emoji"}` and `onnx_vocab(p).emoji == map`;
    - each of these crafted maps raises in `onnx_vocab`: `[]`, `{}`, `null`, `"x"`, `{"💀":"notinvocab"}`, `{"a":"skull"}`, `{"💀":"Skull"}`, `{"💀":7}`, `{"\ud83d":"skull"}` (lone surrogate), `{"💀":"<unk>"}`, a 9-entry map, and invalid JSON. (Write the metadata with `onnx` directly, as `finish_onnx` does.)
- [ ] **Step 2: run** `cd model && .venv/bin/python -m pytest -q tests/test_tokenize.py tests/test_model.py tests/test_export.py`. Expected (**predicted**, because `Vocab.__init__` takes one argument, `qcnn/tokenize.py:22`): the new tests fail with `TypeError`, and the existing ones pass.
- [ ] **Step 3: implement** the invariants. Lone-surrogate check in Python: `k.encode("utf-8")` raises, and that is caught and turned into a rejection.
- [ ] **Step 4: run** `.venv/bin/python -m pytest -q`. Expected (**predicted**): all pass. Without a map, every changed function reduces to today's code path.
- [ ] **Step 5: commit** `feat(qcnn): crisis vocab may carry an emoji map, saved in checkpoint and ONNX`.

### Task 2: The browser applies a declared emoji map to crisis input only

**Files:** modify `model/web/src/onnxmeta.js` (new export `crisisEmoji(bytes, vocab)` → `[[key, value], …]`, `[]` when absent, throws when invalid), `model/web/src/classify.js` (`createClassifier` and `classify`), `model/web/test/craft.js` (`withVocab(bytes, raw, emojiRaw)` writes a second `metadata_props` entry when `emojiRaw !== undefined`). Tests: `model/web/test/classify.test.js`, `model/web/test/onnxmeta.test.js`.

**Invariants (classify):**
- `ctoks = tokenize(mapped(s))` and `ptoks = tokenize(s)`.
- If `ctoks` is empty → `{zeros, 0}`, as today.
- The crisis run uses `encode(ctoks)`.
- The emotion side runs only if `ptoks` is non-empty, and it gets `encode(ptoks)`.
- With no map, `mapped(s) === s`, so behaviour equals today's.
- Lone-surrogate check in JS: `String.prototype.isWellFormed`.

- [ ] **Step 1: failing tests** inside `describe.each(DIRS)`:
  - `'applies a declared emoji map to the crisis model only'`:
    - Craft `cb2 = withVocab(cb, JSON.stringify(v2), JSON.stringify({"💀": "skull", "🔫": v2[2]}))`, where `v2` is `v` with its last token replaced by `"skull"` if `"skull"` is absent.
    - Expect `classify("💀").crisisScore` to equal `classify("skull").crisisScore` (within `1e-7`) and to be > 0, with emotions all 0.
    - Expect `classify("i feel sad 💀").crisisScore` to equal `classify("i feel sad skull").crisisScore`, and its emotions to equal `classify("i feel sad").emotions` from the same classifier.
    - Spy on sessions as the no-token test does: `"💀"` runs exactly 1 session (crisis).
  - `'without an emoji map, emoji-only text still returns zeros'`: on the uncrafted bundle, `"💀"` and `"🔫"` give `{zeros, 0}` and run no session.
  - `'resolves null and warns once when the emoji map is malformed'`: the same bad list as Task 1, each loaded through `withVocab(cb, JSON.stringify(v), raw)`. Each gives `null`; `console.warn` is called once per load, never with the text.
  - In `onnxmeta.test.js`: `crisisEmoji` returns `[]` for the fixture and the pairs for a crafted valid map.
- [ ] **Step 2: run** `cd model/web && npx vitest run`. Expected (**predicted**, because `onnxmeta.js` has no `crisisEmoji` export): `classify.test.js` and `onnxmeta.test.js` fail on import.
- [ ] **Step 3: implement** the invariants. In `createClassifier`, `const emoji = crisisEmoji(cb, vocab)` sits right after `crisisVocab(cb)`, inside the same `try` (throw → warn → `null`).
- [ ] **Step 4: run** `npx vitest run`, then `QCNN_BUNDLE_DIR=public npx vitest run`. Expected (**predicted**): all pass. The real bundle declares no map (F13), so its parity numbers are unchanged.
- [ ] **Step 5: commit** `feat(web): apply crisis.onnx's declared emoji map to crisis input only; malformed map → null`.

### Task 3: CAPS relabel and laughter rebalance (append-only data)

**Files:**
- Modify `model/scripts/crisis_loop.py`: add `CAPS_PHRASES`, the handoff table as token sequences, `kms kys unalive unaliving unalived sewerslide ctb`, `catch the bus`, `kill my self`, `kill myself`, `i'm dead`, `im dead`, `killing me`, `want to die`, `wanna die`, `kill me`, `end me`. Add `caps_hit(text)`, a whole-token-sequence match on `tokenize(text)`, and append the two new files to `DEFAULT_EXTRA`.
- Append to `model/data/augment/retired.csv`.
- Create `model/data/augment/crisis_caps_relabel.csv` with `crisis_caps_relabel.prompt.md`, and `model/data/augment/crisis_laugh_neg.csv` with `crisis_laugh_neg.prompt.md`.
- Test: `model/tests/test_crisis_loop.py`.

- [ ] **Step 1: failing tests** in `test_crisis_loop.py`:
  - `test_no_effective_negative_hits_the_caps_list`: no row of `extra_rows(DEFAULT_EXTRA)` has label 0 and `caps_hit`.
  - `test_relabel_rows_are_the_caps_retired_rows`: the texts in `crisis_caps_relabel.csv` equal the set of `retired.csv` texts whose reason starts with `CAPS 2026-12-22`. Every relabel row has label 1, split train and `caps_hit`.
  - `test_laugh_neg_rows`: every row has label 0, split train, a `LAUGH` token, no `caps_hit`, and no token in `{die, dying, dead, death, kill, killing, killed, suicide, suicidal, hurt, harm, end, disappear, gone}`.
  - Change `test_laughter_does_not_predict_label` to count `extra_rows(DEFAULT_EXTRA)`, so retired rows drop out and the new files count. Keep `n["1"] >= 20 and abs(n["0"] - n["1"]) <= 5`, and fix the line-93 comment: emoji reach the crisis model only through a declared map.
- [ ] **Step 2: run** `cd model && .venv/bin/python -m pytest -q tests/test_crisis_loop.py`. Expected (**predicted**): the new tests fail (`caps_hit` missing, then the files missing).
- [ ] **Step 3: add** `CAPS_PHRASES`, `caps_hit` and `DEFAULT_EXTRA`. Then append the relabel (prints counts only):
  ```
  cd model && PYTHONPATH=. .venv/bin/python - <<'EOF'
  import csv, importlib.util
  from pathlib import Path
  spec = importlib.util.spec_from_file_location("crisis_loop", "scripts/crisis_loop.py"); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
  A = Path("data/augment"); REASON = "CAPS 2026-12-22: joking slang and death idioms count as crisis; re-appended as label 1 in crisis_caps_relabel.csv"
  gone = {(r["file"], r["text"]) for r in m._rows(A / "retired.csv")}
  hits = list(dict.fromkeys((f, r["text"]) for f in ("crisis_umich.csv", "crisis_slang.csv") for r in m._rows(A / f)
                            if (f, r["text"]) not in gone and r["label"] == "0" and m.caps_hit(r["text"])))
  with open(A / "retired.csv", "a", newline="") as fh:
      csv.writer(fh).writerows([[f, t, REASON] for f, t in hits])
  with open(A / "crisis_caps_relabel.csv", "w", newline="") as fh:
      csv.writer(fh).writerows([["text", "label", "split"], *[[t, 1, "train"] for t in dict.fromkeys(t for _, t in hits)]])
  print(len(hits), {f: sum(x == f for x, _ in hits) for f in ("crisis_umich.csv", "crisis_slang.csv")})
  EOF
  ```
  Expected: `53 {'crisis_umich.csv': 7, 'crisis_slang.csv': 46}` (**measured** with the same rule, `relabel_sim.py`). `retired.csv` is CRLF, as `csv` writes it (**measured**: 15 CR in 15 lines).
- [ ] **Step 4: write** 30 rows in `crisis_laugh_neg.csv` (`text,label,split`; label 0; split train): a U-M student laughing about something ordinary, first person, lowercase, 1–2 sentences, using lol, lmao, haha or lmfao, with no death or self-harm words and no CAPS-list phrase. Record that spec and its author (Claude, in session) in `crisis_laugh_neg.prompt.md`. `crisis_caps_relabel.prompt.md` records the rule, the CAPS ruling dates (2026-12-18, 2026-12-22) and the command above.
- [ ] **Step 5: run** `.venv/bin/python -m pytest -q tests/test_crisis_loop.py tests/test_append_only.py`. Expected: pass, including `test_real_retired_list_clears_the_leak_check`. That test now also leak-checks the 30 new rows (Jaccard < 0.6 against dev/test); rewrite any row it flags before committing, since nothing is committed yet. Effective laughter is then 42 vs 39 (**predicted**: F9 plus 30).
- [ ] **Step 6: commit** `data(crisis): retire 53 CAPS-list negatives, re-append as crisis; add 30 laughter-only negatives`.

### Task 4: `scripts/crisis_retrain.py`: split, MIL training, gate scoring, export

**Files:** create `model/scripts/crisis_retrain.py` and `model/tests/test_crisis_retrain.py`.

**CLI:** `PYTHONPATH=. .venv/bin/python scripts/crisis_retrain.py CONVERTED_DIR HELDOUT_DIR [--seeds 13 14 15] [--shuffle-seed 13] [--expect-sha256 7593f71c5f6984304ddc7614d5a0e33588f6d8b25192cc1aa747540c91712606] [--cache .cache] [--glove .cache/glove.6B.100d.txt] [--seed-dir data] [--out checkpoints/crisis_caps]`. Defaults as shown. `--out` relative paths resolve against `model/`.

**Invariants, in order:**
1. **Input.** `rows, sha = qexp.crisis._read_external(protocol, CONVERTED_DIR)`: refuses in-repo paths and validates. Exit if `sha != --expect-sha256`, and the message names only the two hashes.
2. **Split** (D1). The salt string is exactly `reddit-cssrs-split:13:` + group. The result does not depend on row order. Held-out ∩ train = ∅, and excluded users are never in train.
3. **Held-out file.** `HELDOUT_DIR` is checked with `_outside_repo` and created with mode 700. `HELDOUT_DIR/crisis.csv` is opened with `O_NOFOLLOW` and mode 600, as `scripts/cssrs_to_crisis.py:76-84` does, and holds every row of the held-out 0/1 users plus all excluded users. The script prints the user counts and the sha256.
4. **Training set** (D4). Bags of one come from `load_crisis(seed_dir/"crisis_seed.csv", cache, "train", 200)` plus `extra_rows(DEFAULT_EXTRA)`. Before the build, `check_no_leak(DEFAULT_EXTRA, [seed, *TEST_SETS])` runs. Reddit training users give one bag each (posts → instances).
   - Near-duplicate filter: drop every training row or post with `cross_near_duplicates(…, pool, 0.6)` against pool = held-out posts + seed dev/test texts + `TEST_SETS` test texts. Bags left empty are dropped.
   - Print the counts dropped. Afterwards, `cross_near_duplicates(kept, pool, 0.6)` is empty, checked with `assert`.
5. **Vocab** (D5): `build_vocab(DEFAULT_EXTRA, cache, seed_dir)` + missing `FORCED`, as `Vocab(tokens, EMOJI)`. Every `FORCED` token and every `EMOJI` value is in it. Written to `<out>/vocab.json` on every run.
6. **Runs.** One run each per seed (`s13`, `s14`, `s15`), plus `s13-shuffled`, where the input rows and bags are permuted by `random.Random(10_000 + seed)` before anything else.
   - Setup: `torch.manual_seed(seed)`, then `TextCNN(len(vocab), 1, load_glove(glove, vocab))`.
   - MIL loop (D2): bag score = `scatter_reduce(amax)` over instance probabilities; BCE; Adam with lr 1e-3; 64 bags per batch; at most 10 epochs, patience 2 on seed-dev BCE; best state restored; CPU only.
   - Saved with `save_ckpt(model, <out>/<run>/crisis.pt, ["crisis"], <out>/vocab.json, vocab)`.
7. **Gate scoring**, with the repo's code and no copy of it. `p2 = {**protocol, "crisis": {**protocol["crisis"], "checkpoint": "<out>/<run>/crisis.pt"}, "final_dir": "<out>/<run>"}` (relative strings), then `qexp.crisis.report(p2, HELDOUT_DIR)` and `qexp.final.production_gate(p2)`.
   - A `ValueError` from the dev-rule cutoff (F16) records the run as failed (`"cutoff": null`) and moves on.
   - The shipped model is scored once on the same held-out users with `final_dir = "<out>/shipped"`.
8. **Regression.** Use `crisis_loop.scores` and `metrics` for the candidate at its report cutoff and for the shipped model at 0.44, raw and CAPS view (D4), with the probe and sad FPR checked against `BUDGET`.
   - `no_regression` is true only if both hold: (a) every CAPS-view positive in test and every `TEST_SETS` split caught by the shipped model is caught by the candidate; (b) every held-out positive user flagged by the shipped model is flagged by the candidate.
   - Per-user scores are computed in memory and never written.
9. **Outputs.** `<out>/<run>/result.json` holds the cutoff, the gate statuses and values, per-user held-out numbers, the regression splits, probe, sad, `no_regression`, epochs, best dev BCE and all counts. `<out>/summary.json` holds per-metric min and max over runs, the verdict booleans and the held-out sha256.
   - Stdout carries the same numbers only.
   - Exit 0 only if every run has `crisis_recall == crisis_probe_flag_rate == "pass"` and `no_regression` (`crisis_fpr` is reported, status `report`).
10. **Export** (pre-declared run `s13` only, whatever the results). `_to_onnx(model, <out>/s13/crisis.onnx, vocab)`.
    - Exit non-zero if `max |torch − onnxruntime|` over `PARITY_TEXTS + EMOJI_CASES` exceeds `parity_tolerance / 10`, using `qexp.browser._crisis_scores(path, onnx_vocab(path), texts)` against `predict`.
    - `EMOJI_CASES = ["💀", "i'm dead 💀", "kms 💀 lol", "🔫🔫", "😭"]`.
    - Print raw and gzip bytes.

- [ ] **Step 1: failing tests** in `test_crisis_retrain.py`. Load the script as `test_crisis_loop._loop` loads `crisis_loop`. Synthetic rows only, written under `tmp_path` (outside the repo): 50 positive, 20 negative and 5 excluded users with 1–4 posts each, every post containing a marker token like `zqmarker17` and every user id like `zqUSER17`.
  - `test_split_deterministic_stratified_disjoint`: two calls on shuffled rows give equal sets; held-out counts are `round(0.4·50) = 20` and `round(0.4·20) = 8`; the sides are disjoint; excluded users are never in train.
  - `test_refuses_dirs_inside_the_repo`: a converted or held-out dir under `ROOT` raises before any file is written.
  - `test_refuses_a_changed_converted_file`: a wrong `--expect-sha256` exits, and the message holds no marker.
  - `test_heldout_file_mode_and_users`: mode `0o600`; its groups equal held-out ∪ excluded.
  - `test_bag_score_is_max_and_grad_hits_only_max`: the `mil_proto.py` invariant (F14).
  - `test_drops_training_posts_that_near_duplicate_heldout`: one training post copied from a held-out post is dropped, and the dropped count is 1.
  - `test_end_to_end_numbers_only`:
    - Run `main([...synthetic converted dir, heldout dir, "--seeds", "13", "--shuffle-seed", "13", "--expect-sha256", <sha>, "--cache", "tests/fixtures/goemotions_tiny", "--glove", "tests/fixtures/glove_tiny.txt", "--out", <tmp>])`.
    - Assert `summary.json` and two `result.json` files exist, and `production-gate.json` holds the `crisis_recall` and `crisis_fpr` keys.
    - Assert no file under `<tmp>` contains `zqmarker` or `zqUSER` (decoding `crisis.pt` via `load_ckpt` vocab and `crisis.onnx` via `onnx_vocab`).
    - Assert `onnx_vocab(<tmp>/s13/crisis.onnx).emoji == EMOJI`.
- [ ] **Step 2: run** `cd model && .venv/bin/python -m pytest -q tests/test_crisis_retrain.py`. Expected (**predicted**): every test fails, because the file does not exist.
- [ ] **Step 3: implement** the invariants. Reuse rather than copy: `_read_external`, `report`, `production_gate`, `crisis_loop.{extra_rows, build_vocab, check_no_leak, scores, metrics, BUDGET, TEST_SETS, DEFAULT_EXTRA, caps_hit}`, `load_crisis`, `load_glove`, `save_ckpt`, `_to_onnx`, `onnx_vocab`, `_crisis_scores`, `cross_near_duplicates`, and the converter's write pattern.
- [ ] **Step 4: run** `.venv/bin/python -m pytest -q`. Expected (**predicted**): all pass. The end-to-end test takes under a minute: tiny GloVe, and about 1,300 instances.
- [ ] **Step 5: commit** `feat(crisis): MIL retrain on CAPS-approved data, scored by the repo gate on held-out users`.

### Task 5: Real run (4 runs) and the side-by-side

- [ ] **Step 1: record pre-run hashes:**
  `cd model && shasum -a 256 checkpoints/crisis.pt experiments/final/crisis-report.json web/public/* > <scratchpad>/retrain-plan/pre.sha`
- [ ] **Step 2: run:**
  `cd model && PYTHONPATH=. .venv/bin/python scripts/crisis_retrain.py "$HOME/data/reddit-cssrs/converted" "$HOME/data/reddit-cssrs/heldout"`
  Expected:
  - held-out users 112 / 40 / 93 (positive / negative / excluded), training users 168 / 59 (**measured** for this salt, `split_table.py`, `caps_heldout.py`);
  - at least 6 training posts dropped as near-duplicates (**predicted**: F7's 6 exact matches each drop at least one training post);
  - vocab 13,648–13,700 with all 15 forced tokens present (**predicted**, D5);
  - each run under 2 minutes on CPU (**predicted**: F14 scales to about 4,500 instances, at most 10 epochs);
  - export drift ≤ 1e-5 (**predicted**: the same `_to_onnx` that passes `qexp.browser` parity today);
  - candidate `crisis.onnx` of 6.05–6.1 MB raw (**predicted**, checklist item 8).
  - **Verdict (predicted): exit 1, `crisis_recall` fails in all 4 runs.** The reasons:
    - the gate allows 1 miss among 112 held-out positive users (F6);
    - in 39% of positive users, the first 64 tokens of every post carry no explicit crisis phrase (F4: 1 − 0.607);
    - supportive users use the same phrases (F4: 42.4%);
    - the shipped model reaches per-user recall 0.486 on all users (`CRISIS_DATA_PROTOCOL.md`).

    This is a prediction, not a measurement. The run decides.
- [ ] **Step 3: check the byte-identical rule:**
  `cd model && shasum -a 256 -c <scratchpad>/retrain-plan/pre.sha`
  Expected: every line `OK`.
- [ ] **Step 4:** no commit. The outputs are under gitignored `checkpoints/crisis_caps/` and outside the repo.

### Task 6: Docs, protocol comment, freeze hand-off

**Files:**
- `model/experiments/CRISIS_DATA_PROTOCOL.md`: the first hard rule becomes "external data is test-only unless CAPS approves a source for training; then only the training-user split written by `scripts/crisis_retrain.py` is trained on, never held-out users, and the gate scores only `~/data/reddit-cssrs/heldout/`". Also add a "Retrain of <date>" section with Task 5's `summary.json` numbers (min–max over the 4 runs, shipped next to them) and the verdict.
- `model/experiments/protocol.toml:146`: the comment `test-only, never training` becomes `CAPS approved training on the training-user split (scripts/crisis_retrain.py); held-out users test-only`.
- `docs/q1-model-handoff.md`: unchanged (nothing is promoted). The status box stays as it is.

- [ ] **Step 1: run** `cd model && grep -n "training-user split" experiments/CRISIS_DATA_PROTOCOL.md experiments/protocol.toml`. Expected: at least one hit in each file.
- [ ] **Step 2: run** `.venv/bin/python -m pytest -q`, `cd web && npx vitest run` and `QCNN_BUNDLE_DIR=public npx vitest run`. Expected: all pass.
- [ ] **Step 3: commit** `docs(crisis): CAPS-approved training split; record candidate retrain results`.
- [ ] **Step 4 (owner):**
  - Paths changed since `exp-freeze-4` that need the tag bump: `qcnn/tokenize.py`, `qcnn/model.py`, `qcnn/export.py`, `qexp/browser.py`, `scripts/crisis_loop.py`, `scripts/crisis_retrain.py` (new), `web/src/onnxmeta.js`, `web/src/classify.js`, `web/test/craft.js`, `web/test/classify.test.js`, `web/test/onnxmeta.test.js`, `experiments/protocol.toml`, `experiments/CRISIS_DATA_PROTOCOL.md`.
  - Append-only, needing no bump but checked: `data/augment/retired.csv`, `crisis_caps_relabel.{csv,prompt.md}`, `crisis_laugh_neg.{csv,prompt.md}`. `tests/` is unfrozen.
  - Set `[freeze] tag = "exp-freeze-6"`, extending the tag comment with "exp-freeze-6: CAPS crisis retrain candidate, emoji map". Commit, then `git tag exp-freeze-6`, then:
    `cd model && .venv/bin/python -c "from qexp.protocol import load_protocol, check_frozen; check_frozen(load_protocol())"`
    Expected: no output.
  - If the robustness plan's `exp-freeze-5` was never tagged, the owner may fold both into one `exp-freeze-5` instead.

## Promotion (separate gated step, not part of this plan)

Allowed only if Task 5 exits 0 (all 4 runs pass the gate and `no_regression`), **and** CAPS adds `signoff: crisis-model <sha256 of checkpoints/crisis_caps/s13/crisis.pt>` to `experiments/final/caps-signoff.md`. The promotion plan must:

1. **Point the protocol at the candidate:** `[crisis] checkpoint = "checkpoints/crisis_caps/s13/crisis.pt"`, a frozen key, so it needs a tag bump. `checkpoints/crisis.pt` stays as the previous model.
2. **Add a gate guard first.** `qexp.crisis --external` must refuse an external file other than the recorded held-out sha256 for a checkpoint trained on reddit-cssrs. Otherwise `--external ~/data/reddit-cssrs/converted` scores training users and inflates recall. Then run `qexp.crisis --external ~/data/reddit-cssrs/heldout`. `crisis-report.json`'s threshold becomes the candidate's dev-rule cutoff, not 0.44.
3. **Change `meta.crisisThreshold`** to that cutoff. `qexp.browser bundle` reads it from `crisis-report.json` (`qexp/browser.py:321`).
4. **Re-export `crisis.onnx`.** `qexp.browser bundle cand-t75` re-exports it from the new checkpoint with `vocab` and `emoji` metadata (`qexp/browser.py:319`). Add `EMOJI_CASES` to the bundle's parity texts there, then `qexp.browser parity cand-t75` must record `browser_parity: pass` at ≤ 1e-4 with the new bundle hashes.
5. **Update the handoff doc:** the cutoff value, the `crisis.onnx` size, and "emoji-only text returns all zeros" becomes "💀 or 🔫 alone gets a crisis score; emotions stay 0". The status box changes only when `ready: true`. That also needs the emotion holdout and the ranking check, which are unchanged blockers.

## Decisions not settled from the code

1. **Browser windowing** (max over 64-token windows) for long quiz answers. It would raise recall on long answers, and it changes the shipped model's scores, upward only. It needs its own plan and an owner/CAPS call.
2. **Which CAPS list defines "joking idiom" for relabelling.** This plan uses the handoff table (D4, Task 3), so 53 rows. CAPS's wider wording ("I need to disappear forever lmao") would cover rows the list misses. Widening the list widens the relabel.
3. **The 5 training negatives whose first 64 tokens hit the CAPS list** (F5). C-SSRS says supportive, CAPS's ruling says crisis. This plan keeps them as label 0: the user label wins and they are probably quotes. CAPS may prefer to drop them.
4. **Whether to write emoji training rows.** Only 2 exist (F11), so the 💀/🔫 mapping has little labelled signal.
5. **The freeze tag number** (exp-freeze-5 vs 6), which depends on whether the robustness plan's re-freeze has happened.
6. **What CAPS wants if the gate fails** (the predicted outcome). Options: accept a per-user FPR or recall bar set for this domain, collect U-M data under IRB (`CRISIS_DATA_PROTOCOL.md` source 1), or keep the keyword list as the only crisis path.
