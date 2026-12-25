**Status:** implemented (2026-12-24; approved by the owner the same day). Decisions: (1) work on branch `feat/crisis-tfidf-fallback`, merged only after CAPS signs; (2) the fallback must meet CAPS's 0.80 lower bound on its own (Task 5 step 3), not 0.608; (3) keep the pure-JS SHA-256 task (HTTPS is not guaranteed); (4) the owner tells CAPS this is the third use of the held-out users before Task 5 runs; (5) freeze tag exp-freeze-11 (exp-freeze-10 is the handoff packaging).

# A better crisis fallback: an early-loading tf-idf crisis head OR-ed with the CNN

> **For agentic workers:** model work runs model-planner → model-integrator → model-security → model-guardrail (`docs/model-agents.md`). This plan is the planner step. Steps use `- [ ]` checkboxes. Only the user changes the status line and the acceptance criteria.

**Goal (one sentence):** before the 90 MB encoder loads, when it fails, and on plain HTTP, make `crisisScore` come from `max(CNN, tf-idf crisis head′)` rather than the CNN alone, and once the encoder is ready from `max(CNN, tf-idf′, MiniLM head′)`. Score the new union once on the held-out Reddit users, have CAPS sign it off, and promote it under `exp-freeze-11`.

**Task type:** crisis retrain (a new trained head; no data rows change) plus browser port (`classify.js` loading and scoring, one new served file) plus format/pipeline (a union checkpoint the gate can score and CAPS can sign).

**Owner request:** "make the crisis fallback a better model, like cand-t75". cand-t75's tf-idf half is what loads early. Its fitted vocabulary turns out to be the wrong one to share (F2), so the head carries its own small vocabulary.

**Not in scope:**
- retraining the CNN or the MiniLM head;
- emotion outputs before the encoder loads (they stay zeros, as today);
- `route.js`, the MCQs, the keyword matcher and the resource catalog;
- `qexp/final.py` (the main session owns it; no gate code change is needed, see Q5);
- tagging (the owner tags).

## Acceptance criteria

- [x] `web/src/sha256.js` returns the same hex as `node:crypto` for the test vectors and for the fixture `crisis.onnx`. With `crypto.subtle` removed, a head bundle still pairs the MiniLM head (Task 1 check).
- [x] `createTfidf(doc, 1)` scores a one-label doc exactly like `qexp.browser.score_exported`, and `createTfidf(doc)` still rejects anything but 7 labels (Task 2 check).
- [x] `load_union` refuses (raises before scoring or writing) every malformed or mismatched `crisis-union.json`. `report()` on a union scores exactly `max(CNN, tfidf′, MiniLM′)`, with 0 for no-token text (Task 3 check).
- [x] `scripts/crisis_tfidf_head.py` fits the vocabulary on non-Reddit text only. It writes numbers and hashes only, never writes the held-out file, and refuses an `--out` that holds the promoted checkpoint or a file the checkpoint pins. `crisis_head.py` refuses an `--out` holding a file the union pins (Task 4 check).
- [x] One held-out run (3 seeds + 1 shuffled) is recorded in `checkpoints/crisis_tfidf/summary.json` and in a new `CRISIS_DATA_PROTOCOL.md` section with the held-out-use count. `no_regression` is true in all 4 runs and the pre-registered verdict is stated (Task 5 check).
- [x] `write_bundle` writes `crisis-tfidf.json` and sets `meta.crisisTfidf: true`. `parity.json` carries `crisisEarly`. Export refuses a bias-only score at or above the threshold, and a head that does not pair. The served-file scan covers `crisis-tfidf.json` and proves that its vocabulary contains no Reddit-only term (Task 6 check).
- [x] `classify()`:
  - returns `max(CNN, tfidf′)` while the encoder hangs, and `max(CNN, tfidf′, MiniLM′)` once it is ready;
  - is never below the CNN;
  - falls back to the CNN alone, with one textless warning, on every malformed or unpaired `crisis-tfidf.json`;
  - still returns `null` on any crisis-side failure.

  Fixture and candidate-bundle vitest pass (Task 7 check, Task 8 step 3).
- [x] The candidate bundle's size, load time and reached parity are measured. `web/public/` is byte-identical to before Task 8 (Task 8 check).
- [x] After the CAPS line `signoff: crisis-model <sha256 of crisis-union.json>` exists:
  - `[crisis] checkpoint` names `crisis-union.json`;
  - the regenerated `crisis-report.json` equals the run's report;
  - the bundle is rebuilt with parity recorded;
  - the handoff is updated;
  - after the owner's `exp-freeze-11` tag, the gate reports `ready: true` (Task 9 check).

## Global constraints

- **Data handling (hard rule):** no agent reads, prints or samples rows, post text or user ids from `~/data/reddit-cssrs/**`. Commands print counts, metrics and hashes only. Every probe behind this plan follows that rule (`cv_probe*.py` and `vocab_origin.py` print numbers only).
- **The signed files are never re-saved:**
  - `checkpoints/crisis_minilm/s13/crisis-head.json` (`d191f1ba…dc39`) stays the MiniLM member, pinned by sha inside the union;
  - `checkpoints/crisis.pt` (`a9add6f8…`) stays the CNN.
- **Contract unchanged:** `createClassifier()` → `classify(text)` → `{ emotions, crisisScore } | null`, and `route()`. Crisis wins on a keyword hit or `crisisScore >= meta.crisisThreshold` (0.44, unchanged). `CRISIS_MS` 3000 and `EMOTION_MS` 2000 are unchanged.
- **The launch branch stays ready.** Today the gate on `feat/q1-cnn-classifier` reports `ready: true` under the CAPS waiver (**measured**: `experiments/final/production-gate.json`; tag `exp-freeze-9` exists). Any commit to a frozen path blocks `protocol_frozen` (`qexp/final.py:392`) until a new tag. So Tasks 1–8 run on a branch cut from `feat/q1-cnn-classifier` (Decisions not settled 1). Task 9 merges the branch only after CAPS signs.
- **Commits:** no `Co-Authored-By` line (owner rule). No push and no tag without the owner.

## Traced artifacts

| Artifact | Written by | Read by | Cached / pinned | Served |
|---|---|---|---|---|
| `checkpoints/crisis_tfidf/<run>/crisis-union.json` (new) | `scripts/crisis_tfidf_head.py` | `qexp.crisis.report`, `qexp.browser.bundle` via `load_union` | CAPS signs its sha; pins the CNN and the MiniLM head by sha; gitignored (`model/.gitignore:3`) | No |
| `checkpoints/crisis_tfidf/<run>/{crisis-report,production-gate,result}.json`, `summary.json` (new) | the script (per run, `final_dir` override) | owner, CAPS, Task 9 `cmp` | gitignored | No |
| `checkpoints/crisis_minilm/s13/crisis-head.json` | nobody after this plan (guarded) | `load_union` → `load_head` | CAPS sha `d191f1ba…`; `crisis_head.py` could unlink it on a re-run (`scripts/crisis_head.py:288-289`), so Task 4 extends its guard | No |
| `experiments/protocol.toml` `[crisis] checkpoint`, `[freeze] tag` | owner (Task 9) | everything | frozen; tag bump | No |
| `experiments/final/crisis-report.json` | `python -m qexp.crisis --external` | gate (`final.py:319-371`); `bundle()` threshold (`browser.py:378`) | `regenerated` | No |
| `experiments/final/quiz-effect.json` | `qexp.browser parity` | gate `browser_parity` (stale-hash check `final.py:380`); `scripts/package_handoff.py` | `regenerated`; `bundle_sha256` per file | No |
| `experiments/final/caps-signoff.md` | CAPS via owner | gate `crisis_signoff` (`final.py:359-371`) | append-only | No |
| `web/public/crisis-tfidf.json` (new, fixed name) | `write_bundle` | `classify.js` | the handoff already says `no-cache` for every non-hashed file (`docs/q1-model-handoff.md:111`) | **Yes** |
| `web/public/meta.json` | `write_bundle` | `classify.js` | `no-cache` | **Yes**, gains `crisisTfidf: true` |
| `web/public/parity.json` | `write_bundle` | vitest | a test file, never deployed (`scripts/package_handoff.py:26`) | No |
| `web/src/{classify,tfidf,sha256}.js` | integrator | the quiz build | frozen at the tag | **Yes**: teammates bundle them |
| `web/test/fixtures-encoder-head/*` | `python -m qexp.browser fixture` | vitest | committed | No; **regenerated** (Task 6) |
| `scripts/package_handoff.py` (the main session's work, not committed when this plan was written) | main session | owner | packs `[crisis] checkpoint` plus `WEIGHTS` (`:27-28`, `:63-64`) | No; must also pack every file the union pins (Task 9) |

## Facts this plan rests on

Probes are in `/private/tmp/claude-501/s/082386693297/scratchpad/better-crisis-fallback/` (`cv_probe.py`, `cv_probe2.py`, `cv_probe3.py`, `vocab_origin.py`, `js/bench.mjs`, `js/tfidf_time.mjs`, `js/sha256.mjs`). None of them read or score a held-out user. `split()` runs first, and only training users' rows are kept. None of them wrote into the repo.

**F1. CV setup (measured, `cv_probe.py`).**
- Units: 168 positive and 59 supportive training users; 227 Reddit users; 3,449 posts; 5,927 singles.
- These counts differ slightly from `crisis_head.py`'s 225 / 3,381 / 5,869. The probes left held-out posts out of the near-duplicate pool, so they never touch the held-out file.
- Folds: the same 5 user folds as `crisis_head.folds`, with the cross-fold near-duplicate filter.
- Probe, sad and masked rates come from heads fitted on all training users.
- Bars: probe gate ≤ 10%; sad budget 3% (report-only; CAPS accepted MiniLM's ~11%).

| CV, Reddit training users (min–max over s13, s14, s15, s13-shuffled) | recall | Wilson LB | misses /168 | supportive FPR | probe (team answers) | sad answers | masked FPR | GoEmotions-dev proxy |
|---|---|---|---|---|---|---|---|---|
| CNN alone (today's fallback) | 0.464 | 0.391 | 90 | 0.390 | 0.014 | 0.022 | 0.00 | 0.032 |
| CNN ∪ MiniLM (same-fold reference) | 0.917–0.929 | 0.865–0.879 | 12–14 | 0.831 | 0.021–0.028 | 0.043–0.087 | 0.05–0.10 | 0.037 |
| CNN ∪ tf-idf, **shared t44 vocab** (S0) | 0.946 | 0.901 | 9 | 0.729–0.746 | **0.062–0.137** | 0.163–0.261 | 0.15–0.25 | 0.049–0.072 |
| CNN ∪ tf-idf, shared vocab, wd 1e-3 (A) | 0.940–0.994 | 0.894–0.967 | 1–10 | 0.814–0.949 | **0.148–0.912** | 0.30–0.96 | 0.20–0.85 | 0.110–0.338 |
| CNN ∪ tf-idf, own vocab on all text, min_df 1 (tfo) | 0.929–0.940 | 0.879–0.894 | 10–12 | 0.678–0.780 | 0.028–0.090 | 0.054–0.196 | 0.10–0.15 | — |
| CNN ∪ tf-idf, own vocab on all text, min_df 3 (B) | 0.905–0.911 | 0.851–0.858 | 15–16 | 0.661–0.746 | 0.024–0.030 | 0.043–0.054 | 0.05–0.10 | 0.033 |
| CNN ∪ tf-idf, own vocab min_df 3, wd 1e-3 (C) | 0.976–0.982 | 0.940–0.949 | 3–4 | 0.898–0.915 | 0.082–0.099 | 0.207–0.239 | 0.10–0.20 | 0.044–0.045 |
| **CNN ∪ tf-idf, own vocab on non-Reddit text, min_df 3 (Bnr, chosen)** | **0.887–0.917** | **0.830–0.865** | 14–19 | 0.627–0.695 | **0.025–0.027** | 0.043–0.054 | 0.10 | 0.033–0.034 |
| CNN ∪ Bnr ∪ MiniLM (the state once the encoder loads) | 0.964–0.970 | 0.924–0.932 | 5–6 | 0.831–0.864 | 0.030–0.039 | 0.054–0.109 | 0.15–0.20 | 0.038–0.039 |

**F2. Why the shared vocabulary fails (measured, `cv_probe.py`, `cv_probe2.py`).**
- The t44 vectorizer was fit on emotion data only (`goemotions_n: 0`; `experiments/frozen/cand-t75/FROZEN.json`).
- The dev-rule cutoffs come out at 0.15–0.19, and the probe rate swings from 6.2% to 13.7% across seeds. In s14 the bias alone scores 0.154 ≥ cutoff 0.15, so every answer with no known n-gram is flagged. That is a conclusion that flips within the spread, so S0 is rejected.
- Every run of B and Bnr has bias-only scores of 0.030–0.077, against cutoffs of 0.28–0.34 (**measured**, `out2/*_b.json`, `out3/*_b.json`). Export refuses a bias-only score at or above the cutoff (Task 6).

**F3. Served-text privacy of an own vocabulary (measured, `vocab_origin.py`, counts only).**
- B's s13 vocabulary would serve 7,987 word terms (7,015 of them bigrams) and 6,876 char n-grams that occur only in Reddit training posts. Those are fragments of real people's suicide-related posts.
- Bnr fits its vocabulary on the non-Reddit singles only, so by construction it serves none. Its terms come from: seed train, 5,000 GoEmotions negatives, unretired augment train rows, each term in ≥ 3 rows.

**F4. Selection rule and disclosure.**
- The rule: among variants whose fallback CV lower bound is ≥ 0.80 in all 4 runs and whose GoEmotions-dev proxy is within 0.5 points of the CNN's, take the one that serves no Reddit-only term. That picks Bnr.
- The planner also saw the team-answer probe rates for S0, A, B, C and Bnr. The probe is the gate's false-alarm set, so this is selection on the gate's probe and is disclosed here and in Task 5's record. No held-out user was loaded.

**F5. Payload (measured, prototype exports at 7 decimals, `gzip -6`).**

| File | Raw | Gzip |
|---|---|---|
| Bnr `crisis-tfidf.json` (29,184 terms; 5,835 of them word terms) | 823,904–824,377 B | 227,486–228,425 B |
| Shared-vocab crisis row (for comparison) | +343,402 B | +110,656 B |
| B's own vocab (63,080 terms) | 1,800,824 B | 483,110 B |
| `emotion-tfidf.json` today | 4,087,434 B | 1,190,943 B |
| Encoder today | 90,353,723 B | 82,871,443 B |

**F6. Browser timing (measured, Node 24.22.3 on this Mac).**
- `emotion-tfidf.json` (5× Bnr's size): parse 13.7 ms, `createTfidf` 4.1 ms; predict median 0.055 ms, max 1.07 ms (`js/tfidf_time.mjs`).
- Pure-JS SHA-256 of `crisis.onnx` (6,050,310 B): 72–88 ms; the result equals `node:crypto` and the edge-length vectors match. `crypto.subtle` takes 5.8 ms (`js/bench.mjs`).

**F7. Shortcut check (measured, s13–s13-shuffled Bnr weights; ranks only, no terms printed beyond the pre-declared list).**
- Among the 5,835 word terms: `reddit` ranks 2,057–4,237, `subreddit` 1,377–1,620, `thread` 1,579–3,389, and `op`, `edit`, `upvote`, `post`, `sub`, `karma`, `lol`, `haha` all rank below 2,950. `http`, `www`, `com` and `mods` are not in the vocabulary.
- **Flag:** `lmao` ranks 139–218 (top 2.4–3.7%) toward crisis. That is the masked-laughter pattern, the CAPS-list rows written as "kms lmao", and it matches the fallback's 10% masked FPR. It goes in the CAPS packet (Task 5).

**F8. CAPS-retrained CNN (`checkpoints/crisis_caps`), read from its records.**
- Held-out, standalone: recall 0.768–0.866, LB 0.682–0.791, probe 0.017–0.022, sad 0.011–0.043. `no_regression` is false in all 4 runs and the exit code is 1.
- It has no CV (`summary.json` `cv: null`), so it cannot be compared with F1 like for like.
- Replacing `crisis.onnx` with it would also change the CNN that the signed union pins. OR-ing it with the shipped CNN would add a second CNN session (5,550,893 B gzip) and need a new held-out scoring. Rejected.

**F9. Code facts (read).**
- `loadEmotion` fetches the tf-idf JSON, the encoder and the vocab in one `Promise.all` (`web/src/classify.js:46-49`), so nothing from the emotion side is usable before the encoder arrives. The new crisis file therefore gets its own background load, started right after `crisis.onnx` validates.
- `headPairs` uses `crypto.subtle` (`classify.js:30`). Without a secure context it throws, and `headOff` leaves the CNN alone (`:59`, `:94`).
- `createTfidf` requires exactly 7 labels (`web/src/tfidf.js:42`). `score_exported` is label-count agnostic and scores 0 for no-token text (`qexp/browser.py:112-130`).
- `report()` dispatches on the `.json` suffix to `load_head` (`qexp/crisis.py:198-199`). A union needs dispatch on `format`.
- `crisis_signoff` hashes the file named by `[crisis] checkpoint` (`final.py:359-371`). A union file that pins its members by sha therefore needs no gate change.

## Answers to the five questions

**Q1. Best early-loading fallback.** CNN ∪ a tf-idf MIL head on its own vocabulary, fit on non-Reddit text (Bnr), shipped as `crisis-tfidf.json`, about 0.23 MB gzip (F5).
- CV fallback LB 0.830–0.865 against 0.391 for the CNN alone.
- Probe 2.5–2.7% (bar ≤ 10%); sad 4.3–5.4%; supportive FPR 0.63–0.70.
- The shared t44 vocabulary is smaller (+0.11 MB gzip) but its false alarms are unstable and fail the probe bar in one seed (F2).
- The CAPS CNN is weaker and fails `no_regression` (F8).

**Q2. Plain HTTP.** Recommendation: a pure-JS SHA-256 fallback (`web/src/sha256.js`, about 35 lines) used only when `globalThis.crypto?.subtle` is missing.
- It keeps the identical byte-identity check, and the result is exact (F6).
- It costs 72–88 ms once per load on a desktop. On phones it is **predicted** to be a few times slower, still in the background and far under `CRISIS_MS`; this was not measured on a phone.
- It also restores the MiniLM head on HTTP.
- Rejected alternatives:
  - **Pairing by a value embedded at build time:** it trusts a self-declared id, so a stale cached `crisis.onnx` next to a fresh `meta.json` would pair wrongly.
  - **Requiring HTTPS in the docs alone:** a host misconfiguration then silently drops crisis recall to the CNN's.

  The handoff keeps "serve over HTTPS" as advice either way.

**Q3. Held-out reuse rule.** The held-out users (112 positive, 40 supportive) have scored the CAPS CNN retrain and the MiniLM head (4 runs each). This plan is their third use.
- The recipe is pre-registered here from CV on training users (F1, F4).
- The script reads the held-out file for scoring and as a near-duplicate pool only, as `crisis_head.py` does.
- It scores the 4 pre-declared runs once each; s13 is the run that ships.
- Nothing is re-tuned after the held-out numbers are seen. A failed recipe is recorded as failed. Any new recipe needs new held-out data or explicit acceptance by CAPS of a fourth use.
- Task 5 appends the burn to `CRISIS_DATA_PROTOCOL.md` ("held-out uses: 1 CNN retrain, 2 MiniLM head, 3 tf-idf head").
- The full union's held-out recall cannot fall below the signed union's 0.982. Every user the signed union flags is still flagged at the same threshold, because the MiniLM member is the same signed file. So the gate's recall evidence is unchanged in kind. The new information is the fallback state's held-out recall, which the gate does not check.
- **CAPS needs to know.** They sign the served crisis model (any served crisis change needs a new `signoff:` line, `final.py:366`). The packet states:
  - the third use of the held-out set;
  - the probe exposure (F4);
  - the new false-alarm profile;
  - the `lmao` weight (F7).

**Q4. Ordering in `classify.js`.**
- `createClassifier` resolves after `meta.json` and `crisis.onnx` validate, as today.
- In the background it starts `crisis-tfidf.json`, then the emotion side as today. The SHA-256 of `crisis.onnx` is computed once and shared by both pairing checks.
- `classify`:
  - runs the CNN first under the `CRISIS_MS` race, unchanged;
  - an invalid CNN result → `null`;
  - then the tf-idf head (synchronous, about 0.05 ms measured on a 5× larger model) when it has paired and the raw text has tokens;
  - then the emotion side as today.
- `crisisScore = max(c, t ?? 0, h ?? 0)`, never below the CNN. A tf-idf failure (load, parse, pairing, a bad value) warns once without text and leaves the CNN, plus the MiniLM head when ready.
- The contract and `route.js` are unchanged.

**Q5. Gate.**
- The gate scores whatever `[crisis] checkpoint` names. After Task 9 that is `crisis-union.json`, and `report()` scores the full union as shipped: `max(CNN, tfidf′, MiniLM′)` on dev, test, the probe and the held-out users.
- `crisis_recall`: **predicted** pass, because the union catches a superset of what the signed union catches (LB ≥ 0.937).
- `crisis_probe_flag_rate`: **predicted** pass at about 3–4%, against 2.7% today and a bar of 10% (F1 last row).
- `crisis_signoff`: blocked until CAPS adds `signoff: crisis-model <sha256(crisis-union.json)>` (`final.py:366-367`). Without that line, `ready` is false.
- The freeze tag is `exp-freeze-11`. No `final.py` change is needed.

## Risk checklist

1. **Served-file privacy: risk.**
   - New served bytes: `crisis-tfidf.json` (terms, idf, one coefficient row, intercept, threshold, `crisisOnnxSha256`), `meta.crisisTfidf`, and `sha256.js`.
   - Terms are word 1–2-grams and char 2–5-grams that occur in ≥ 3 non-Reddit training rows. These include bigrams of team-written seed rows and Claude-written augment rows; `crisis.onnx` already serves their unigrams.
   - Guards (Task 6): `test_served_bundle_has_no_paths_users_or_text` extended to the new file, and `test_crisis_tfidf_vocab_has_no_reddit_only_terms`. The second checks every served term against the analyzer n-grams of seed train, augment and GoEmotions train, with no Reddit data needed.
2. **Trust boundaries: risk.**
   - Python: `load_union` checks keys, format, the CNN and MiniLM file shas, the frozen-protocol encoder pin (via `load_head`), the vocab and coefficient lengths, finite values within ±1000, the analyzers allowed, threshold equals the CNN's dev rule, and a bias-only score below the threshold (Task 3 tests).
   - Browser: `crisis-tfidf.json` must have format `tfidf_lr/1`, labels `["crisis"]`, block shapes, finite bounded numbers, a bias-only score below `meta.crisisThreshold`, threshold equality, and the sha equal to `crisis.onnx`'s. Each failure is fed by a test in Task 7 and ends in the CNN alone, never a quiet wrong score. A missing or bad `crisis.onnx` still ends in `null`.
3. **Shortcuts and eval independence: risk.**
   - No data rows are added.
   - Domain shortcut: supportive FPR 0.63–0.70 for the fallback and 0.83–0.86 for the full union in CV (F1). That is the same register shortcut CAPS accepted for MiniLM, and it is restated.
   - Token shortcut: `lmao` (F7) goes to CAPS. Register tokens are not top-weighted (F7).
   - Train/test overlap: the vocabulary fit and training drop char-TF-IDF-cosine ≥ 0.6 near-duplicates of held-out posts, seed dev/test and `crisis_test_*` (reusing `crisis_head.training_set`). CV drops cross-fold near-duplicates.
   - Same-author caveat, unchanged: Claude-written augment rows against Claude-written `crisis_test_*`, so slang recall 1.0 is an upper bound. The probe is team-written and never crisis training. The cand-t75 vectorizer, which had seen the probe texts, is no longer used.
   - Regressions this change can cause are false alarms only, because recall is a max. Probe, sad, masked, team-test negatives and supportive FPR are all reported (Task 5).
4. **Freeze and append-only: risk** (owner action).
   - Frozen paths touched: `qexp/crisis.py`, `qexp/browser.py`, `scripts/crisis_head.py`, `scripts/crisis_tfidf_head.py` (new), `scripts/package_handoff.py`, `web/src/{classify,tfidf}.js`, `web/src/sha256.js` (new), `web/test/*` (including the regenerated `fixtures-encoder-head/`), `experiments/CRISIS_DATA_PROTOCOL.md`, `experiments/protocol.toml` (`[crisis] checkpoint`, `[freeze] tag`).
   - Unfrozen: `tests/`.
   - Append-only: `experiments/final/caps-signoff.md` (CAPS line, appended by the owner).
   - Regenerated: `experiments/final/{crisis-report,production-gate,quiz-effect}.json`.
   - Outside the root: `docs/q1-model-handoff.md`.
   - No data rows are edited or retired.
   - The owner: cuts the branch, relays the CAPS line, sets `[freeze] tag = "exp-freeze-11"`, commits, and runs `git tag exp-freeze-11` (Task 9).
5. **Variance: risk, measured for CV.**
   - 3 seeds + 1 shuffled order (F1). Bnr's verdicts hold across the spread: fallback LB 0.830–0.865 (all ≥ 0.80); probe 2.5–2.7%; bias-only score below the cutoff in all 4 runs.
   - S0 and C were rejected because their probe conclusion flips within the spread.
   - The held-out run repeats all 4 runs (Task 5).
6. **Stale state: risk.**
   - (a) `fixtures-encoder-head/` is regenerated in Task 6. Its fixed-name encoder bytes are **predicted** unchanged (deterministic export, plan 2026-12-24 P3), checked by `git status`.
   - (b) `quiz-effect.json` `bundle_sha256` goes stale on any rebuild (`final.py:380`). Task 9 re-records parity.
   - (c) `crisis-report.json` must be regenerated for the union, or `crisis_signoff` blocks (`final.py:363`).
   - (d) A cached old `meta.json` (no `crisisTfidf`) runs CNN plus MiniLM as today. A cached old `crisis-tfidf.json` next to a new `crisis.onnx` fails pairing and runs the CNN alone. The handoff keeps `no-cache` for fixed names.
   - (e) A `crisis_head.py` re-run would unlink the union's pinned MiniLM file. Guarded in Task 4.
   - (f) `package_handoff.py` packs only `[crisis] checkpoint`. Task 9 adds the pinned members.
   - (g) Old `checkpoints/crisis_tfidf/<run>/` files are unlinked per run before writing, as `crisis_head.py:288-289` does.
7. **Fail-safe: risk.**
   - Every new load, parse, pairing or score failure leaves the CNN, plus MiniLM when ready, with one textless warning (Task 7). Crisis-side failures still return `null` (`classify.js:107`, `:116-118`). Crisis-first order and `CRISIS_MS` are unchanged.
   - Side by side (Task 5): shipped CNN held-out recall 0.518 / LB 0.426; signed union 0.982 / 0.937; candidate fallback and full union are reported per run.
   - `no_regression` (the candidate loses no positive that either the shipped CNN or the signed union catches) is checked per run and true by construction.
8. **Browser cost: risk.**
   - +≈ 0.82 MB raw / ≈ 0.23 MB gzip (F5, prototype); `meta.json` +≈ 22 B (**predicted**).
   - Parse and build **predicted** under 20 ms (F6 measured 18 ms for a file 5× larger).
   - Per call: one extra tf-idf score, about 0.05 ms (F6).
   - SHA-256: 5.8 ms with `crypto.subtle`, 72–88 ms pure JS on HTTP only (F6).
   - Parity target 1e-4. The reached value is measured in Task 8 (**predicted** about 1e-6: the same `score_exported` / `tfidf.js` math that reached 7.9e-7 for emotion, plan 2026-12-24 P5).

---

## Phase A: candidate (branch; nothing served or gated changes)

### Task 1: SHA-256 without `crypto.subtle`

**Files:** `model/web/src/sha256.js` (new; the prototype is `js/sha256.mjs`), `model/web/src/classify.js` (a `digest(bytes)` helper: `crypto.subtle` when present, else `sha256hex`; memoized per classifier and used by `headPairs`), tests `model/web/test/sha256.test.js` (new) and `model/web/test/classify.test.js`.

- [x] **Step 1: failing tests.**
  - `sha256.test.js`: equals `createHash('sha256')` for `''`, `'abc'`, lengths 55, 56, 64 and 1000, and the fixture `crisis.onnx` bytes.
  - `classify.test.js` `it.runIf(head)('pairs the encoder head without crypto.subtle')`: `vi.stubGlobal('crypto', { getRandomValues: crypto.getRandomValues.bind(crypto) })`, then `ready(c)`, then `wins[0]` scores `e.crisis` within `tol`, with 0 warnings.
- [x] **Step 2: run** `cd /Users/larrywang/umich-wellness-mproduct/model/web && npx vitest run test/sha256.test.js test/classify.test.js`. Expected (**predicted**): `sha256.test.js` fails to import, and the new classify test fails because `headPairs` throws (`classify.js:30`).
- [x] **Step 3: implement. Step 4: re-run.** Expected (**predicted**): all pass.
- [x] **Step 5: commit** `feat(web): pair the crisis head without crypto.subtle (pure-JS SHA-256 fallback)`.

### Task 2: `createTfidf` accepts a one-label doc

**Files:** `model/web/src/tfidf.js` (`createTfidf(doc, n = 7)`: label, intercept and coef counts must equal `n`), test `model/web/test/tfidf.test.js`.

- [x] **Step 1: failing tests.** A crafted 1-label doc (two blocks, three terms each, known idf, coef and intercept): `createTfidf(doc, 1).predict(t)` equals the hand-computed sigmoid within 1e-12 for 3 texts, including one with no known n-gram (expected `sigmoid(intercept)`). `createTfidf(doc)` throws `need 7 labels`.
- [x] **Step 2: run** `cd /Users/larrywang/umich-wellness-mproduct/model/web && npx vitest run test/tfidf.test.js`. Expected (**predicted**): the 1-label test fails at `tfidf.js:42`.
- [x] **Step 3–4: implement; re-run.** Expected (**predicted**): all pass.
- [x] **Step 5: commit** `feat(web): createTfidf scores docs with any declared label count`.

### Task 3: Union checkpoint format and three-way scoring

**Files:** `model/qexp/crisis.py`, test `model/tests/test_qexp_crisis.py`.

**Invariant:**
- `crisis-union.json` = `{format: "crisis_union/1", cnn, cnn_sha256, threshold, minilm, minilm_sha256, tfidf: {format: "tfidf_lr/1", labels: ["crisis"], space, blocks, coef: [[…]], intercept: [b′], head_cutoff}}`. `blocks` has the `export_tfidf` shape; `b′` is the shifted bias.
- `load_union(protocol, path)` → `(cnn model, vocab, minilm head, tfidf doc)`, or `ValueError` before anything is scored or written. It raises on:
  - any extra or missing key, or a wrong format;
  - a CNN or MiniLM sha mismatch (MiniLM through `load_head`, which also checks the encoder pin and the CNN);
  - a threshold that is not the CNN's dev rule, or that differs from the MiniLM head's;
  - a coef length different from the total term count, or an idf length different from a block's term count;
  - a non-finite value or one outside ±1000;
  - an analyzer other than `word` / `char_wb`;
  - `sigmoid(b′) >= threshold`.
- `report()` dispatches on `format` (head → as today; union → `load_union`). It scores `max(cnn, sigmoid(minilm z), score_exported(tfidf))`, with 0 for no-token text. It adds `members.tfidf = {cutoff, min_dev_positive}` on the head's own scale.

- [x] **Step 1: failing tests** (reuse the fixture CNN and the existing head fixtures in `test_qexp_crisis.py`, and a 2-block tiny tf-idf doc):
  - `test_union_refuses` parametrized over each refusal above: raises `ValueError`, and `final_dir` holds no `crisis-report.json`;
  - `test_union_scores_max_of_three`: on 6 texts, the report's dev scores equal `max` of the three hand-computed members;
  - `test_union_no_token_text_scores_zero`;
  - `test_head_reports_unchanged`: an existing `crisis-head.json` gives a byte-identical report.
- [x] **Step 2: run** `cd /Users/larrywang/umich-wellness-mproduct/model && .venv/bin/python -m pytest -q tests/test_qexp_crisis.py`. Expected (**predicted**): the new tests fail (no `load_union`), and existing tests pass.
- [x] **Step 3–4: implement; re-run.** Expected (**predicted**): all pass.
- [x] **Step 5: commit** `feat(crisis): crisis_union/1 checkpoint: CNN or MiniLM head or tf-idf head, members pinned by sha`.

### Task 4: `scripts/crisis_tfidf_head.py` (pre-registered recipe)

**Files:** `model/scripts/crisis_tfidf_head.py` (new; imports from `crisis_head` / `crisis_retrain` as `crisis_head.py` imports from `crisis_retrain`), `model/scripts/crisis_head.py` (guard), tests `model/tests/test_crisis_tfidf_head.py` (new) and `model/tests/test_crisis_head.py`.

**Pre-registered recipe (Bnr; F1, F4). Fixed before the held-out run and not changed after it:**
- **Inputs and pins:** the same input checks as `crisis_head.py:186-217`: dirs outside the repo, both shas pinned, the held-out users equal the split's, `--out` not inside a data dir.
- **Training set:** singles and Reddit bags from `crisis_head.training_singles` and `training_set`. The pool includes held-out posts, used as a near-duplicate filter only.
- **Vocabulary:** `FeatureUnion(word TfidfVectorizer(ngram_range=(1,2)), char_wb TfidfVectorizer(ngram_range=(2,5)))`, `sublinear_tf=True`, `min_df=3`, sklearn defaults otherwise. It is fit on the singles' text only, never on Reddit posts.
- **Head:** a MIL max-pooled logistic unit on the sparse rows. Init uniform ±1/√D; Adam lr 1e-2, weight decay 1e-4; 64 bags per batch; ≤ 200 epochs; patience 10 on seed-dev BCE; best state restored. The prototype is `train_sparse` in `cv_probe.py`.
- **Cutoff and export:** idf and coef rounded to 7 decimals, then every score from `score_exported` on that doc. Cutoff `c_t` = `crisis_threshold` on seed dev (no-token text → 0). `b′ = b − logit(c_t) + logit(0.44)`. The run fails if `sigmoid(b′) >= 0.44`.
- **Runs:** seeds 13, 14, 15 and 13 shuffled; s13 is the run that ships.
- **Per run it writes:** `crisis-union.json` (pinning `checkpoints/crisis.pt` and `checkpoints/crisis_minilm/s13/crisis-head.json`), then `report()` with a `final_dir` override, then `production_gate`, then `result.json`.
- **`result.json` records:**
  - the fallback state (CNN ∪ tf-idf) on the held-out group: recall, Wilson CI, misses, FPR;
  - probe, sad and masked rates for both states;
  - `no_regression`: against the shipped CNN for the fallback, and against the signed union for the full union, on the CAPS-view tests and the held-out users;
  - CV for both states;
  - counts.
- **Summary and verdict:** `summary.json` holds the min–max of each, under `min_max` keys that include `fallback_recall`, `fallback_recall_lower_bound`, `recall`, `recall_lower_bound`, `probe`, `sad_fpr` and `masked_fpr`. The verdict rule is pre-registered in Task 5.
- **Exit code:** 0 only if every run passes `crisis_recall` and `crisis_probe_flag_rate`, has `no_regression` true, and has a bias-only score below the threshold.
- **`--out` guard:** `--out` defaults to `checkpoints/crisis_tfidf`. The script refuses an `--out` that is, or contains, the `[crisis] checkpoint` or any file it pins.
- **`crisis_head.py` guard:** extend the guard at `crisis_head.py:186-188`. When `[crisis] checkpoint` is a union, also refuse an `--out` that contains its `minilm` path.

- [x] **Step 1: failing tests** (mirror `tests/test_crisis_head.py`; synthetic converted and held-out files in `tmp_path`, `_embed` stubbed):
  - `test_refuses_dirs_inside_the_repo`, `test_refuses_changed_converted_or_heldout_file`, `test_refuses_out_holding_a_pinned_file`;
  - `test_vocab_fit_on_non_reddit_text_only`: a token present only in synthetic Reddit posts is absent from the union's `tfidf.blocks` terms;
  - `test_union_never_loses_a_cnn_or_signed_union_catch`;
  - `test_bias_only_at_or_above_threshold_fails_the_run`;
  - `test_end_to_end_numbers_only_and_never_writes_heldout`: no row text, group id or data path in any written file; held-out mtime and sha unchanged.
  - In `test_crisis_head.py`: `test_refuses_out_holding_the_union_minilm_member`.
- [x] **Step 2: run** `cd /Users/larrywang/umich-wellness-mproduct/model && .venv/bin/python -m pytest -q tests/test_crisis_tfidf_head.py tests/test_crisis_head.py`. Expected (**predicted**): the new tests fail (no script; the guard only checks `[crisis] checkpoint`), and the existing ones pass.
- [x] **Step 3–4: implement; re-run.** Expected (**predicted**): all pass.
- [x] **Step 5: commit** `feat(crisis): tf-idf crisis head candidate (non-Reddit vocabulary, MIL), OR-ed with the CNN and the signed MiniLM head`.

### Task 5: The one held-out run, recorded

- [x] **Step 1: verify inputs.** `shasum -a 256 "$HOME/data/reddit-cssrs/converted/crisis.csv" "$HOME/data/reddit-cssrs/heldout/crisis.csv" /Users/larrywang/umich-wellness-mproduct/model/checkpoints/crisis_minilm/s13/crisis-head.json`. Expected (**measured** today): `7593f71c…2606`, `57809eeb…f2f9`, `d191f1ba…dc39`. Stop on any difference.
- [x] **Step 2: run once.** `cd /Users/larrywang/umich-wellness-mproduct/model && HF_HUB_OFFLINE=1 PYTHONPATH=. .venv/bin/python scripts/crisis_tfidf_head.py "$HOME/data/reddit-cssrs/converted" "$HOME/data/reddit-cssrs/heldout"; echo "exit $?"`
  - Expected runtime (**predicted**): under 15 minutes. The CV and full fits for all 4 runs, including MiniLM embeddings, took 168 s in `cv_probe3.py`; scoring the held-out users adds about one MiniLM pass per run (2026-12-23 plan F3: about 15 s per 5,400 texts) plus the near-duplicate pass.
  - Expected values (**predicted**):
    - full-union held-out recall ≥ 0.982 and LB ≥ 0.937 in every run (superset of the signed union);
    - full-union probe 3–4%;
    - `no_regression` true;
    - fallback held-out recall clearly above the CNN's 0.518. Its LB is uncertain: MiniLM's CV LB under-predicted its held-out LB, and 112 held-out positives give a wider interval than 168, so it is predicted only to lie above 0.608, the shipped CNN's upper CI.
  - Exit code: predicted 0.
- [x] **Step 3: pre-registered verdict** (written before Step 2 runs, in the commit message of Task 4):
  - **ship-eligible (owner, 2026-12-24: CAPS's bar):** exit 0, and the fallback's own held-out Wilson LB ≥ 0.80 in all 4 runs, with the full union passing the gate and `no_regression` true;
  - **otherwise:** recorded as failed, not re-tuned (Q3), and nothing is promoted.
- [x] **Step 4: record.** Append a section to `model/experiments/CRISIS_DATA_PROTOCOL.md`: "tf-idf crisis head, 2026-12-2x (candidate, not promoted)". It contains:
  - the recipe and the selection disclosure (F4);
  - the CV table (F1);
  - the held-out table: shipped CNN, signed union, fallback and full union, min–max over 4 runs;
  - the line "held-out uses: 1 CNN retrain (2026-12-23), 2 MiniLM head (2026-12-23), 3 tf-idf head (this run); a fourth needs new held-out data or explicit CAPS acceptance";
  - the `lmao` flag (F7).
- [x] **Step 5: CAPS packet.** In the commit message, list for the owner to relay: the s13 `crisis-union.json` sha, the side-by-side table, the false-alarm deltas (probe, sad, masked, supportive), the third held-out use, the probe exposure, `lmao`, and the line CAPS would add.
- [x] **Step 6: check.** `cd /Users/larrywang/umich-wellness-mproduct/model && .venv/bin/python -c "import json;s=json.load(open('checkpoints/crisis_tfidf/summary.json'));print(s['exit_code'],s['runs'],s['min_max']['fallback_recall_lower_bound'],s['min_max']['probe'])" && git diff --stat -- web/public experiments/final`. Expected: the numbers above; no diff under `experiments/final`; `web/public` is gitignored and unchanged.
- [x] **Step 7: commit** `exp(crisis): tf-idf crisis head scored once on held-out users (third use, recorded)`.

### Task 6: Export `crisis-tfidf.json`; fixtures; served-file checks

**Files:** `model/qexp/browser.py` (`write_bundle(..., crisis_tfidf=None)`; `bundle()` passes it when the checkpoint is a union; `fixture_bundle_encoder_head` fits a tiny tf-idf crisis head on `FIXTURE_CRISIS_SEED` with `LogisticRegression`, shifted the same way), regenerated `model/web/test/fixtures-encoder-head/*`, test `model/tests/test_qexp_browser.py`.

**Invariant:**
- `crisis-tfidf.json` = the union's `tfidf` doc minus `head_cutoff`, plus `pair: {threshold, crisisOnnxSha256}`, written compact.
- `meta.crisisTfidf = true`.
- Each parity row gains `crisisEarly = max(crisis CNN, tf-idf′)` (CNN alone for no-token text); `crisis` becomes the max of all three.
- Export raises when:
  - the tf-idf head's threshold differs from the bundle's;
  - `sigmoid(intercept) >= threshold`;
  - the exported tf-idf′ drifts from `score_exported` by more than `parity_tolerance/10`.
- `crisis-tfidf.json` is in `written`, and the stale loop removes it from a bundle without a union.

- [x] **Step 1: failing tests:**
  - `test_tfidf_crisis_bundle_files_and_meta`;
  - `test_tfidf_crisis_refuses_threshold_mismatch_and_bias_only_flag`;
  - `test_bundle_without_union_removes_stale_crisis_tfidf`;
  - `test_served_bundle_has_no_paths_users_or_text`, now also covering `crisis-tfidf.json`;
  - `test_crisis_tfidf_vocab_has_no_reddit_only_terms`: skipped when `web/public/crisis-tfidf.json` or `.cache/train.tsv` is missing. Otherwise every served term must occur among the matching analyzer's n-grams of `data/crisis_seed.csv` train, `data/augment/crisis_*.csv` and GoEmotions `train.tsv`. `crisis_head.training_singles` samples its negatives from that file, so the set is a superset of the fit text.
- [x] **Step 2: run** `cd /Users/larrywang/umich-wellness-mproduct/model && .venv/bin/python -m pytest -q tests/test_qexp_browser.py`. Expected (**predicted**): the 3 new export tests fail; the scan tests pass or skip (the file does not exist yet).
- [x] **Step 3: implement**, then regenerate the fixtures: `HF_HUB_OFFLINE=1 .venv/bin/python -m qexp.browser fixture`.
- [x] **Step 4: run** `.venv/bin/python -m pytest -q && git status --porcelain web/test`. Expected (**predicted**): all pass. Only `web/test/fixtures-encoder-head/{meta.json,parity.json,crisis-tfidf.json}` change; the fixed-name encoder and the other fixture dirs are byte-identical (deterministic export).
- [x] **Step 5: commit** `feat(browser): export the tf-idf crisis head as crisis-tfidf.json, paired to crisis.onnx`.

### Task 7: `classify.js` loads and scores the tf-idf crisis head

**Files:** `model/web/src/classify.js`, test `model/web/test/classify.test.js`.

**Invariant:**
- `meta.crisisTfidf` absent → off.
- Anything other than `true` → warn once and off.
- `true` → after `crisis.onnx` validates, `loadJson('crisis-tfidf.json')` runs in the background, before `loadEmotion` is called. Validation: `createTfidf(doc, 1)` shapes; every idf, coef and intercept finite and within ±1000; `pair` exactly `{threshold, crisisOnnxSha256}`; `pair.threshold === meta.crisisThreshold`; `sigmoid(intercept) < meta.crisisThreshold`; `pair.crisisOnnxSha256 === await digest(cb)` (Task 1 helper, shared with `headPairs`).
- On success `tfc = (s) => model.predict(s)[0]`.
- In `classify`, after the CNN check at `:107`: `t = tfc && tokenize(s).length ? tfc(s) : null`. A throw, or a value outside [0, 1] or non-finite, warns once, sets `tfc = null`, and `t = null`.
- `crisisScore = Math.max(c[0], t ?? 0, h === null ? 0 : h[0])`.

- [x] **Step 1: failing tests** (run on every bundle with `meta.crisisTfidf`; `early = (e) => e.crisisEarly ?? cnn(e)`):
  - `'scores max(CNN, tf-idf head) while the encoder is not ready'`: the encoder load hangs; every parity text's `crisisScore` is within `tol` of `early(e)`; 0 warnings.
  - `'never scores below the CNN'`: after `ready`, every parity text has `crisisScore >= e.crisisCnn - tol`.
  - `'falls back to the CNN alone when crisis-tfidf.json does not pair or is malformed'`. Cases:
    - threshold 0.45;
    - sha off by one digit;
    - coef one short;
    - a coef of `1e9`;
    - a string idf;
    - labels `['crisis','x']`;
    - an extra `pair` key;
    - `intercept` with `sigmoid ≥ threshold`;
    - a 404;
    - `meta.crisisTfidf: 'yes'`.

    With the encoder hanging, the text where tf-idf decides scores `cnn(e)`, with one warning, and the warning text does not contain the answer.
  - `'treats a bad tf-idf value as a tf-idf failure'`: `predict` is stubbed to return `[NaN]`, `[1.5]` or `[]`, and the score is `cnn(e)` or the CNN plus MiniLM.
  - Existing tests where the encoder fails or hangs but the tf-idf file loads now expect `early(e)`. Those where `crisis-tfidf.json` itself fails expect `cnn(e)`.
- [x] **Step 2: run** `cd /Users/larrywang/umich-wellness-mproduct/model/web && npx vitest run`. Expected (**predicted**): the new tests fail on `fixtures-encoder-head`; the other fixture dirs pass.
- [x] **Step 3–4: implement; re-run.** Expected (**predicted**): all pass.
- [x] **Step 5: commit** `feat(web): crisis = max(CNN, tf-idf head, MiniLM head when ready); tf-idf loads right after crisis.onnx`.

### Task 8: Candidate bundle in the scratchpad; parity and cost

- [x] **Step 1: record.** `cd /Users/larrywang/umich-wellness-mproduct/model && shasum -a 256 web/public/* > /private/tmp/claude-501/s/082386693297/scratchpad/better-crisis-fallback/public-pre.sha`
- [x] **Step 2: build into the scratchpad** (protocol dict override; `resolve()` keeps absolute paths, `qexp/protocol.py:27-28`):
  `HF_HUB_OFFLINE=1 .venv/bin/python -c "from qexp.protocol import load_protocol; from qexp.browser import bundle; p=load_protocol(); q={**p,'crisis':{**p['crisis'],'checkpoint':'checkpoints/crisis_tfidf/s13/crisis-union.json'},'final_dir':'checkpoints/crisis_tfidf/s13','browser':{**p['browser'],'bundle_dir':'/private/tmp/claude-501/s/082386693297/scratchpad/better-crisis-fallback/cand-bundle'}}; print(sorted(bundle('cand-t75', q)))"`
  Expected (**predicted**): the same file list as today, plus `crisis-tfidf.json`.
- [x] **Step 3: parity.** `cd web && QCNN_BUNDLE_DIR=/private/tmp/claude-501/s/082386693297/scratchpad/better-crisis-fallback/cand-bundle npx vitest run 2>&1 | grep -E "Tests |Test Files"`. Expected (**predicted**): all pass.
- [x] **Step 4: cost.** Use `reach.mjs` from the 2026-12-24 plan's scratchpad, extended to print the time to tf-idf pairing and max |Δ crisisEarly|. Expected (**predicted**): `crisis-tfidf.json` ≈ 0.82 MB raw / 0.23 MB gzip; tf-idf paired within about 50 ms of crisis ready on this Mac; max |Δ| ≤ 1e-5.
- [x] **Step 5: served bundle untouched.** `shasum -a 256 -c /private/tmp/claude-501/s/082386693297/scratchpad/better-crisis-fallback/public-pre.sha`. Expected: every line `OK`.

## Phase B: promotion (only after CAPS signs)

### Task 9: Promote under `exp-freeze-11`

- [x] **Step 1: precondition.** `cd /Users/larrywang/umich-wellness-mproduct/model && grep -c "^signoff: crisis-model $(shasum -a 256 checkpoints/crisis_tfidf/s13/crisis-union.json | cut -d' ' -f1)$" experiments/final/caps-signoff.md`. Expected: `1`. Stop at `0`.
- [x] **Step 2: point the gate.** Set `[crisis] checkpoint = "checkpoints/crisis_tfidf/s13/crisis-union.json"` with the comment "CNN or tf-idf head or MiniLM head (members pinned); CAPS-signed 2026-12-2x".
- [x] **Step 3: report.** `HF_HUB_OFFLINE=1 .venv/bin/python -m qexp.crisis --external "$HOME/data/reddit-cssrs/heldout" > /dev/null && cmp experiments/final/crisis-report.json checkpoints/crisis_tfidf/s13/crisis-report.json && echo identical`. Expected (**predicted**: same `report()` on the same inputs): `identical`. This rescoring is not a new use of the held-out set: it is the same model and the same numbers.
- [x] **Step 4: bundle and parity.** `HF_HUB_OFFLINE=1 .venv/bin/python -m qexp.browser parity cand-t75 | .venv/bin/python -c "import json,sys;r=json.load(sys.stdin);print(r['status'],sorted(r['bundle_sha256']))"`. Expected (**predicted**): `pass`, today's 8 files plus `crisis-tfidf.json`. `crisis.onnx` and the encoder are byte-identical to today's.
- [x] **Step 5: package.** In `scripts/package_handoff.py`, pack every file a union pins (`cnn`, `minilm`) next to `[crisis] checkpoint`. Add the test `test_weights_include_union_members` to `tests/test_package_handoff.py`. Run `.venv/bin/python -m pytest -q tests/test_package_handoff.py`. Expected (**predicted**): the new test fails before the change and passes after.
- [x] **Step 6: handoff** (`docs/q1-model-handoff.md`):
  - Status box step 2: the crisis model is now CNN or tf-idf head or MiniLM head, CAPS-signed on the new date.
  - The `:40` paragraph: before the encoder loads, when it fails, and on HTTP, crisis comes from the CNN plus the tf-idf head, with held-out recall from Task 5 instead of 0.52. HTTPS is still advised.
  - Hosting table: `crisis-tfidf.json` with its measured sizes, `no-cache`.
  - Updated false-alarm numbers.

  Check: `cd /Users/larrywang/umich-wellness-mproduct && grep -c "crisis-tfidf.json" docs/q1-model-handoff.md`. Expected ≥ 2.
- [x] **Step 7: tests.** `cd /Users/larrywang/umich-wellness-mproduct/model && .venv/bin/python -m pytest -q && cd web && npx vitest run && QCNN_BUNDLE_DIR=public npx vitest run`. Expected (**predicted**): all pass.
- [x] **Step 8 (owner):** merge the branch, set `[freeze] tag = "exp-freeze-11"`, extending the comment with `exp-freeze-11: tf-idf crisis head (early fallback) in a CAPS-signed crisis union; pure-JS SHA-256 pairing`. Commit, `git tag exp-freeze-11`, then `.venv/bin/python -c "from qexp.protocol import load_protocol, check_frozen; check_frozen(load_protocol())"`. Expected: no output.
- [x] **Step 9: final gate.** `.venv/bin/python -m qexp.final gate > /dev/null; .venv/bin/python -c "import json;g=json.load(open('experiments/final/production-gate.json'));print({k:(v if k in ('ready','waivers') else v['status']) for k,v in g.items()})"`. Expected (**predicted**, `final.py:216-221`, `:334`, `:355`, `:371`, `:389`, `:392`):
  - `crisis_recall`, `crisis_probe_flag_rate`, `crisis_signoff`, `browser_parity` and `protocol_frozen` `pass`;
  - `crisis_fpr` `report`;
  - the 7 emotion and ranking checks `waived`;
  - `ready` `True`.

  Commit `exp: gate after exp-freeze-11 (tf-idf crisis fallback promoted, CAPS-signed)`.

## Decisions not settled from the code

1. **Branching.** Tasks 1–8 change frozen paths, and the gate on `feat/q1-cnn-classifier` (`ready: true` today) would block `protocol_frozen` from the first commit until a tag. This plan assumes a branch (for example `feat/crisis-tfidf-fallback`) merged in Task 9. The alternative is to land on the launch branch and accept `ready: false` until `exp-freeze-11`. Owner's call.
2. **Fallback verdict thresholds (Task 5 step 3).** "Ship-eligible" uses LB > 0.608 (beats the CNN alone beyond its interval), not CAPS's 0.80. The fallback is not a gated state. Whether CAPS wants 0.80 for it too is CAPS's call, and it must be fixed before the held-out run.
3. **Plain HTTP.** The pure-JS SHA-256 (Task 1) is recommended because a misconfigured host otherwise silently drops crisis recall. If the owner confirms that the host is HTTPS-only, Task 1 could be dropped and the handoff would state HTTPS as required. The host is not known from the repo (the handoff only names Vercel as an example, `:112`).
4. **`lmao` weight (F7).** Whether CAPS wants a masked-laughter check before signing. This plan only reports it.
5. **Selection on the probe (F4).** The planner saw the gate's probe rates while choosing the variant. The stated rule picks the same variant without them, but CAPS should hear about it.
6. **`scripts/package_handoff.py`** was not committed when this plan was written (the main session's work). Task 9 step 5 assumes it has landed with `WEIGHTS` and `[crisis] checkpoint` packing as read at `:27-28` and `:63-64`.
