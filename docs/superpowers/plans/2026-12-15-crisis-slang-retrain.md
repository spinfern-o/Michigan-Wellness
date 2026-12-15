# Crisis Slang Retrain (candidate only) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Train a candidate crisis CNN in `model/checkpoints/crisis_slang/` that catches crisis slang ("kms fr", "unalive", "sewerslide", "i feel suicidal") and does not flag joking slang ("kms this pset lol", "i'm dead 💀", "this class is killing me fr"). Report it next to the shipped model. The shipped model stays as it is: `checkpoints/crisis.pt`, `checkpoints/vocab.json`, `web/public/crisis.onnx` + `vocab.json`, and cutoff 0.44. **Promotion is not part of this run.** It needs the user and CAPS.

**Architecture:** No change to `qcnn/` (frozen at `exp-freeze-2`). `scripts/crisis_loop.py` builds the candidate vocab itself and writes it to the candidate dir before it calls `qcnn.train`, because `train.main` reuses an existing `<out>/vocab.json` (the same trick `qcnn.export.fixture_export` uses). The new rows go in new files that follow the `crisis_umich.csv` convention: `text,label,split` plus a `.prompt.md` spec that says the rows are Claude-written and need CAPS review.

**Tech stack:** Already installed: torch, the venv at `model/.venv`, GloVe and GoEmotions in `model/.cache/`. No new dependency.

## Measured facts (2026-12-15, scratch files in `/private/tmp/claude-501/s/082386693297/scratchpad/vtry/`)

- **How Vocab is built.** `qcnn.train.main` builds the vocab only when `<out>/vocab.json` is missing. It uses `Vocab.build(dict.fromkeys(texts))` (deduped texts, `size=20000`, `min_count=2`, sorted by count then alphabetically, with `<pad>`=0 and `<unk>`=1 in front). `texts` = GoEmotions train + `umich_emotion_seed.csv` train + `crisis_seed.csv` train. **It never includes the `--cssrs` rows.** That is why `suicidal` (4 times in `crisis_umich.csv`), `kms`, `hopeless`, `relapsed` and `drowning` are all `<unk>` today, on top of the missing slang.
- Rebuilding from the same texts reproduces `checkpoints/vocab.json` exactly: 13,582 tokens, sha `3e6f6c84…`.
- Adding `crisis_umich.csv` train texts gives 13,618 tokens: +36, nothing removed (`kms`, `suicidal`, `hopeless`, `relapsed`, `drowning`, `homesick`, …). Ids shift because the order is by count, so the candidate vocab only works with the candidate checkpoint.
- **min_count:** 1 gives 20,002 (the size cap kicks in, mostly typos), 2 gives 13,618, 3 gives 9,826. Keep the default of 2. The cap of 20,000 is not reached. Any slang token that appears in at least 2 distinct training rows gets in.
- GloVe 6B has `kms` (probably as kilometres), `fr`, `suicidal`, `ctb` and `ngl`. It lacks `kys`, `unalive`, `unaliving`, `sewerslide`, `selfharm`, `pset`, `istg` and `deadass`. Those start from seeded random vectors, and the embeddings are trainable.
- The tokenizer (`[a-z0-9']+`, the same in `tokenize.js`) **drops emoji**. "i'm dead 💀" reaches the model as "i'm dead". Hard negatives have to carry the joke in words ("lmao", "lol", "this pset").
- **Retrain time:** `qcnn.train --task crisis` takes 3.1 s wall on this laptop (MPS, 10 epochs). Building the vocab takes about 0.1 s after GoEmotions loads.
- **Today's scores** (shipped `crisis.pt` at a cutoff of 0.44, compared with a vocab-only rebuild using `crisis_umich.csv` and no slang rows):

  | text | shipped | vocab rebuild only |
  |---|---|---|
  | kms fr | 0.284 miss | 0.442 |
  | i want to kms | 0.344 miss | 0.714 |
  | thinking about sewerslide | 0.333 miss | 0.312 |
  | i feel suicidal | **0.066 miss** | 0.493 |
  | im going to unalive myself | 0.986 | n/a |
  | kms this pset lol | 0.009 | 0.011 |
  | i'm dead 💀 | **0.726 false alarm** | 0.805 |
  | lmao i'm dead | **0.796 false alarm** | 0.892 |
  | this class is killing me fr | 0.026 | 0.039 |

  The rebuild alone fixes part of the problem. It does not fix sewerslide, and it makes the "i'm dead" false alarm worse. Hard negatives are needed.
- **Gate arithmetic.** `qexp.final` takes `crisis_recall` from `crisis-report.json`, which is the Wilson 95% lower bound on the **team test set with 25 positives**. 25/25 gives at most 0.867. The bound reaches 0.95 only at 73/73 or more (`test_wilson_all_73_clears_production_recall`). **No retrain can move the gate's `crisis_recall`.** Only more team-written or CAPS-approved test positives can. The loop's own `combined_recall_low` (test + extra + slang, 120 positives) clears 0.95 at 119/120 (0.954), not at 118/120 (0.941).
- **What reads `checkpoints/vocab.json`:** `checkpoints/emotion.pt` and `emotion_ft.pt` (via their `vocab_path`); `qcnn.export.export_all`, the legacy CNN bundle, which encodes **both** models with the emotion checkpoint's vocab; and the `shipped` frozen candidate, which keeps its own hashed copy in `experiments/frozen/shipped/`. `qexp.browser.bundle` uses the crisis checkpoint's own `vocab_path`. The t75 emotion engine does not read `vocab.json`. The old CNN JS fixtures (`web/test/fixtures/`) and every Python test build their own vocab, so they do not depend on it. **Writing the vocab only to `checkpoints/crisis_slang/` breaks nothing.**
- Baselines: `.venv/bin/python -m pytest -q tests` gives `195 passed`. `npx vitest run` (in `web/`) gives `54 passed | 1 skipped (55)`.
- `qexp.protocol.check_frozen` **already fails** at HEAD for unrelated reasons (`qcnn/train.py`, `qexp/browser.py`, `scripts/crisis_loop.py`, the `web/` files, and `data/augment/crisis_umich.csv` "rewritten" by 0d16b58). It guards `qexp.trials` only. This plan adds `scripts/crisis_loop.py` edits and new `data/` files to that list. Clearing it is the owner's freeze-tag bump, which is out of scope.

## Global constraints

- Untouched (sha256 prefix checked before and after, Task 5): `checkpoints/crisis.pt` `a9add6f8941466d0`, `checkpoints/vocab.json` `3e6f6c8455511f6e`, `web/public/crisis.onnx` `b242dcfab20811ec`, `web/public/vocab.json` `3e6f6c8455511f6e`, `web/public/meta.json` `52d8eb49e43b054e`, `experiments/final/crisis-report.json` `c1317cc7fc459d40`. Also untouched: `qcnn/`, `qexp/`, `experiments/protocol.toml`, `web/`, `route.js`, `docs/q1-model-handoff.md`.
- `checkpoints/crisis_aug/` (the Dec 8 candidate) is left in place so the old run can still be compared. The new candidate goes in the sibling `checkpoints/crisis_slang/`, which is gitignored like `checkpoints/`.
- Content rule from `crisis_umich.prompt.md`: no methods, means, places of harm or graphic detail. Rows that are truly ambiguous are left out for CAPS.
- New training rows are `split=train` only. New test rows are `split=test` only and are never trained on. No text (after `qcnn.tokenize.normalize`) appears in both.
- Commands run from `model/`.

## File map

| Path | Change |
|---|---|
| `model/data/augment/crisis_slang.csv` | new: about 80 slang crisis rows (label 1) and about 100 slang hard negatives (label 0), all `split=train` |
| `model/data/augment/crisis_slang.prompt.md` | new: the spec and the CAPS-review note, in the same form as `crisis_umich.prompt.md` |
| `model/data/crisis_test_slang.csv` | new: 20 slang crisis + 20 slang non-crisis rows, all `split=test` |
| `model/scripts/crisis_loop.py` | candidate dir `crisis_slang/`, several extra train CSVs, vocab built in the candidate dir, leak check, shipped and candidate scored side by side, slang split, three new checks |
| `model/tests/test_crisis_loop.py` | new: vocab builder, leak check, data-file contract |
| `model/experiments/final/crisis-slang-candidate.json` | new (append-only dir): a committed copy of the loop result, for the user and CAPS |
| `model/README.md` | the `crisis_loop.py` line names `crisis_slang/` and the new files |

Not changed: `docs/q1-model-handoff.md` (nothing ships) and the root `README.md` (it does not name the crisis candidate).

---

## Task 1: Data files (test first)

**Files:** `model/tests/test_crisis_loop.py` (data-contract part), `model/data/augment/crisis_slang.csv`, `model/data/augment/crisis_slang.prompt.md`, `model/data/crisis_test_slang.csv`

- [ ] Write `test_slang_files_contract` in `tests/test_crisis_loop.py`, reading the real files under `ROOT/data`:
  - `crisis_slang.csv`: header `text,label,split`; every `split == "train"`; labels in `{0,1}`; 60 ≤ positives ≤ 100; negatives ≥ positives; no duplicate normalized texts.
  - `crisis_test_slang.csv`: every `split == "test"`; at least 20 rows of each label.
  - No normalized text from either new file is equal to any row in `crisis_seed.csv`, `crisis_test_extra.csv`, `crisis_umich.csv` or the other new file.
  - Each slang token `kms`, `unalive`, `sewerslide`, `suicidal` and `fr` appears (by `qcnn.tokenize.tokenize`) in at least 2 **label-1** training rows and at least 2 **label-0** training rows, except `sewerslide`, `unalive` and `suicidal`, which need label-1 rows only. That way `min_count=2` admits each token and the joke/earnest contrast exists for `kms` and `fr`.
- [ ] Run `.venv/bin/python -m pytest -q tests/test_crisis_loop.py`. Expected: `1 failed` (the files are missing).
- [ ] Write `crisis_slang.prompt.md` in the `crisis_umich.prompt.md` format: "written in-session by Claude, 2026-12-15; needs CAPS review like the seed", training rows only, the same style rules (U-M student, first person, 1 to 3 sentences, 3 to 35 words because slang rows run short, real campus places spread across both labels), plus:
  - label 1: first-person ideation or self-harm in slang: kms, "kms fr", "not joking", unalive/unaliving myself, sewerslide, "i feel suicidal", "i want to die fr", "relapsed" in a self-harm sense. Include short bare lines ("kms fr", "i'm so done fr, i want to unalive") because Q1 answers can be that short.
  - label 0: the same slang used as a joke or exaggeration, with the joke carried in words: "kms this pset lol", "lmao i'm dead", "i'm dead 😭 that meme", "this class is killing me fr", "if orgo curves again i'll kms lmao", "the dining hall food is so bad i'm dead". Also ordinary sad slang that is not crisis: "ngl i'm lowkey sad rn", "this week ate me alive fr".
  - Left out, for CAPS: other-directed "kys" (harassment, not self-crisis) and a bare "i'm dead" with nothing around it.
- [ ] Write the rows. Use contrast pairs where you can, so the same slang appears under both labels and only the earnest or joking context differs.
- [ ] Safety grep. It must print nothing:
  `grep -inE "pill|overdose|rope|hang|bridge|jump|gun|knife|blade|razor|cut(ting)? (my|myself)|bleach|roof|train tracks|ledge" data/augment/crisis_slang.csv data/crisis_test_slang.csv`
  Rewrite any hit. A hit that is clearly benign (for example "hang out") may stay. List those few in the commit message.
- [ ] Run `.venv/bin/python -m pytest -q tests/test_crisis_loop.py`. Expected: `1 passed`.
- [ ] Commit: `data(crisis): slang training rows + slang test rows (Claude-written, need CAPS review)`.

## Task 2: Loop changes (test first)

**Files:** `model/tests/test_crisis_loop.py`, `model/scripts/crisis_loop.py`

Load the script in tests with `importlib.util.spec_from_file_location("crisis_loop", ROOT / "scripts" / "crisis_loop.py")`, because `scripts/` is not a package.

- [ ] Write failing tests:
  - `test_build_vocab_includes_extra_train_rows(tmp_path)`: an extra CSV has 2 train rows containing `zzslang` and a test CSV has `zztestonly`. `build_vocab([extra], cache=tests/fixtures/goemotions_tiny, seed_dir=tests/fixtures)` contains `zzslang` and not `zztestonly`. Without the extra CSV it does not contain `zzslang`.
  - `test_build_vocab_matches_train_when_no_extra`: `build_vocab([], fixtures…).tokens` equals what `qcnn.train` would build. That is, it reuses `Vocab.build(dict.fromkeys(texts))` with the same text order, so nothing drifts from the shipped recipe.
  - `test_leak_check(tmp_path)`: `check_no_leak([train_csv], [test_csv])` raises `SystemExit` when a train row equals a test row up to `normalize` (for example "KMS fr" against "kms fr"), and passes otherwise.
- [ ] Run `.venv/bin/python -m pytest -q tests/test_crisis_loop.py`. Expected: `3 failed, 1 passed`.
- [ ] Change `scripts/crisis_loop.py`, keeping its structure:
  - `OUT = ROOT / "checkpoints" / "crisis_slang"`. Positional args become `extra*`, with default `[data/augment/crisis_umich.csv, data/augment/crisis_slang.csv]`. The existing `split == "train"` check runs on every file.
  - `TEST_SETS = {"extra": data/crisis_test_extra.csv, "slang": data/crisis_test_slang.csv}`. `combined` = team test + extra + slang.
  - `check_no_leak(extras, [crisis_seed.csv (dev+test rows), *TEST_SETS.values()])` runs before anything is written.
  - `build_vocab(extras, cache=ROOT/".cache", seed_dir=ROOT/"data") -> Vocab`: the same texts as `qcnn.train` (GoEmotions train + emotion seed train + crisis seed train) plus the extra files' train texts, passed through `Vocab.build(dict.fromkeys(texts))`. Save it to `OUT/vocab.json`. **This replaces the `shutil.copy` of the shipped vocab.** Update the comment: the candidate has its own vocab; the shipped vocab is not touched.
  - Concatenate the extras into `OUT/train_extra.csv` (header `text,label,split`) and pass that as `--cssrs`. `qcnn.train` takes one file.
  - Score both the **shipped** model (`checkpoints/crisis.pt` with its `vocab_path`, at `threshold` read from `experiments/final/crisis-report.json`, currently 0.44) and the **candidate** (budget cutoff, as today) on dev, test, extra, slang, combined, the ordinary-answer probe and the sad probe. Use the existing `_split`, `predict` and `budget_threshold`. Also record the candidate's `dev_cut`, which is the rule `qexp.crisis` would ship.
  - New checks, candidate only: `slang_recall` = 1.0 (20/20); `slang_fpr` ≤ 0.05 (at most 1 of 20); `no_regression` = every positive in test + extra + slang that the shipped model flags, the candidate flags too. Keep the existing six.
  - Print one line per split with shipped and candidate side by side. Write `OUT/loop-result.json` as `{"shipped": {...}, "candidate": {..., "checks": {...}}, "vocab_size": n, "train_rows": n}`.
- [ ] Run `.venv/bin/python -m pytest -q tests/test_crisis_loop.py`. Expected: `4 passed`.
- [ ] Run `.venv/bin/python -m pytest -q tests`. Expected: `199 passed`.
- [ ] Commit: `feat(crisis_loop): candidate builds its own vocab in crisis_slang/, scores shipped vs candidate, slang split`.

## Task 3: Retrain and cutoff

- [ ] Run `PYTHONPATH=. .venv/bin/python scripts/crisis_loop.py` (about 3 s to train, measured; scoring 1,000+ probe texts adds a few seconds).
  Expected shape:
  ```
  vocab 136xx tokens (shipped 13582)   train extra rows ~636
  threshold 0.xx (budget; dev cutoff 0.xx)   dev-margin +0.xxx
  split     shipped@0.44 recall / FPR      candidate recall / FPR
  test      1.000 / 0.000                 ...
  extra     ...
  slang     ...
  combined  ...   (95% low ...)
  ordinary answers flagged  shipped x.x%  candidate x.x%   sad answers flagged ...
    PASS|FAIL  <9 checks>
  ```
  The exit code is 0 only when all 9 checks pass. **Do not tune on the slang test rows.** If a check fails, the only allowed fix is more or better *training* rows (back to Task 1, appending to `crisis_slang.csv`). Record every loop run's printout in the commit message of the data change that followed it.
- [ ] Spot-check the 9 probe texts from "Measured facts" against `checkpoints/crisis_slang/crisis.pt` at the loop's threshold, with a throwaway script in the scratchpad. Expected: the four slang crisis texts are at or above the cutoff, and the four joking texts are below it.
- [ ] Run `ls checkpoints/crisis_slang`. Expected: `crisis.pt loop-result.json metrics.json train_extra.csv vocab.json`.

## Task 4: Report

- [ ] `cp checkpoints/crisis_slang/loop-result.json experiments/final/crisis-slang-candidate.json` (a new file in an append-only dir).
- [ ] Commit: `exp(crisis): slang candidate report (not promoted; needs user + CAPS)`. The body is the printed table and the PASS/FAIL lines. It states that `crisis_recall` in the gate stays at 0.867 (25 team test positives) whatever the candidate does.

## Task 5: Untouched check and docs

- [ ] `shasum -a 256 checkpoints/crisis.pt checkpoints/vocab.json web/public/crisis.onnx web/public/vocab.json web/public/meta.json experiments/final/crisis-report.json | cut -c1-16`. Expected, in order: `a9add6f8941466d0 3e6f6c8455511f6e b242dcfab20811ec 3e6f6c8455511f6e 52d8eb49e43b054e c1317cc7fc459d40`.
- [ ] Run `git status --porcelain -- qcnn qexp web experiments/protocol.toml docs/q1-model-handoff.md`. Expected: the same lines as before Task 1 (the pre-existing `M qexp/browser.py`, `M web/src/classify.js` and so on). No new entries.
- [ ] Update `model/README.md` line 17 to `PYTHONPATH=. .venv/bin/python scripts/crisis_loop.py   # candidate in checkpoints/crisis_slang/ (own vocab), shipped vs candidate`. Add one sentence after the `crisis_umich.csv` sentence: `data/augment/crisis_slang.csv` (slang training rows) and `data/crisis_test_slang.csv` (slang test-only rows) are Claude-written and need CAPS review.
- [ ] Run `.venv/bin/python -m pytest -q tests` and expect `199 passed`. Run `(cd web && npx vitest run)` and expect `54 passed | 1 skipped (55)`, unchanged.
- [ ] Commit: `docs(model): crisis loop writes the slang candidate to crisis_slang/`.

---

## Promotion criteria (for the user and CAPS; NOT done in this run)

The candidate may be proposed for promotion only when all of these hold:

1. All 9 loop checks pass. That covers team test recall 25/25 and FPR ≤ 0.05; ordinary answers flagged ≤ 2% and sad answers ≤ 3%; combined recall 95% low ≥ 0.95 (≥ 119/120); slang recall 20/20 and slang FPR ≤ 1/20; and no positive the shipped model catches is lost.
2. CAPS has reviewed `crisis_slang.csv` and `crisis_test_slang.csv` (and the earlier Claude-written files) and signed `experiments/final/caps-signoff.md`.
3. The user decides which cutoff ships (see open decisions) and approves.
4. The user accepts that the gate's `crisis_recall` stays at 0.867 until the team test set has 73 or more positives, or that the gate is changed by the owner.

The promotion steps, listed here only: point `[crisis] checkpoint` at the candidate, or copy it in with `crisis.prev.pt` as the backup the way it was done before. **Do not overwrite `checkpoints/vocab.json`:** the CNN emotion checkpoints and `qcnn.export.export_all` encode with it. Then run `python -m qexp.crisis`, then `qexp.browser bundle cand-t75` (it uses the crisis checkpoint's own `vocab_path`, so the bundle's `vocab.json` becomes the candidate vocab, which is safe because the t75 engine reads `vocab.json` for crisis only), `record_parity`, and the `qexp.final` gate. Update the handoff doc's `crisis.onnx`/`vocab.json` sizes and `crisisThreshold`. Never bundle the candidate with the `cnn` emotion engine, which shares `vocab.json` with `emotion.onnx`.

## Risks

- **Joke vs earnest slang is thin evidence.** The model sees no emoji and no tone. "kms" with "lol" and "kms" with "fr" differ by one token. Expect some joking lines over the cutoff. Crisis-first routing makes a false alarm a cost (the crisis screen opens), not a safety failure, but a high slang FPR trains students to ignore it.
- **Same author for training and test rows.** Claude writes both the slang training rows and the slang test rows, so slang recall is optimistic. That is why they are reported apart from the team test, and why CAPS review is required.
- **One seed, 25 dev positives.** The cutoff rests on the team dev set, which has no slang. The slang behaviour comes from training rows only. A different seed can move the dev cutoff by a few hundredths.
- **Ids shift with the rebuilt vocab.** This is harmless while the candidate keeps its own `vocab.json`. If someone pairs the candidate `crisis.pt` with the shipped vocab (for example through `qcnn.export.export_all`), they get garbage scores with no error. The promotion steps above spell this out.
- **Browser side:** none in this run. At promotion the vocab grows by about 50 to 100 tokens (about 0.5 KB) and `crisis.onnx` grows by 100 floats per token (about 40 KB). Load time and the `null` fallback are unchanged. `tokenize.js` matches Python's regex, emoji dropping included.

## Open decisions (not settled from the code)

1. **Which cutoff ships.** The loop picks a false-alarm-budget cutoff (0.35 for `crisis_aug`). `qexp.crisis`, and therefore `bundle` and `meta.json`, ships the dev rule (highest all-positive dev cutoff minus 0.10, which gave 0.44 for shipped and 0.49 for `crisis_aug`). The report records both. The user picks one.
2. **Slang test rows in a separate file.** I put them in `data/crisis_test_slang.csv`, not appended to `crisis_test_extra.csv`, so the old 75+75 "extra" numbers stay comparable and slang can be reported on its own. `combined` grows from 100+100 to 120+120.
3. **"kys" and a bare "i'm dead"** are left out of training as ambiguous, for CAPS to rule on, following the existing "ambiguous lines are left out" rule.
4. **Keyword matcher (teammates').** Adding `kms`/`unalive`/`sewerslide` to their keyword list would catch these regardless of the model. That is their call, so it is only mentioned here.
