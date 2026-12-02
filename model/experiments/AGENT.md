# Experiment loop playbook (one iteration)

You are the loop agent. Do **exactly one iteration** of the steps below, then stop. Run every command from `model/`. Every setting lives in `experiments/protocol.toml`: read it, never edit it.

## 1. Read the status

```
.venv/bin/python -m qexp.loop status
```

Act on `next_action`.

## 2. `propose` or `switch_category`

1. Read `experiments/runs/LEADERBOARD.md`. Then run `.venv/bin/python -m qexp.trials errors <best_trial>` and read the resulting `experiments/runs/<best_trial>/errors.csv`.
2. Append one `[[batch]]` to `experiments/trials.toml` (never edit earlier batches):
   - `id` = last batch id + 1;
   - `category` = the current category, or `next_category` from the status when `next_action` is `switch_category`;
   - `hypothesis` = one sentence drawn from the errors;
   - at most `search.batch_size` (4) `[[batch.trial]]` entries, each with a new unique `id` (`t05`, `t06`, …) and only the keys that differ from `[defaults.<family>]`.
3. Run `.venv/bin/python -m qexp.trials validate`, then commit `exp: batch N (<category>) — <hypothesis>`.
4. Run `.venv/bin/python -m qexp.trials run-batch`, then `.venv/bin/python -m qexp.trials report`, then commit `exp: batch N results` (run dirs and `LEADERBOARD.md`).

## 3. `confirm`

1. `.venv/bin/python -m qexp.final freeze <confirm_trial> cand-<confirm_trial>`, then commit `exp: freeze cand-<confirm_trial>`.
2. `.venv/bin/python -m qexp.final confirm cand-<confirm_trial>`, then commit `exp: confirm <confirm_trial>`.

`confirm` refuses uncommitted state and any trial other than `confirm_trial`. The result is a benchmark macro-F1 and pass/fail, nothing more. Don't try to learn from benchmark rows: you never see them.

## 4. `stop_*` (`stop_confirmed`, `stop_budget`, `stop_exhausted`)

1. Freeze what isn't frozen yet: the best trial as `cand-<best_trial>`, `t01` as `baseline`, and `t02` as `shipped`. Commit them (`evaluate` refuses uncommitted state).
2. Run `.venv/bin/python -m qexp.final evaluate cand-<best_trial> baseline shipped`. This writes the **synthetic** report. The independent report needs `--holdout`, which only a human passes.
3. Write `experiments/STOP.md`: the stop reason, the best dev score with its CI, the confirmation results, the 3 most common error patterns from `errors.csv`, and a recommendation (better labels, different training data, or a different model).
4. Commit `exp: stop (<reason>)` and end the loop.

## Idea menu by category

Change one thing at a time from the current best, unless the hypothesis says otherwise.

- **linear** (`tfidf_lr`): `tokenizer` sklearn→qcnn (the qcnn tokenizer matches the browser's, which a future JS port needs), `features` word/char/word+char, `word_ngram`/`char_ngram`, `C` ∈ {0.3, 1, 3, 10, 30, 100}, `class_weight` none/balanced, `estimator` logreg/linear_svc, `threshold_mode` global/per_label.
- **data**: `use_seed = false`, `goemotions_n` ∈ {2000, 10000}, or new training rows in `data/augment/<name>.csv` (header `text,labels,split`, split `train`):
  - Augment rows are written **blind**. Dispatch a subagent with only the text of `data/ANNOTATION_GUIDE.md`, the target labels, a style description (length, directness), a row count, and the instruction to use no tools and return CSV rows.
  - Save that exact prompt as `data/augment/<name>.prompt.md`.
  - Never paste or paraphrase dev text from `errors.csv` into the prompt.
  - Commit both files before the batch that uses them. The harness rejects files that nearly copy dev or benchmark rows.
- **encoder** (`encoder_lr`): `C`, `class_weight`, `threshold_mode`. The model and revision are pinned in the protocol.
- **ensemble** (`ensemble`): `members` = two or more finished trial ids (for example the best linear and the best encoder trial), `weights` summing to 1.

## Never

- Edit any path in `freeze.frozen` (protocol, AGENT.md, loop settings, `qexp/`, `qcnn/`, the data CSVs, MANIFEST, groups, `runs/baseline/`), past batches, or anything under `experiments/runs/`, `experiments/frozen/` or `experiments/final/` (the harness writes those).
- Add or change files anywhere else under `model/`. Only `experiments/trials.toml`, `data/augment/` and `experiments/STOP.md` are yours to write.
- Open `data/umich_emotion_eval.csv`, or anything outside this repo.
- Pass `--holdout`, or set any holdout location.
- Create or move tags, push, rebase, reset, restore, stash, clean, amend, check out other branches, or work on `main`.

The harness checks these against the owner's freeze tag. After a violation, `run-batch` refuses to run and git history shows what changed.
