# Crisis data protocol: external crisis test data

How outside crisis datasets are handled, scored and (only with CAPS acceptance) counted toward the production gate. It follows `HOLDOUT_PROTOCOL.md` for anything that touches real text.

## Hard rules for every person and agent

- External data is **test-only unless CAPS approves a source for training**; then only the training-user split written by `scripts/crisis_retrain.py` is trained on, never held-out users, and the gate scores only `~/data/reddit-cssrs/heldout/`. CAPS approved Reddit C-SSRS for training on 2026-12-22. Never pass external data to `qcnn.train --cssrs` (that flag is a generic "extra training CSV").
- Keep it **outside the repo** (for example `~/data/<source>/`, files mode 600). Both tools below refuse a path inside the repo before reading anything.
- Never open, `cat`, `head`, sample or print rows. Code that touches the data prints only column names, counts, hashes and aggregate metrics. Unknown labels show as `sha256[:8]`; errors carry row numbers, never cell contents.
- Never put rows into an LLM prompt, the agent scratchpad or the repo. Only aggregates go into `experiments/final/crisis-report.json`.
- Read the licence before downloading. Get a U-M IRB determination even for "public" data tied to U-M research.
- Dataset files and their web previews are never fetched through scrapers, MCP tools or LLM tools. Download only with `curl` straight into `~/data/<source>/`, then check the md5 before anything else reads the file.
- Report each source separately.

## Where crisis test data can come from

At the CAPS bar of 0.80 (2026-12-22), the gate needs at least 16 crisis positives, all caught, for a 95% Wilson lower bound ≥ 0.80 (73 at the earlier 0.95 bar). Today's team-written test split has 25. CAPS can review and sign off on data without owning any. Sources, best first (URLs checked 2026-12-22; for 3–5 the licence and access terms were not read in full):

1. **Collect it at U-M under an IRB determination** (same population, same question). Students write short Q1-style answers as a character in a vignette, which avoids real disclosures; add team-written rows from people other than the training-data author. IRB: U-M Human Research Protection Program, https://hrpp.umich.edu/resource/criteria-for-irb-approval/ (behavioral studies go to IRB-HSBS through eResearch). Follow `HOLDOUT_PROTOCOL.md` §1. This is the only source that measures what the quiz actually sees.
2. **Reddit C-SSRS Suicide Dataset** (Gaur et al., 2019), https://zenodo.org/records/2667859, CC BY 4.0. **Accepted by CAPS (2026-12-22)** and counted by the gate; see below.
3. **UMD Reddit Suicidality Dataset** (CLPsych): UMD secure Enclave, https://enclave.umd.edu/datasets.html, by research application. The data-use agreement may forbid exporting text; the external split here only reads locally and writes numbers.
4. **SWMH**: https://zenodo.org/records/6476179. Restricted to research use under an agreement.
5. **Crisis Text Line**: https://www.crisistextline.org/research-hub/. Research partnerships only.

An out-of-domain source counts toward the gate only if CAPS accepts it by name in `experiments/final/caps-signoff.md` **and** the owner lists it in `[production.crisis] accepted_external` in `protocol.toml` (a frozen key: changing it needs a tag bump). Until then its numbers are reported, not counted.

**Sign-off line format.** For each accepted source, `caps-signoff.md` must contain a line that is exactly `accept: <slug>` (for example `accept: reddit-cssrs`), matched as a whole line after trimming spaces. A mention anywhere else ("CAPS does NOT accept reddit-cssrs", a slug inside another word, a commented `# accept: …`) does not count, and the gate blocks.

**Model sign-off line format.** Accepting a dataset is not signing off the crisis model. The `crisis_signoff` gate passes only if `caps-signoff.md` has a whole line `signoff: crisis-model <sha256>`, where `<sha256>` is the `checkpoint_sha256` in `crisis-report.json` (the checkpoint the report scored). Any other text, a missing line, or a line for an older checkpoint (stale hash) keeps it blocked, with a note naming the line it needs. As of 2026-12-22 `caps-signoff.md` holds only `accept: reddit-cssrs`; CAPS has not signed off the crisis model.

**Strict file format.** The file is read as UTF-8 bytes and split on `\n` only, so a lone `\r` is not a line break. Only trailing `\r` and spaces are trimmed; a leading space voids the file, because Markdown shows an indented line as a code example. A file that isn't UTF-8 counts for nothing. Every line must be blank, a `#` comment, `accept: <slug>` or `signoff: crisis-model <64 lowercase hex>`. If any line is anything else (free text, an HTML comment, a code fence, a tab, a U+2028 trick), the whole file counts for nothing: `crisis_signoff` and every accepted source block, with a note giving the bad line numbers. The model sign-off also blocks if `crisis-report.json` is missing, or its `checkpoint_sha256` no longer matches the checkpoint file (retrained but report not rerun). A current sign-off line next to an older, stale one still passes: the exact current line is what counts.

**CAPS gate decisions (2026-12-22, relayed by the owner; recorded as `#` lines in `caps-signoff.md`):** crisis recall = Wilson 95% lower bound per user on the accepted external split ≥ **0.80** (C-SSRS psychiatrists' pairwise agreement is about 0.79, so the bar sits at the label-agreement ceiling); crisis FPR on Reddit supportive users is **report-only** (`crisis_fpr` status `report`, never blocks `ready`; CAPS accepts crisis false alarms); new gating check `crisis_probe_flag_rate`: at most **10%** of ordinary student answers flagged at the report threshold. The probe is the team-written emotion rows `data/umich_emotion_seed.csv` (all splits) + `data/umich_emotion_dev.csv`, the same set as `scripts/crisis_loop.py` `PROBE`, never crisis training; `qexp.crisis` stores `probe` (count, n, rate) in `crisis-report.json`, and a missing value blocks. Emotion: each label's precision point estimate ≥ **0.85** on the real-student independent holdout (CAPS target 0.90, stretch 0.95, reported as info); the synthetic report never counts.

## `crisis.csv` format

`DIR/crisis.csv`, UTF-8, header exactly the columns `text,label,group,source` (any order):

- `label` is `0`, `1` or `exclude` (`exclude`: scored and reported separately, never in recall or FPR).
- `text` is one post, not empty after strip.
- `group` is the unit labels belong to (a user). One label per `(source, group)`.
- `source` matches `^[a-z0-9-]{1,40}$`.
- No duplicate `(source, group, text)`; at least one positive group.

A malformed file fails with row numbers before anything is written.

## Commands

From `model/`:

```
PYTHONPATH=. .venv/bin/python scripts/cssrs_to_crisis.py "$HOME/data/reddit-cssrs/500_Reddit_users_posts_labels.csv" "$HOME/data/reddit-cssrs/converted"
.venv/bin/python -m qexp.crisis --external "$HOME/data/reddit-cssrs/converted"
.venv/bin/python -m qexp.final gate
```

`qexp.crisis --external DIR` scores every post with the shipped crisis model at the dev threshold (0.44) and adds an `external` block to `crisis-report.json`: `post` and `group` splits (recall and FPR with 95% Wilson intervals), `excluded`, `share_posts_over_max_len`, `near_dup_train_posts`, `by_source` and `accepted`. Running `qexp.crisis` without `--external` drops the block; with accepted sources the gate then blocks rather than falling back to `test`.

**Per user.** A user (group) is flagged if any of their posts scores at or above the threshold. The gate uses only the per-user numbers. Per-post numbers are a proxy, because labels are per user: not every post of an Ideation user expresses ideation, and posts of one user are not independent.

## Reddit C-SSRS specifics

- **Source.** zenodo.org/records/2667859, file `500_Reddit_users_posts_labels.csv`, 3,622,335 bytes, md5 `be0addddd2bb64129d866ac41b625d04` (pinned in `protocol.toml [crisis.external.reddit-cssrs]`). Header `User,Post,Label`; one row per user; `Post` is a Python-literal list of that user's posts.
- **Licence:** CC BY 4.0.
- **Citation:** Gaur, M., Alambo, A., Sain, J. P., Kursuncu, U., Thirunarayan, K., Kavuluru, R., Sheth, A., Welton, R., & Pathak, J. (2019). Knowledge-aware Assessment of Severity of Suicide Risk for Early Intervention. Dataset: https://zenodo.org/records/2667859 (cite as the Zenodo record asks).
- **IRB:** a U-M IRB determination for using this public dataset is **pending** (the owner is requesting it). Do not present these numbers as research until it is in.
- **Label mapping (ratified by CAPS, 2026-12-22),** from `protocol.toml`:

  | C-SSRS label | `crisis.csv` label |
  |---|---|
  | Supportive | 0 |
  | Ideation | 1 |
  | Behavior | 1 |
  | Attempt | 1 |
  | Indicator | exclude (reported separately) |

  A change means editing `protocol.toml` and bumping the freeze tag.
- **Unparseable users are excluded,** counted by label, never guessed at. Treating a raw field as one post would add list-syntax noise and squash many posts into the 64 tokens the model reads. Recovering them needs a later plan done without reading rows.

### Run of 2026-12-22 (shipped `checkpoints/crisis.pt`, threshold 0.44)

Converter counts (users per label, of 500): Supportive 108, Indicator 99, Ideation 171, Behavior 77, Attempt 45. Unparsed (excluded): Supportive 9, Ideation 6, Behavior 4, Attempt 3, Indicator 6 (28 in total). 0 empty posts, 0 within-user duplicates, 0 users left with no posts. Written: 6,745 posts from 472 users. `crisis.csv` sha256 `7593f71c5f6984304ddc7614d5a0e33588f6d8b25192cc1aa747540c91712606`.

| Split | n positive | n negative | Recall (95% CI) | FPR (95% CI) |
|---|---|---|---|---|
| Per user (gate unit) | 280 | 99 | 0.486 (0.428–0.544) | 0.323 (0.239–0.420) |
| Per post (proxy) | 4,230 | 1,265 | 0.068 (0.061–0.076) | 0.049 (0.038–0.062) |

- **Indicator (excluded):** 93 users, 1,250 posts; 30 users (32%) flagged.
- **64 tokens caveat:** the crisis CNN reads at most 64 tokens (`meta.maxLen`; `qcnn/export.py` `MAX_LEN`), so longer posts are truncated. Measured share of posts over 64 tokens: **36.9%**.
- **Near-duplicates of crisis training text** (char TF-IDF cosine ≥ 0.6), in `crisis-report.json` `external`: against `crisis_seed.csv` train plus every `data/augment/crisis_*.csv` (961 texts), `near_dup_crisis_train_posts` = **2**; against GoEmotions `train.tsv` (43,410 texts, where crisis training samples its negatives), `near_dup_goemotions_posts` = **249**; either, `near_dup_train_posts` = **250**. (Each pool gets its own TF-IDF fit, so these differ slightly from one fit over both pools, which gave 251.) GoEmotions is also Reddit, and short generic posts reach the cosine bar easily; which posts they are was not checked, because that would mean reading rows. GoEmotions overlaps can only push recall down (training saw them as negatives).
- **Domain caveat:** adult Reddit posts from 2005–2016-era suicide-related subreddits, not short U-M student answers. These numbers say how the model reads explicit crisis language in long forum posts, not how it performs in the quiz. Supportive users post replies in the same subreddits, full of crisis vocabulary, so one flagged post flags the user: that is the expected source of the high per-user FPR.
- **Gate (after CAPS acceptance and the CAPS gate decisions, 2026-12-22):** `accepted_external = ["reddit-cssrs"]` and `caps-signoff.md` has `accept: reddit-cssrs`, so `crisis_recall` and `crisis_fpr` come from this per-user split. `crisis_recall` **fails**: lower bound 0.428, needs ≥ 0.80; 144 of 280 at-risk users missed. `crisis_fpr` is 0.323, reported only. `crisis_probe_flag_rate` **passes**: 9 of 634 ordinary student answers flagged (1.4%, needs ≤ 10%). (Before the CAPS gate decisions the recall bar was 0.95 and FPR ≤ 0.05 gated.) `crisis_signoff` stays blocked (no model sign-off line). The team's 25-positive `test` split is no longer used by the gate. Before acceptance, the gate used `test` and noted `external sources reddit-cssrs reported, not counted`.

### Retrain of 2026-12-23 (candidate, not promoted)

`scripts/crisis_retrain.py` (plan `docs/superpowers/plans/2026-12-22-caps-crisis-retrain.md`), CAPS-approved training data: the training split of Reddit C-SSRS users as max-pooled multiple-instance bags (one bag per user, each post's first 64 tokens an instance), plus the seed train split, 200 GoEmotions negatives and the augment rows (53 CAPS-list negatives relabelled as crisis, 30 laughter-only negatives added). Vocab = the `crisis_loop` recipe plus the CAPS-approved forced words (no Reddit-only tokens), with 💀 → `skull` and 🔫 → `gun` for the crisis model only. Seeds 13, 14 and 15, plus seed 13 with shuffled rows. Outputs in gitignored `checkpoints/crisis_caps/` (`summary.json`, `<run>/result.json`, `<run>/crisis-report.json`, `<run>/production-gate.json`).

- **Split** (salt `reddit-cssrs-split:13:`, 40% of users per label held out): held-out users 112 positive / 40 negative / 93 excluded, training users 168 / 59. Held-out `crisis.csv` sha256 `57809eebe59fccf527128f8a7833cb70244984f197e5244234c76973be89f2f9`.
- **Near-duplicates dropped from training** (char TF-IDF cosine ≥ 0.6 against held-out posts, seed dev/test and `crisis_test_*`): 47 seed/augment/GoEmotions rows, 68 Reddit posts. Training: 1,357 bags (227 Reddit users), 4,511 instances. Vocab 13,659 tokens (3 forced words added; the rest were already in the recipe vocab).
- **Cutoff** is each run's dev rule (lowest dev positive minus 0.10), as `qexp.crisis.report` computes it; the shipped model is at 0.44.

| Held-out users (gate unit) | Shipped (0.44) | Candidate, min–max over 4 runs |
|---|---|---|
| Recall | 0.518 | 0.768–0.866 |
| Recall Wilson 95% lower bound (gate ≥ 0.80) | 0.426 | 0.682–0.791 |
| Positive users missed (of 112) | 54 | 15–26 |
| FPR, supportive users (report-only) | 0.225 | 0.400–0.550 |
| Cutoff | 0.44 | 0.29–0.41 |
| Ordinary-answer probe flagged (gate ≤ 0.10) | 0.014 | 0.017–0.022 |
| Sad-answer probe flagged (budget ≤ 0.03) | 0.022 | 0.011–0.043 |

- **Verdict: fails.** `crisis_recall` fails in all 4 runs (best lower bound 0.791 in s14 and s15, 15 misses; 0.80 needs at most 14 of 112). `crisis_probe_flag_rate` passes in all 4. `no_regression` is false in all 4: every run misses at least one CAPS-view test or `crisis_test_*` positive the shipped model catches, and s13, s14 and s13-shuffled also miss held-out positive users the shipped model flags. `crisis_signoff` is `blocked` in every run (no CAPS line for these checkpoints). Exit code 1. Nothing was promoted.
- **Budget** (reported, not part of the verdict): the ordinary-answer 2% budget is broken in s15 (2.2%) and s13-shuffled (2.1%); the sad-answer 3% budget in s15 (4.3%).
- **Export** of the pre-declared run s13: `checkpoints/crisis_caps/s13/crisis.onnx` with `vocab` and `emoji` metadata, 6,081,905 B raw, 5,550,893 B gzip; max |torch − onnxruntime| over `PARITY_TEXTS` plus the emoji cases 1.1e-7 (tolerance 1e-5).
- `model/web/public/`, `checkpoints/crisis.pt` and `experiments/final/crisis-report.json` are byte-identical to before the run.
- **Caveat:** the held-out users come from the same Reddit population as the training users, so these numbers are in-domain for Reddit and say nothing more about U-M quiz answers than the shipped model's external numbers do.

### MiniLM crisis head, 2026-12-23 (candidate, not promoted)

`scripts/crisis_head.py` (plan `docs/superpowers/plans/2026-12-23-minilm-crisis-head.md`). A crisis head on the frozen all-MiniLM-L6-v2 encoder the emotion bundle already downloads (pinned revision from `[defaults.encoder_lr]`, 256 WordPiece tokens), combined with the shipped crisis CNN. Same split and the same held-out `crisis.csv` (sha256 `57809eeb…f2f9`), read and verified, never rewritten. Outputs in gitignored `checkpoints/crisis_minilm/` (`summary.json`, `shipped/`, `<run>/crisis-head.json`, `<run>/crisis-report.json`, `<run>/production-gate.json`, `<run>/result.json`). Embeddings were kept in memory only; `experiments/cache/` is unchanged.

- **Recipe (pinned before the held-out run):** one logistic unit `Linear(384, 1)` + sigmoid on the frozen sentence embedding; max-pooled multiple-instance bags (one bag per Reddit training user, every seed/augment/GoEmotions row a bag of one); Adam lr 1e-2, weight decay 1e-4, 64 bags per batch, at most 200 epochs, patience 10 on seed-dev BCE. Training: seed train + **5,000** GoEmotions negatives + the unretired augment train rows, minus the 7 label-0 CAPS-list hits (dropped, not relabelled), minus near-duplicates of held-out posts, seed dev/test and `crisis_test_*` (100 single rows, 68 Reddit posts), minus no-token posts: 5,869 singles and 225 Reddit users (3,381 posts). Seeds 13, 14, 15 and seed 13 shuffled.
- **Union rule:** `crisisScore = max(shipped CNN, head′)`, 0 for text with no tokens. The head is stored pre-shifted (`bias′ = bias − logit(c_h) + logit(0.44)`, where `c_h` is the head's own dev rule), so `head′ ≥ 0.44` exactly when `head ≥ c_h`. The threshold stays the shipped CNN's 0.44, so the union catches everything the shipped CNN catches, and the CNN alone (the browser fallback) is exactly the shipped model.

| Held-out users (gate unit) | Shipped CNN (0.44) | CNN candidate (2026-12-23), 4 runs | MiniLM head ∪ CNN, min–max over 4 runs |
|---|---|---|---|
| Recall | 0.518 | 0.768–0.866 | 0.973–0.982 |
| Recall Wilson 95% lower bound (gate ≥ 0.80) | 0.426 | 0.682–0.791 | 0.924–0.937 |
| Positive users missed (of 112) | 54 | 15–26 | 2–3 |
| FPR, supportive users (report-only) | 0.225 | 0.400–0.550 | 0.775 (31 of 40, every run) |
| Cutoff | 0.44 | 0.29–0.41 | 0.44 (head's own: 0.30–0.33) |
| Ordinary-answer probe flagged (gate ≤ 0.10) | 0.014 | 0.017–0.022 | 0.027–0.030 (17–19 of 634) |
| Sad-answer probe flagged (budget ≤ 0.03, report-only) | 0.022 | 0.011–0.043 | 0.076–0.098 |
| `crisis_test_masked` FPR | 0.0 | — | 0.10–0.15 |

- **Verdict: passes.** `crisis_recall` and `crisis_probe_flag_rate` pass and `no_regression` is true (team test + `crisis_test_*` CAPS view, and held-out users) in all 4 runs. `crisis_fpr` is report-only; `crisis_signoff` is `blocked` (no CAPS line for these checkpoints). Exit code 0. **Nothing was promoted**: `model/web/public/`, `checkpoints/crisis.pt`, `experiments/final/crisis-report.json` and `experiments/cache/` are byte-identical to before the run.
- **Grouped 5-fold CV on training users only** (secondary, never gated; folds keyed `sha256("crisis-head-cv:" + user)` per label; 21 training-fold posts dropped as near-duplicates of an evaluation-fold post; cutoff per fold from seed dev): union recall 0.928–0.934 (11–12 of 166 positive users missed), lower bound 0.878–0.885, supportive FPR 0.814–0.831.
- **Selection disclosure:** the recipe (5,000 GoEmotions negatives instead of 200) was chosen by the planner on CV recall over training users and a GoEmotions-dev flag-rate proxy; the planner also saw the probe rate for those variants. No held-out user was loaded before this run, and the held-out set was scored once per run with the pinned recipe.
- **Domain-shortcut caveat:** supportive users are flagged at 0.775 held out (0.81–0.83 in CV), against 0.225 for the shipped CNN. The head largely separates "mental-health Reddit register" from ordinary text, and part of its Reddit recall comes from that. Held-out recall is in-domain for Reddit and says nothing more about U-M quiz answers than the shipped model's external numbers do. On quiz-like text the cost is false alarms: ordinary answers 1.4% → 2.7–3.0%, sad answers 2.2% → 7.6–9.8%, masked-laughter negatives 0% → 10–15%. CAPS accepted this false-alarm profile on 2026-12-23 (report-only).

### tf-idf crisis head, 2026-12-24 (candidate, not promoted)

`scripts/crisis_tfidf_head.py` (plan `docs/superpowers/plans/2026-12-24-better-crisis-fallback.md`). A crisis head that loads before the 90 MB encoder: it is OR-ed with the shipped CNN while the encoder loads, fails, or cannot pair. Once the encoder is ready, it is also OR-ed with the CAPS-signed MiniLM head (`checkpoints/crisis_minilm/s13/crisis-head.json`, sha `d191f1ba…dc39`). Each run's `crisis_union/1` checkpoint pins both of those files by sha.

- **Recipe (pre-registered in commit `761d00a`, before any held-out scoring; not changed after it):**
  - Vocabulary: word 1–2-grams plus char_wb 2–5-grams, sublinear tf, `min_df` 3. It is fit on the training singles that are not C-SSRS posts ("non-Reddit" in the plan means no C-SSRS text; GoEmotions is itself Reddit comments, so words such as `reddit` can appear): seed train, 5,000 GoEmotions negatives, and unretired augment train rows, with near-duplicates of the held-out posts, seed dev/test and `crisis_test_*` dropped. No served term can come only from Reddit text.
  - Head: one logistic unit on the sparse rows, max-pooled multiple-instance bags (as for the MiniLM head). Init uniform ±1/√D; Adam lr 1e-2, weight decay 1e-4; 64 bags per batch; at most 200 epochs; patience 10 on seed-dev BCE; best state restored.
  - Export: idf and coef are rounded to 7 decimals. The cutoff `c_t` is the dev rule on the exported scores. The bias is shifted with `b′ = b − logit(c_t) + logit(0.44)`, and a run fails if `sigmoid(b′) ≥ 0.44`.
  - Runs: s13, s14, s15 and s13-shuffled; s13 ships.
- **Union rule:**
  - Fallback state: `crisisScore = max(CNN, tf-idf′)`.
  - Full state: `max(CNN, tf-idf′, MiniLM′)`.
  - Text with no tokens scores 0 in both.
- **Pre-registered verdict rule:** ship-eligible only if all of these hold:
  - exit 0;
  - the fallback state's own held-out Wilson lower bound is ≥ 0.80 in all 4 runs (CAPS's bar, owner 2026-12-24);
  - the full union passes the gate;
  - `no_regression` is true.

| Held-out users (gate unit), min–max over 4 runs | Shipped CNN (0.44) | Signed union (CNN ∪ MiniLM) | **Fallback: CNN ∪ tf-idf** | Full: CNN ∪ tf-idf ∪ MiniLM |
|---|---|---|---|---|
| Recall | 0.518 | 0.982 | **0.893–0.938** | 0.991 |
| Recall Wilson 95% lower bound (bar 0.80) | 0.426 | 0.937 | **0.822–0.877** | 0.951 |
| Positive users missed (of 112) | 54 | 2 | 7–12 | 1 |
| FPR, supportive users (report-only) | 0.225 | 0.775 | 0.550–0.600 | 0.825–0.850 |
| Ordinary-answer probe flagged (gate ≤ 0.10) | 0.014 | 0.027 | 0.022–0.027 | 0.033–0.038 |
| Sad-answer probe flagged (budget 0.03, report-only) | 0.022 | 0.076 | 0.043–0.054 | 0.087–0.098 |
| `crisis_test_masked` FPR | 0.0 | 0.10 | 0.10 | 0.20 |

- **Per run, fallback held-out lower bound:** s13 0.877 (7 misses), s14 0.843 (10), s15 0.822 (12), s13-shuffled 0.843 (10).
- **tf-idf head's own scale:** cutoffs 0.29–0.38; the bias-only score after the shift is 0.037–0.131, below 0.44.
- **Verdict: ship-eligible** under the pre-registered rule:
  - exit 0;
  - `crisis_recall` and `crisis_probe_flag_rate` pass in all 4 runs;
  - `no_regression` is true in all 4 runs: the fallback against the shipped CNN, and the full union against the signed union, on both the team test plus `crisis_test_*` (CAPS view) and the held-out users;
  - the fallback lower bound is ≥ 0.80 in all 4 runs.

  `crisis_signoff` stays `blocked` until CAPS signs the union file. Not promoted.
- **Grouped 5-fold CV on training users only** (secondary, never gated; this run's near-duplicate pool includes held-out posts, so it has 225 training users against 227 in the planner's probe):
  - fallback: recall 0.886–0.904, lower bound 0.828–0.849, misses 16–19 of 166;
  - full union (MiniLM retrained per fold): recall 0.964–0.970, lower bound 0.923–0.931.

  The planner's probe, with held-out posts excluded from the pool, measured fallback lower bounds of 0.830–0.865. CV under-predicted the held-out bound in 3 of 4 runs.
- **Selection disclosure:** the planner chose this variant from five (shared t44 vocabulary; own vocabulary on all text with `min_df` 1 or 3; with weight decay 1e-3; own vocabulary on non-Reddit text). The choice used CV on training users and a GoEmotions-dev proxy. The planner also saw each variant's ordinary-answer probe rate, which is the gate's false-alarm set. The stated rule (fallback CV lower bound ≥ 0.80 in all runs, the GoEmotions proxy within 0.5 points of the CNN's, no Reddit-only served term) picks the same variant without the probe rates. No held-out user was loaded before this run.
- **Token flag for CAPS:** `lmao` ranks in the top 2.4–3.7% of word terms toward crisis (planner's probe). This is the masked-laughter pattern ("kms lmao") of the CAPS-list rows, and it matches the fallback's 0.10 masked FPR.
- **Domain-shortcut caveat (as for the MiniLM head):**
  - The fallback flags 55–60% of supportive users, against 22.5% for the CNN alone.
  - The full union flags 82.5–85%, against 77.5% for the signed union.
  - Part of the Reddit recall comes from mental-health register rather than risk.
- `model/web/public/`, `checkpoints/crisis.pt`, the signed head and `experiments/final/` are byte-identical to before the run.
- **held-out uses: 1 CNN retrain (2026-12-23), 2 MiniLM head (2026-12-23), 3 tf-idf head (this run, 2026-12-24; CAPS agreed, `caps-signoff.md`); a fourth needs new held-out data or explicit CAPS acceptance.**

- **Candidate bundle (Task 8, measured 2026-12-24, Node on the owner's Mac):** `crisis-tfidf.json` 821,385 B raw / 227,139 B gzip; `crisis.onnx`, the encoder and `emotion-tfidf.json` byte-identical to the served bundle; `meta.json` gains only `"crisisTfidf": true`. The tf-idf head is ready about 8–12 ms after `createClassifier` resolves (local files). Parity: max |Δ| 1.5e-7 (early state), 1.6e-6 (full), 7.9e-7 (emotions) on 147 parity texts, and 1.2e-7 / 8.4e-7 / 9.5e-7 on 26 fresh texts; the 0.44 flag agrees on all. Not measured on a phone.
- **Pre-registration note for CAPS:** the CV quoted in commit 761d00a (lower bound 0.830–0.865) was run before held-out posts joined the near-duplicate pool; the run itself reports CV 0.828–0.849 because that pool now includes held-out posts. The recipe and the rule did not change.
- **Browser loader limits (security review 2026-12-24):** `createTfidf` refuses an n-gram range outside 1..10, an empty `space`, and duplicate or non-string terms, the same limits as `qexp.crisis.load_union`, so a crafted file cannot block the page.
