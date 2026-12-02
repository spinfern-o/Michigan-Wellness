# Loop stopped: `stop_confirmed`

The candidate t75 passed benchmark confirmation (macro-F1 0.855 against a 0.85 target), so the loop ended with 77 of 96 trials used and 2 of 3 confirmations spent.

## Best trial

**t75** (batch 20, ensemble): an equal-weight (0.5/0.5) blend of t44 (tf-idf logistic regression trained on seed plus augment data) and t63 (encoder logistic regression, C=10), with a global threshold of 0.35. It is frozen as `cand-t75`.

- Dev (cross-fitted out-of-fold, 119 rows): macro-F1 **0.871**, 95% CI [0.816, 0.913].
- Per-label dev F1: anger 0.882, disgust 0.944, fear 0.811, joy 0.842, sadness 0.800, surprise 0.850, neutral 0.966.

## Confirmation results (synthetic benchmark, 140 rows)

| candidate | macro-F1 | result |
|---|---|---|
| cand-t72 | 0.844 | fail |
| cand-t75 | 0.855 | pass |

t75 passed on the benchmark's second use. Every score after the first use is post-selection and optimistic, so 0.855 overstates what to expect.

`final evaluate` (synthetic report, `experiments/final/synthetic-report.json`):

| model | macro-F1 | 95% CI | exact match |
|---|---|---|---|
| cand-t75 | 0.855 | [0.807, 0.894] | 0.721 |
| baseline (t01) | 0.764 | [0.700, 0.816] | 0.607 |
| shipped (t02) | 0.537 | [0.463, 0.598] | 0.300 |

Paired differences: vs baseline +0.091 [0.037, 0.149], vs shipped +0.318 [0.251, 0.394]. Surprise is the weakest benchmark label (F1 0.622, recall 0.583). Every other label scores 0.83 or higher.

This is **synthetic evidence only**. Performance on real student answers is unverified. The independent report needs a human to run `evaluate --holdout` after following `experiments/HOLDOUT_PROTOCOL.md`.

## Most common error patterns (t75 `errors.csv`, 27 of 119 dev rows wrong)

1. **Silent rows, 9 rows.** No label clears the 0.35 threshold, so the model outputs nothing. These are mostly understated or implied feelings: anger at someone's inconsiderate act stated with no anger words (3), quiet sadness or missing someone shown through a habit (2), and one row each for joy, fear, surprise and neutral. The highest probability on these rows is between 0.13 and 0.34.
2. **Wrong single label, 7 rows.** The model picks one wrong emotion. Surprise is involved in 4 of them: surprise read as disgust or sadness, and joy or fear read as surprise. This matches surprise being the weakest label on the benchmark.
3. **Joy and sadness both fire, 5 rows.** Three joy rows (family, graduating, laughing after a hard stretch) get an extra sadness label, and two sadness rows get an extra joy label. The extra label's probability is between 0.44 and 0.55. Five more rows get a different extra label: fear on 3, sadness on 1, surprise on 1. One row misses its second gold label.

## Recommendation: different training data, specifically real student answers

Linear, data and encoder tuning have all plateaued, and the ensemble gain reached its target. The remaining errors come from low-intensity, implied and mixed-emotion phrasing. More synthetic augment rows or another model family are unlikely to fix that reliably. Train and evaluate on what real students write.

1. Before shipping, collect and label the independent holdout under `HOLDOUT_PROTOCOL.md` and run `evaluate --holdout`. Both the dev set and the benchmark are synthetic, and dev is small (119 rows, CI width about 0.10).
2. If the holdout shows the same patterns, collect a separately consented and separately labeled set of real answers for training (never the holdout itself), with extra coverage of implied anger, quiet sadness and surprise. Double-annotate mixed joy/sadness answers so the multi-label convention for bittersweet text is consistent.
