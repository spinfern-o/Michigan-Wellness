# Q1 Emotion Classifier Experiment Spec

Provided by the project owner on 2026-12-01. The text below is reproduced verbatim. The implementation plan is `docs/superpowers/plans/2026-12-01-q1-emotion-experiments.md`. Where the plan departs from this spec, it says so and gives the reason from the repository.

## Experiment plan

| Phase | Work | Completion criterion |
|---|---|---|
| 1. Reproduce the baseline | Record the Git commit, package versions, data hashes, checkpoint hashes, random seeds, and commands. Reproduce the fine-tuned CNN with cutoff 0.20 and the word-and-character TF-IDF logistic regression model. | The experiment runner reproduces the historical 0.488 CNN and 0.685 TF-IDF macro-F1 results on the 140-row benchmark to rounding precision, or identifies the discrepancy before new trials begin. |
| 2. Audit the data | Count examples and positive labels by split. Check exact duplicates, paraphrases, and repeated scenario templates across splits. Inspect examples where the emotion is inferred from context, such as a surprising event described without any sign that the speaker felt surprised. Write down how to label those cases, mixed emotions, and neutral. | A versioned data manifest and annotation guide document what each label means, which rows are ambiguous, and how related examples are grouped. |
| 3. Build an independent final test | Collect fresh responses representative of the actual quiz, with appropriate consent and deidentification for student responses. Have two people label each response independently before seeing model predictions. Resolve disagreements and record per-label agreement. Keep responses from the same author or scenario together. Include short, indirect, mixed-emotion, and ordinary neutral answers. | Freeze the examples, gold labels, and scoring rules before final model selection. Record support for every emotion. Keep the final labels outside the experiment agent's workspace until scoring. |
| 4. Run bounded automated trials | Start with the reproducible TF-IDF model. Compare word versus character features, regularization, and global versus per-emotion thresholds. Include the existing CNN as a baseline. Use the remaining budget for a pretrained text encoder if the simpler models plateau. Fit features on training folds and select thresholds from out-of-fold predictions. | Each trial saves its configuration, thresholds, dev predictions, macro-F1, per-label precision and recall, exact matches, and average labels predicted per response. Failed trials retain their error logs. |
| 5. Freeze and evaluate one candidate | Select the candidate using the declared dev protocol. Freeze its preprocessing, weights, label order, and thresholds. Score it once on the independent holdout and compare it with the frozen TF-IDF baseline on those same responses. | Report macro-F1, per-label F1 and support, exact matches, and a 95% confidence interval. Use a paired bootstrap for the model comparison, grouping by participant when participant IDs are available. |
| 6. Check the effect on the quiz | Compare Python and browser predictions on identical inputs. Test whether the candidate's scores improve the relevance of the resources shown for representative survey answers. The current routing code uses continuous emotion scores when ranking resources, so changing a label cutoff alone can improve classifier F1 without changing the quiz results. | Record browser parity and resource-ranking results separately from classifier F1. Evaluate the crisis classifier under its own protocol. Routing code |

## How the agent should decide when to stop

I'd give the agent up to 24 trials in batches of four. As a proposed stopping rule, end the search early if the best dev macro-F1 improves by less than 0.005 in each of three consecutive batches. Set that rule before running trials. The agent can automate training, threshold selection, error summaries, and comparisons. Human reviewers supply independent labels and resolve disagreements.

| Outcome | Decision |
|---|---|
| Dev macro-F1 exceeds 0.95 | Freeze the candidate and proceed to independent evaluation. |
| Independent holdout macro-F1 exceeds 0.95 | Report the observed score, confidence interval, and per-label results. If the interval extends below 0.95, say so. |
| The search plateaus below target | Stop and inspect the dominant errors. Use that evidence to decide whether the next round needs better labels, different training examples, or a different model. |
| Independent labeled data is unavailable | Report the result as a synthetic benchmark score. Performance on real student responses remains unverified. |

The first milestone is reproducing 0.685 from a clean checkout. That gives every future trial a trustworthy comparison. In parallel, begin collecting the independent holdout, since that is what will ultimately determine whether the 0.95 goal was achieved.
