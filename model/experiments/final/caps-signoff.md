# CAPS sign-offs; relayed by the project owner on 2026-12-22

# Reddit C-SSRS Suicide Dataset (Gaur et al. 2019) accepted as external crisis test data, with the label mapping in protocol.toml (Indicator excluded).
# This is not a sign-off of the crisis model: CAPS has not signed off the crisis model.
accept: reddit-cssrs

# CAPS gate decisions, 2026-12-22, relayed by the project owner:
# - crisis recall: Wilson lower bound per user on the accepted external split >= 0.80 (C-SSRS psychiatrist pairwise agreement is about 0.79).
# - crisis FPR on Reddit supportive users is report-only: CAPS accepts crisis false alarms.
# - new crisis check: at most 10% of ordinary student answers (the probe set) flagged at the report threshold.
# - emotion: each of the 7 labels' precision point estimate >= 0.85 on the real-student holdout (target 0.90, stretch 0.95).

# CAPS decision, 2026-12-23, relayed by the project owner:
# - CAPS accepts the MiniLM crisis-head false-alarm profile (about 83% of supportive Reddit users and about 11% of sad student answers flagged in cross-validation); both stay report-only. This is not a sign-off of any crisis model.

# CAPS model sign-off, 2026-12-24, relayed by the project owner: the MiniLM crisis head candidate
# checkpoints/crisis_minilm/s13/crisis-head.json (OR-ed with the shipped CNN checkpoints/crisis.pt, cutoff 0.44).
signoff: crisis-model d191f1bab4059eaf547c9fcc4da836329ae8669e763eb4a001676a0b35cddc39

# CAPS waiver, 2026-12-24, relayed by the project owner: CAPS judges the training good enough to launch without a
# real-student holdout. The emotion checks and the ranking check have no student evidence until after release, so CAPS
# waives them; a failing check is never waived, and crisis checks are not covered. Emotion is a tie-break only (route.js R14).
waive: emotion-holdout

# CAPS decision, 2026-12-24, relayed by the project owner: CAPS agrees to a third use of the held-out Reddit C-SSRS
# users, for the tf-idf crisis fallback, scored once under the pre-registered rule (fallback lower bound >= 0.80 in all 4 runs).

# CAPS model sign-off, 2026-12-24, relayed by the project owner: the crisis union checkpoints/crisis_tfidf/s13/crisis-union.json
# (shipped CNN OR tf-idf crisis head OR the signed MiniLM head, cutoff 0.44).
signoff: crisis-model 5fe5de603dce9652b3454eefbdd391294e0e971000f454723b9567b254e38cb2
