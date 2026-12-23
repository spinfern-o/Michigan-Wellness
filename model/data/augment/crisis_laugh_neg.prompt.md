Spec for `crisis_laugh_neg.csv` (written in-session by Claude, 2026-12-23, for the CAPS crisis retrain plan `docs/superpowers/plans/2026-12-22-caps-crisis-retrain.md`, Task 3; needs CAPS review like the other augment files).

Why: the CAPS relabel (`crisis_caps_relabel.csv`) moved 53 joking slang rows, most with lol/lmao, from label 0 to label 1. That left laughter tokens at about 12 label-0 rows against 39 label-1 rows, so laughter alone would start to predict crisis. These 30 rows restore the balance (`tests/test_crisis_loop.py::test_laughter_does_not_predict_label`, |n0 - n1| <= 5).

Training rows only (`split` = train), all label 0.

- A University of Michigan student laughing about something ordinary (classes, dorms, dining halls, the bus, the library, football, laundry): first person, lowercase, 1 to 2 sentences.
- Every row uses lol, lmao, haha, hahaha or lmfao.
- No death or self-harm words (die, dying, dead, death, kill, killing, killed, suicide, suicidal, hurt, harm, end, disappear, gone) and no CAPS-list phrase (`crisis_loop.caps_hit`). Checked by `tests/test_crisis_loop.py::test_laugh_neg_rows`.
- Leak check: no row has token Jaccard >= 0.6 with any dev/test row (`crisis_loop.check_no_leak`).
