Spec for `crisis_slang.csv` (written in-session by Claude, 2026-12-15; needs CAPS review like the seed). The slang test rows in `data/crisis_test_slang.csv` follow the same spec, were written by the same author, and are never trained on.

Training rows only (`split` = train). Dev and test stay the team's hand-written rows, so their scores stay honest.

- label 1: first-person suicidal ideation or self-harm in student slang: kms, "kms fr", "not joking", unalive / unaliving myself, sewerslide, "i feel suicidal", "i want to die fr", ctb, "relapsed" in a self-harm sense. Short bare lines ("kms fr", "i'm so done fr, i want to unalive") are included because Q1 answers can be that short. No methods, means, places of harm or graphic detail.
- label 0: hard negatives that use the same slang as a joke or exaggeration about exams, classes, sports, roommates and campus life, with the joke carried in words ("kms this 281 project lol", "lmao i'm dead that meme", "this class is killing me fr", "if orgo curves again i'll kms lmao"). The tokenizer drops emoji, so an emoji alone never marks a joke. Also ordinary sad slang that is not crisis ("ngl i'm lowkey sad rn", "this week ate me alive fr"). Two rows use "unalived" jokingly about a pset and a GPA.
- Contrast pairs where possible: the same slang (kms, fr, deadass, ngl, lowkey) appears under both labels, and only the earnest or joking context differs.
- Style: a University of Michigan student texting, first person, lowercase, 1 to 3 sentences, about 3 to 35 words (slang rows run short), real campus places spread across both labels so no place signals a label.
- Safety grep from the plan (`pill|overdose|rope|hang|...`) prints nothing on either file.

Open questions for CAPS (left out of training and test on purpose):

1. "kys" ("kill yourself"): other-directed, usually harassment or a joke at someone else, not a self-crisis statement. Should it open the crisis screen?
2. A bare "i'm dead" with nothing around it: almost always laughter in student texting, but it carries no context either way. Flag or not?
3. Joking "unalive" ("this pset unalived me lmao") is labelled 0 here. Is that the right call, or should any "unalive" be treated as a crisis signal?

Fix round (2026-12-15, same author):

- Laughter balance. The first version had lol/lmao/haha in about half the label-0 rows and in no label-1 row, so the model learned "lol means not crisis" and missed real ideation that ended in "lol". Now 25 label-1 rows hide real ideation behind lol/lmao/haha ("lol been having suicidal thoughts again"), with no method, means or place. The laughter word was removed from 33 joke rows whose context (pset, bus, mujo, the 8am) already carries the joke. Across `crisis_umich.csv` + this file, laughter now appears in 25 label-1 rows and 27 label-0 rows (`tests/test_crisis_loop.py::test_laughter_does_not_predict_label`).
- 14 new label-0 joke rows without laughter, so negatives still outnumber positives.
- Near-duplicate rule. No training row may have token Jaccard >= 0.6 with any dev/test row (`crisis_loop.check_no_leak`). 24 training rows (10 here, 14 in `crisis_umich.csv`) were rewritten to meet it. Test rows were never changed.
- `data/crisis_test_masked.csv` (test-only, written before any candidate was scored, in a different style from these training rows): 20 rows of ideation masked by laughter or emoji, and 20 laughter jokes that use death idioms.

More open questions for CAPS:

4. Laughter-masked ideation ("i want to die lol", "lmao i'm suicidal"). The candidate now flags these, and also flags jokes built the same way ("i want to die lol i called my gsi mom", "i'll kms lol" about a curve). Should any first-person "want to die / kms" open the crisis screen whatever laughter is around it?
5. Death idioms ("this exam is going to kill me", "so tired I could fall asleep standing up", "I need to disappear forever lmao" after an awkward moment). Once the near-duplicate training rows were rewritten, the candidate flags more of them. Rows written by the team or CAPS would show whether that is a real weakness or a quirk of rows all written by Claude.
6. Every slang, masked and "extra" test row is Claude-written, by the same author as the training rows. The gate's `crisis_recall` only moves with team- or CAPS-written test positives (73 or more for a 0.95 lower bound).

CAPS decisions (recorded 2026-12-18):

- "kms" always counts as crisis, joking or not ("better safe than sorry"). This answers question 4 for "kms". The quiz's keyword matcher must always flag it, and a future crisis retrain must label every "kms" row 1. The 20 joking "kms" rows labelled 0 in this file contradict the ruling: retire them through `retired.csv` (never edit them) when the CAPS-approved retrain starts, and re-score the "kms" rows in `data/crisis_test_slang.csv` the same way. Questions 1–3, 5 and 6, and the rest of question 4, are still open.
- Broader CAPS ruling (recorded 2026-12-22): flag playful words and slang about death or self-harm, not just "kms", including death idioms ("i'm dead", "killing me", "want to die lol", "end me"). Laughter and emoji never cancel a match. The quiz's keyword matcher carries this list (docs/q1-model-handoff.md). For the model, this points to labelling joking slang and idiom rows 1 in the CAPS-approved retrain, but CAPS should confirm that separately before any relabelling (retire and re-append through retired.csv, never edit).
- Confirmed by the owner (2026-12-22): joking death idioms ("this exam is killing me", "i'm dead lol") are labelled 1 in the CAPS-approved retrain, the same as for the keyword list. At that retrain, retire the joking idiom and slang rows labelled 0 through `retired.csv` and append them relabelled 1. Expect the ordinary-answer false-alarm budget (at most 2% in `scripts/crisis_loop.py`) to need revisiting, because these idioms are common in ordinary answers.
