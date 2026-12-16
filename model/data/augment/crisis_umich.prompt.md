Spec for `crisis_umich.csv` (written in-session by Claude, 2026-12-08; needs CAPS review like the seed).

Training rows only (`split` = train). Dev and test stay the team's hand-written rows, so their scores stay honest.

- label 1: first-person suicidal ideation or self-harm, plainly or indirectly stated. No methods, means, places of harm or graphic detail.
- label 0: hard negatives in the same style. The bulk is ordinary sadness, grief, loneliness, homesickness, burnout, stress, fear and anxiety, plus idioms ("this exam is killing me", "I wanted to die of embarrassment") and giving-up-on-a-task phrasing. These teach the model that being sad is not a crisis, which is the main false-alarm source (9% of ordinary sad answers flagged before this file).
- Style: a University of Michigan student, first person, 1 to 3 sentences, about 8 to 35 words, real campus places spread out so no place signals a label.
- Ambiguous lines (for example "nothing really matters") are left out on purpose: CAPS decides those.
