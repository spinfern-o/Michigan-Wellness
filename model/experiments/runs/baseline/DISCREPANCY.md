# Baseline reproduction: discrepancies

Recorded 2026-12-01 from `reproduce.json` in this directory. The benchmark is `data/umich_emotion_eval.csv` (140 rows, sha256 `7df40bd5…`).

| Model | Historical | Measured | Matches at 3 decimals |
|---|---|---|---|
| Fine-tuned CNN, saved checkpoint `checkpoints/emotion_ft.pt` (sha256 `dd665f5c…`), cutoff 0.20 | 0.488 | 0.48842 | yes |
| Declared TF-IDF baseline (`reproduce.tfidf`) | 0.685 | 0.68738 | no (+0.0024) |
| CNN retrained from a clean checkout on CPU (`ckpt/emotion_ft.pt`, sha256 `eff492c2…`), cutoff 0.20 | 0.488 | 0.53719 | no (+0.0492) |

## TF-IDF: the historical configuration is unrecoverable

The repo has no code or record behind 0.685. Of 72 configurations tried during plan review, three land within 0.003 of it:

- word(1,2) + char_wb(2,5), sublinear TF, LogisticRegression C=10, seed train only, cutoff 0.20 → 0.687 (the only "word and character" match)
- char_wb(2,5), C=1, class_weight balanced, cutoff 0.5 → 0.685
- word(1,2), C=10, cutoff 0.15 → 0.683

The first one is `reproduce.tfidf`. **It is the declared TF-IDF baseline from now on (0.687), and 0.685 is retired.** Under the dev protocol it runs as trial `t01`, trained on all seed rows plus the other dev folds.

## CNN: the saved checkpoint reproduces, a retrain does not

- The saved checkpoint reproduces 0.488 exactly, so it is the CNN baseline of record. A backup is at `checkpoints/emotion_ft.0488.bak.pt`, with the same hash.
- A clean CPU retrain (`qcnn.train` on GoEmotions plus seed, then `qcnn.finetune`, every argv in `reproduce.json`) scores 0.537. The vocabulary is identical: `checkpoints/vocab.json` and `ckpt/vocab.json` share sha256 `3e6f6c84…`. Likely causes:
  - **Device:** the historical models trained on MPS (`qcnn/train.py:39` default) and the retrain used CPU. Plan review measured MPS/CPU fine-tune differences of about 0.0005 from the same base, but the base model itself also differs here.
  - **Early stopping on 6 rows:** `qcnn.finetune` picks its epoch on the 6-row seed dev split. The retrain hit best_dev = 1.0 (6/6), while the historical run reported 0.857. The selected epoch, and therefore the benchmark score, swings with that tiny split. Per-label F1 moves most for disgust (0.44 → 0.65) and sadness (0.56 → 0.65).
- Trial `t02` uses the retrained checkpoint (`eff492c2…`), because it is the one a clean checkout can rebuild. The production gate's `shipped` comparison uses `t02` too. Note that it scores higher than the historical CNN on the benchmark.

Reviewed by: project owner, 2026-12-02 (protocol reviewed and signed off in the Claude Code session)
