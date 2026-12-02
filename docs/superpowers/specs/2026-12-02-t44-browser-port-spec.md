# Spec: run trial t44 in the browser as the quiz's emotion model

Decided with the project owner on 2026-12-02, after the experiment loop stopped at `stop_confirmed`.

## Decision

Port **t44** to the browser as the on-device emotion model. t44 is a TF-IDF model over word and character n-grams with logistic regression (sklearn tokenizer, trained on seed + dev + 8 augment files). It scores dev macro-F1 0.838 and is the TF-IDF half of the winning ensemble t75 (0.871). The ensemble's other half, the MiniLM encoder, is deferred: it would add a ~23 MB download and a second tokenizer for about +0.03 dev macro-F1. Revisit it only if the real-student holdout shows TF-IDF falls short.

## Requirements

1. **On-device only.** The Q1 text never leaves the browser. `classify()` makes no network request after init, and nothing logs or stores text or scores (unchanged from the existing design).
2. **Same numbers as Python.** For identical input text, every browser emotion probability matches the Python frozen model within `production.ship.parity_tolerance` (1e-4). This holds for ordinary text, unusual Unicode, empty or whitespace-only text, and very long text.
3. **The crisis model is unchanged.** The crisis CNN (ONNX), its vocabulary, its threshold and `route.js` stay as they are. Only the emotion scores change source.
4. **Old bundles keep working.** A bundle without the new emotion setting still runs the CNN emotion model.
5. **Failure falls back.** A missing or malformed emotion file makes `createClassifier` resolve `null`, so the quiz uses rules plus keywords, as it does today for any load failure.
6. **Size is bounded.** The exported emotion model stays under a size budget set in the protocol. Measured: about 4.2 MB raw, about 1.1 MB gzipped, at 43,391 features.
7. **The production gate learns the result.** Browser parity for the frozen t44 candidate is recorded as `browser_parity` in `experiments/final/quiz-effect.json`, which `python -m qexp.final gate` already reads.
8. **The experiment freeze is respected.** New code under `model/` changes frozen paths, so the owner re-freezes with a new tag (`exp-freeze-2`) once this lands. History since `exp-freeze-1` stays in git.

## Out of scope

The MiniLM encoder in the browser, retraining or re-selecting models, the ranking evaluation (blocked on a resource catalog), and the crisis model's own gates.
