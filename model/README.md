# Q1 classifier (model/)

Two small CNNs read the optional Q1 free text on the student's device: an emotion network and a crisis network. They output numbers only. Neither has been tested on U-M data yet.

## Run

All commands run from `model/`.

```
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q                      # Python tests
(cd web && npm install && npx vitest run)          # JS tests (ONNX parity, route, tokenizer)
.venv/bin/python scripts/download.py               # GoEmotions + GloVe into .cache/
.venv/bin/python -m qcnn.train --task emotion      # -> checkpoints/emotion.pt, export/metrics.json
.venv/bin/python -m qcnn.finetune                  # optional: fine-tune on data/umich_emotion_seed.csv
.venv/bin/python -m qcnn.train --task crisis --cssrs data/augment/crisis_umich.csv   # -> checkpoints/crisis.pt
PYTHONPATH=. .venv/bin/python scripts/crisis_loop.py   # candidate in checkpoints/crisis_aug/, checked against targets
.venv/bin/python -m qcnn.export --fixture          # tiny test bundle -> web/test/fixtures/ (for parity tests only)
.venv/bin/python -m qcnn.export                    # real bundle -> web/public/
```

The real export refuses to run unless `export/metrics.json` has a crisis entry with at least 20 positives in both dev and test (`n_dev_pos`, `n_test_pos`). The crisis threshold is the highest cutoff that catches every dev positive, minus a 0.10 safety margin (`qcnn.train.CRISIS_MARGIN`); test recall and FPR are reported as measured. `data/augment/crisis_umich.csv` (230 crisis, 226 hard non-crisis rows, training only) is written in-session and needs CAPS review like the seed; dev and test stay the team's rows.

The crisis model ships only after CAPS has reviewed its training examples.

## Hosting

The browser bundle lives in `model/web/public/`, which is gitignored build output. Serve it at `/model/`, or pass custom `loadBytes` / `loadJson` to `createClassifier`. If any file fails to load, `createClassifier` resolves `null` and the quiz falls back to fixed rules plus keywords.

- **TF-IDF emotion model (current):** `.venv/bin/python -m qexp.browser bundle cand-t44` writes these files:
  - `emotion-tfidf.json` (about 4 MB, about 1 MB gzipped);
  - `crisis.onnx`, `vocab.json` and `meta.json` (with `"emotion": {"type": "tfidf_lr", "file": "emotion-tfidf.json"}` and `parityTolerance`);
  - `parity.json` and `analyzer.json`, which are for tests only and don't need to be served.

  `web/src/tfidf.js` scores emotions with no ONNX session; only the crisis model runs ONNX. To re-check that Python and the browser agree and record the result for the production gate, run `.venv/bin/python -m qexp.browser parity cand-t44`.
- **CNN emotion model (older bundles):** `.venv/bin/python -m qcnn.export` writes `emotion.onnx` instead, and its `meta.json` has no `emotion` field. `classify.js` still runs these bundles.
- **Both exporters write to `web/public/`.** `qexp.browser bundle` deletes a stale `emotion.onnx`. `qcnn.export` replaces `meta.json` with one that has no `emotion` field, which switches the quiz back to the CNN. Run only the exporter for the model you mean to ship, then `qexp.browser parity` if it's the TF-IDF model.

## Writing the seed CSVs

The team has written the seed rows: `data/umich_emotion_seed.csv` has 504 train, 6 dev and 4 test rows, and `data/crisis_seed.csv` holds the crisis rows, which CAPS must review before the crisis model ships. `data/umich_emotion_dev.csv` (120 rows) and `data/umich_emotion_eval.csv` (140 rows, the synthetic benchmark) are separate team-written files that the experiment harness uses. Rules for the crisis file:

- Negatives (label 0) must include sad, stressed and idiom-style sentences the team writes (for example "this exam is killing me", "I'm dead tired after finals"), not only neutral text. Otherwise the model learns "sad means crisis" or "team writing style means crisis".
- Write positives and negatives in the same style and length range.
- Dev and test each need at least 20 positives.
- No real student text, ever.

After filling the seeds, delete `checkpoints/vocab.json` and retrain the emotion and crisis models together. They share one vocabulary, and the exported bundle uses it.

## Experiments

The experiment harness lives in `qexp/` and is configured entirely by `experiments/protocol.toml`. Install the pinned environment with `.venv/bin/python -m pip install -r requirements.lock`; `requirements.txt` stays the loose list for the shipped model. The plan is `docs/superpowers/plans/2026-12-01-q1-emotion-experiments.md`, and the loop playbook is `experiments/AGENT.md`.
