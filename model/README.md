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
PYTHONPATH=. .venv/bin/python scripts/crisis_loop.py   # candidate in checkpoints/crisis_slang/ (own vocab), shipped vs candidate
PYTHONPATH=. .venv/bin/python scripts/cssrs_to_crisis.py SRC.csv OUT_DIR   # Reddit C-SSRS -> OUT_DIR/crisis.csv (both outside the repo; test-only, never --cssrs)
.venv/bin/python -m qexp.crisis --external OUT_DIR   # crisis recall/FPR per post and per user on an external set; see experiments/CRISIS_DATA_PROTOCOL.md
.venv/bin/python -m qcnn.export --fixture          # tiny test bundle -> web/test/fixtures/ (for parity tests only)
.venv/bin/python -m qcnn.export                    # real bundle -> web/public/
```

The real export refuses to run unless `export/metrics.json` has a crisis entry with at least 20 positives in both dev and test (`n_dev_pos`, `n_test_pos`). The crisis threshold is the highest cutoff that catches every dev positive, minus a 0.10 safety margin (`qcnn.train.CRISIS_MARGIN`); test recall and FPR are reported as measured. `data/augment/crisis_umich.csv` (265 crisis, 250 hard non-crisis rows, training only; 260/241 after `retired.csv`) is written in-session and needs CAPS review like the seed; dev and test stay the team's rows. `data/augment/crisis_slang.csv` (slang training rows), `data/crisis_test_slang.csv` (slang test-only rows) and `data/crisis_test_masked.csv` (laughter-masked ideation and laughter jokes, test-only) are Claude-written and need CAPS review. `crisis_loop.py` rejects any training row with token Jaccard >= 0.6 against a dev/test row.
`data/augment/*.csv` is append-only (`tests/test_append_only.py`): rows are retired by listing them in `data/augment/retired.csv`, which `crisis_loop.py` applies before its leak check, vocab and training; `qcnn.train --cssrs` does not, so the shipped-model command above trains on retired rows too. Before retraining the shipped model, drop the `retired.csv` rows from its `--cssrs` input first: they near-duplicate test rows.

The crisis model ships only after CAPS has reviewed its training examples.

## Hosting

The browser bundle lives in `model/web/public/`, which is gitignored build output. Serve it at `/model/`, or pass custom `loadBytes` / `loadJson` to `createClassifier`. If `meta.json` or `crisis.onnx` fails to load, `createClassifier` resolves `null` and the quiz falls back to fixed rules plus keywords. Each `classify()` call scores crisis first, then emotion, and resolves `null` if the crisis run fails or takes over 3 s. If an emotion file fails to load (or emotion scoring fails or takes over 2 s), crisis detection still works and all seven emotions are 0.

- **TF-IDF + encoder emotion model (current, cand-t75):** `HF_HUB_OFFLINE=1 .venv/bin/python -m qexp.browser bundle cand-t75` writes these files. It loads the pinned `sentence-transformers/all-MiniLM-L6-v2` revision from the local Hugging Face cache.
  - `emotion-tfidf.json` (about 4 MB, about 1.2 MB gzipped), the tf-idf member;
  - `emotion-encoder.<sha8>.onnx` (90 MB fp32, 83 MB gzipped, named by the first 8 hex digits of its content's SHA-256; `meta.emotion.encoder` holds the name), the encoder member: MiniLM, mean pooling, L2 norm, the 7 logistic-regression heads and the sigmoid in one graph, `ids [1, seq]` to `probs [1, 7]` and, with the crisis head, `crisis [1, 1]`;
  - `encoder-vocab.json` (0.3 MB), the WordPiece vocab read by `web/src/wordpiece.js`;
  - `crisis.onnx` (6.1 MB, 5.5 MB gzipped; its vocab is embedded in the ONNX `metadata_props`, read by `web/src/onnxmeta.js`, so there is no `vocab.json`) and `meta.json` (with `"emotion": {"type": "tfidf_encoder", ..., "weights": [0.5, 0.5], "maxTokens": 256}` and `parityTolerance`);
  - `parity.json`, `analyzer.json` and `encoder-cases.json`, which are for tests only and don't need to be served.

  `classify.js` scores `0.5 * tf-idf + 0.5 * encoder`. The encoder is not quantized: int8 missed the 1e-4 parity gate by 600 to 2,400 times and flipped labels. To re-check that Python and the browser agree and record the result for the production gate, run `HF_HUB_OFFLINE=1 .venv/bin/python -m qexp.browser parity cand-t75`. `.venv/bin/python -m qexp.browser fixture` rewrites the test bundles in `web/test/fixtures-tfidf/` and `web/test/fixtures-encoder/`.
- **TF-IDF emotion model (older bundles, cand-t44):** `.venv/bin/python -m qexp.browser bundle cand-t44` writes `emotion-tfidf.json` with `"emotion": {"type": "tfidf_lr", ...}` and no encoder files. `web/src/tfidf.js` scores emotions with no ONNX session.
- **CNN emotion model (older bundles):** `.venv/bin/python -m qcnn.export` writes `emotion.onnx` instead, and its `meta.json` has no `emotion` field. `classify.js` still runs these bundles.
- **Both exporters write to `web/public/`.** `qexp.browser bundle` deletes emotion files the chosen model doesn't use (a stale `emotion.onnx`, or the encoder files when bundling a tf-idf-only candidate). `qcnn.export` replaces `meta.json` with one that has no `emotion` field, which switches the quiz back to the CNN. Run only the exporter for the model you mean to ship, then `qexp.browser parity` if it's a `qexp` candidate.

## Writing the seed CSVs

The team has written the seed rows: `data/umich_emotion_seed.csv` has 504 train, 6 dev and 4 test rows, and `data/crisis_seed.csv` holds the crisis rows, which CAPS must review before the crisis model ships. `data/umich_emotion_dev.csv` (120 rows) and `data/umich_emotion_eval.csv` (140 rows, the synthetic benchmark) are separate team-written files that the experiment harness uses. Rules for the crisis file:

- Negatives (label 0) must include sad, stressed and idiom-style sentences the team writes (for example "this exam is killing me", "I'm dead tired after finals"), not only neutral text. Otherwise the model learns "sad means crisis" or "team writing style means crisis".
- Write positives and negatives in the same style and length range.
- Dev and test each need at least 20 positives.
- No real student text, ever.

After filling the seeds, delete `checkpoints/vocab.json` and retrain the emotion and crisis models together. They share one vocabulary, and the exported bundle uses it. Each checkpoint saved since 2026-12-15 carries its own copy of the token list, so `checkpoints/vocab.json` is only the training-time file; older checkpoints (the shipped `crisis.pt`, `emotion*.pt`) have no copy and are only size-checked against it.

## Experiments

The experiment harness lives in `qexp/` and is configured entirely by `experiments/protocol.toml`. Install the pinned environment with `.venv/bin/python -m pip install -r requirements.lock`; `requirements.txt` stays the loose list for the shipped model. The plan is `docs/superpowers/plans/2026-12-01-q1-emotion-experiments.md`, and the loop playbook is `experiments/AGENT.md`.
