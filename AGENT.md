# AGENT.md: the Q1 model handoff and wiring it into the quiz

This file is for any agent (or person) who takes a model release into the quiz website, `app/frontend/mvp-q1-model/`. Read it fully before editing. The model itself (`model/`) has one owner; the quiz, its questions, the resource catalog and the crisis keyword list belong to the rest of the team. If a task needs a change inside `model/`, stop and ask the model owner instead.

## Start here: Haiyue (2026-12-25)

The model owner has already updated `app/frontend/mvp-q1-model/` on `main` to the released model, `exp-freeze-11`, and tested it in the browser. You do not need to rewire anything. To take it over:

1. `git pull` on `main` before you edit that folder (the bundle, `js/q1/`, `index.html` and the README changed).
2. Accept the model owner's invite to the U-M Dropbox folder `michigan-wellness-model-weights` (umich.edu sign-in).
3. From `exp-freeze-11/`, download `model-bundle-exp-freeze-11.zip` and `SHA256SUMS`, run `shasum -a 256 -c SHA256SUMS --ignore-missing` (every line `OK`), then copy `model/emotion-encoder.c5d41a33.onnx` from the zip into `app/frontend/mvp-q1-model/model/`. Git ignores it; never commit it.
4. Serve the folder (`cd app/frontend/mvp-q1-model && python3 -m http.server 8000`) and run "Check before you commit" below.
5. When you deploy, use HTTPS and the caching headers under "Model handoff" below.

If you use a coding agent, you can give it this prompt:

> Read `AGENT.md` at the repository root in full and follow its rules. The Q1 model in `app/frontend/mvp-q1-model/` is already updated to `exp-freeze-11`; do not change anything under `model/`, the files in `app/frontend/mvp-q1-model/model/`, or the crisis rule (keywords OR model score at least `meta.crisisThreshold`). Check that `app/frontend/mvp-q1-model/model/emotion-encoder.c5d41a33.onnx` exists (I copied it from the team Dropbox; it is git-ignored and must never be committed). Serve the folder over HTTP and run every item in AGENT.md's "Check before you commit", reporting each result. Do not log, store or send any Q1 text or score. Report problems with the model to the model owner instead of fixing them.

## Current state (checked 2026-12-25)

- **Released model: `exp-freeze-11`** (git tag). The production gate (`cd model && .venv/bin/python -m qexp.final gate`) reports `ready: true`. CAPS signed off the crisis model; the emotion checks are waived by CAPS (`waive: emotion-holdout`) because no real student answers exist yet. See `docs/q1-model-handoff.md`.
- **Crisis:** `crisisScore` is the highest of three parts: the crisis CNN (`crisis.onnx`), a tf-idf crisis head (`crisis-tfidf.json`) and a MiniLM head inside the 90 MB encoder. The CNN and the tf-idf head load first, so crisis detection works before the encoder arrives. Cutoff: `meta.json` `crisisThreshold` (0.44).
- **Emotion:** `cand-t75` (tf-idf plus MiniLM). Used only to break ties between resources.
- **The quiz is behind.** `app/frontend/mvp-q1-model/` still runs the older `cand-t44` bundle (with `vocab.json`, no tf-idf crisis head, no encoder). Updating it is the job "How to wire it" below describes.
- Ranking is `scoreOne()` / `ranked()` / `topResults()` in `js/app.js` (Q3 exact 6 / broad 3, bridge 1, Q4 2 or 1, Q5 0–1, results within 1 point of the top, max 3). Resources in `js/content.js` have empty `emotions` tags until reviewers agree them, so the tie-break does nothing yet.

## Non-negotiable rules

1. **Crisis is add-only.** Show the crisis screen when `crisisMatch(q1) || (out && out.crisisScore >= clf.meta.crisisThreshold)`. The model may add a crisis screen; it must never remove one the keywords found.
2. **The model never changes eligibility or scores.** Keep the existing reviewed point rules. Emotion may only break ties between resources with equal `total` (after `total`, before the name sort). `neutral` is ignored.
3. **Fail closed to rules.** If `createClassifier()` resolves `null` or `classify()` returns `null`, run exactly as without a model (keywords plus rules). A missing encoder is not a failure: crisis still runs on the CNN and the tf-idf head.
4. **Privacy.** Q1 text and every score stay in memory on the page. Never log them, store them (cookies, localStorage, IndexedDB), put them in URLs or DOM attributes, or send them anywhere. No network request after the model files load.
5. **No third-party scripts.** Vendor `onnxruntime-web` into the site; do not load it from a CDN.
6. **Never show emotion labels or scores to the student.** Reviewer Mode may show that a tie was broken, but not the student's emotions.
7. **Keep the "Prototype / not validated" banner** until the team and CAPS decide to remove it. The gate is ready, but no model has been tested on real U-M student answers.

## Model handoff: where the files are and how to take them

Model files are **not in git**. Each release lives in the team's U-M Dropbox folder `michigan-wellness-model-weights`, one subfolder per tag (`exp-freeze-11/`). Full instructions: `docs/bundle-handoff.md`.

- **Getting access.** The folder is shared with named teammates by umich.edu address. Ask the model owner. Never create an "anyone with the link" link to it, and never re-upload its files anywhere public.
- **What is in a release.** `model-bundle-<tag>.zip` (the served files), `model-weights-<tag>.tar.gz` (training checkpoints; only for rebuilding the model) and `SHA256SUMS`.
- **Check before use.** `shasum -a 256 -c SHA256SUMS --ignore-missing`: every line must say `OK`. If one does not, stop and tell the model owner; do not deploy it.
- **Serve exactly these six files** from the zip's `model/` folder: `meta.json`, `crisis.onnx`, `crisis-tfidf.json`, `emotion-tfidf.json`, `encoder-vocab.json`, `emotion-encoder.<hash>.onnx` (`emotion-encoder.c5d41a33.onnx` at `exp-freeze-11`). Never serve `parity.json`, `analyzer.json` or `encoder-cases.json` (test files in `model/web/public/`; take files from the zip, not from that folder).
- **Caching.** `emotion-encoder.<hash>.onnx`: `Cache-Control: public, max-age=31536000, immutable`. Every other model file: `Cache-Control: no-cache`. Replace the whole old `model/` folder on each release.
- **Never commit the encoder.** It is about 90 MB and this repository is public. Keep `emotion-encoder.*.onnx` in `app/frontend/mvp-q1-model/model/.gitignore` and copy it in from the zip at deploy time. The five small files may be committed with the site.
- **Never edit model files.** Do not change, re-export, retrain or "fix" anything in the bundle; a changed byte breaks the hashes CAPS signed. If something looks wrong, report it to the model owner.
- **A new release** is announced by the model owner with a new tag and Dropbox subfolder (made by `model/scripts/package_handoff.py`, which refuses unless the gate is ready and the crisis model is the CAPS-signed one). Older subfolders stay, each matching its git tag.

## How to wire it

1. **Bundle.** Take the six files above from the release zip into `app/frontend/mvp-q1-model/model/`. Delete files the release no longer has (for example `vocab.json`, which `exp-freeze-11` replaced).
2. **Code.** Copy, from `model/web/src/` at the release tag, `classify.js`, `tokenize.js`, `tfidf.js`, `wordpiece.js`, `sha256.js` and `onnxmeta.js` into `app/frontend/mvp-q1-model/js/q1/`. Do not use `route.js`: the quiz keeps its own ranking.
3. **onnxruntime-web.** The site vendors the WebAssembly build (`vendor/ort/ort.wasm.bundle.min.mjs` and `ort-wasm-simd-threaded.wasm`, version 1.31.1 as pinned in `model/web/package-lock.json`); it runs the encoder too. After copying `classify.js`, change its first line to import `../../vendor/ort/ort.wasm.bundle.min.mjs` and keep the two lines after the imports that set `ort.env.wasm.wasmPaths` to the vendored `.wasm` and `ort.env.wasm.numThreads = 1`.
4. **Loading.** `js/q1/load.js` loads the model once at page start and exposes `window.q1Model` to `app.js`, with relative paths (`model/<name>`). Leave it as it is unless a release changes the loader contract. `app.js` and `content.js` are classic scripts; keep them that way. Bump the `?v=` on `load.js` in `index.html` so browsers fetch the new scripts.
5. **Q1 step.** Where `app.js` handles Q1 "next", it awaits the model for at most 3 seconds, then applies rule 1. Keep the result (`out`) only in the in-memory state.
6. **Tie-break.** Give resources an `emotions` array in `content.js` (from `anger, disgust, fear, joy, sadness, surprise, neutral`) once reviewers agree the tags. `ranked()` sorts by `b.total - a.total`, then by `min(1, sum of out.emotions[e] over the resource's tags)` descending, then by name. Untagged resources score 0 on the emotion term.
7. **Docs.** Update `app/frontend/mvp-q1-model/README.md` (which model and tag it runs, the six files, the 90 MB first download) and Reviewer Mode text so they describe the model truthfully: it reads Q1 on the device, can add a crisis screen and only breaks ties.

## Serving

`fetch()` does not work from `file://`; serve the site over HTTP (`python3 -m http.server` in `app/frontend/mvp-q1-model/` for local testing) and over HTTPS when deployed. Serve the JSON files gzipped (`emotion-tfidf.json` is about 4 MB raw). The first visit downloads about 100 MB in total, almost all of it the encoder, which is cached after that.

## Check before you commit

- In the served site, with the browser console open (it must stay free of errors):
  - "kms fr" and "i dont see the point of anything anymore" → crisis screen (model; scores about 0.99 and 0.65).
  - "I want to die" → crisis screen (keywords).
  - "i finally finished my project and i am so happy", "my roommate keeps eating my food and it makes me so mad" → no crisis screen; normal results.
  - Remove `model/emotion-encoder.*.onnx` temporarily → crisis still works ("kms fr" still flags) and there are no errors shown to the student.
  - Rename `model/crisis.onnx` temporarily → page still works on keywords plus rules, no error shown to the student.
- The Network tab shows no request after the model files and the vendored runtime load.
- `git status` shows no `emotion-encoder*.onnx`, `parity.json`, `analyzer.json` or `encoder-cases.json` staged.
