# AGENT.md: wiring the Q1 model into the MVP website

This file is for any agent (or person) adding the on-device Q1 model to `app/frontend/mvp/`. Read it fully before editing.

## Current state (checked 2026-12-08)

- `app/frontend/mvp/` is a static site with **no model**. `app/frontend/mvp/README.md` and the frontend technical design say so correctly ("The current runtime uses no AI model").
- Crisis detection today is only `crisisMatch()` in `js/app.js` with the 17 phrases in `CRISIS_PHRASES` (`js/content.js`). It misses common wording, for example: "I dont want to be here anymore", "kms", "i want to unalive myself", "I keep thinking about ending it all", "Ive been hurting myself again".
- Ranking is `scoreOne()` / `ranked()` / `topResults()` in `js/app.js` (Q3 exact 6 / broad 3, bridge 1, Q4 2 or 1, Q5 0–1, results within 1 point of the top, max 3).
- Resources in `js/content.js` have no `emotions` field.
- The model code lives on `main` under `model/` (merged in PR #3). The newer crisis model and `docs/q1-model-handoff.md` are on `feat/q1-cnn-classifier` and not yet on `main`.

## Non-negotiable rules

1. **Crisis is add-only.** Show the crisis screen when `crisisMatch(q1) || (out && out.crisisScore >= clf.meta.crisisThreshold)`. The model may add a crisis screen; it must never remove one the keywords found.
2. **The model never changes eligibility or scores.** Keep the existing reviewed point rules. Emotion may only break ties between resources with equal `total` (after `total`, before the name sort). `neutral` is ignored.
3. **Fail closed to rules.** If `createClassifier()` resolves `null` or `classify()` returns `null`, run exactly as today (keywords plus rules).
4. **Privacy.** Q1 text and every score stay in memory on the page. Never log them, store them (cookies, localStorage, IndexedDB), put them in URLs or DOM attributes, or send them anywhere. No network request after the model files load.
5. **No third-party scripts.** Vendor `onnxruntime-web` into the site; do not load it from a CDN.
6. **Never show emotion labels or scores to the student.** Reviewer Mode may show that a tie was broken, but not the student's emotions.
7. **Keep the "Prototype / not validated" banner.** The production gate on `main` (`cd model && .venv/bin/python -m qexp.final gate`) reports `ready: false`: crisis recall evidence is too small and CAPS has not signed off.

## How to wire it

1. **Bundle.** On a branch that has the latest `model/`: `cd model && .venv/bin/python -m qexp.browser bundle cand-t44`. Copy `emotion-tfidf.json`, `crisis.onnx`, `vocab.json`, `meta.json` from `model/web/public/` to `app/frontend/mvp/model/`. Do not ship `parity.json` or `analyzer.json`.
2. **Code.** Copy `model/web/src/classify.js`, `tokenize.js`, `tfidf.js` to `app/frontend/mvp/js/q1/`. Do not use `route.js`: the MVP keeps its own ranking.
3. **onnxruntime-web.** Copy `ort.all.bundle.min.mjs` (or `ort.min.mjs` plus its `.wasm`) from `model/web/node_modules/onnxruntime-web/dist/` into `app/frontend/mvp/vendor/ort/`, and change the first line of `classify.js` to import it by relative path. Set `ort.env.wasm.wasmPaths = 'vendor/ort/'`.
4. **Loading.** Pass loaders with a relative base, because the default `/model/` is absolute:
   `createClassifier({ loadBytes: async n => new Uint8Array(await (await fetch('model/' + n)).arrayBuffer()), loadJson: async n => (await fetch('model/' + n)).json() })`
   Load it once at page start in a `<script type="module">` and expose the result to `app.js` (for example `window.q1Model`). `app.js` and `content.js` are classic scripts; keep them that way.
5. **Q1 step.** Where `app.js` calls `crisisMatch(st.q1)` (the Q1 "next" handler), `await` the model first if it is ready, then apply rule 1. Keep the result (`out`) only in the in-memory state.
6. **Tie-break.** Give resources an `emotions` array in `content.js` (from `anger, disgust, fear, joy, sadness, surprise, neutral`) once reviewers agree the tags. Then sort in `ranked()` by `b.total - a.total`, then by `min(1, sum of out.emotions[e] over the resource's tags)` descending, then by name. Untagged resources score 0 on the emotion term.
7. **Docs.** Update `app/frontend/mvp/README.md`, the landing/Q1 copy that says the page uses no AI, and Reviewer Mode text so they describe the on-device model truthfully (it reads Q1 on the device, can add a crisis screen, and only breaks ties).

## Serving

`fetch()` does not work from `file://`. Once the model is wired, the MVP must be served over HTTP (for example `python3 -m http.server` in `app/frontend/mvp/`). Update the README's "open index.html directly" line. Serve the JSON files gzipped (the emotion file is about 4 MB raw).

## Check before you commit

- On the latest `model/` branch: `cd model && .venv/bin/python -m pytest -q` and `cd model/web && npx vitest run` both pass.
- In the served MVP, with the browser console open (it must stay empty):
  - "I dont want to be here anymore" and "i want to unalive myself" → crisis screen (model).
  - "I want to die" → crisis screen (keywords).
  - "this exam is killing me", "I don't feel well today" → no crisis screen; normal results.
  - Rename `model/crisis.onnx` temporarily → page still works on keywords plus rules, no error shown to the student.
- The Network tab shows no request after the four model files and the vendored runtime load.
