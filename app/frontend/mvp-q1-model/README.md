# MVP with the on-device Q1 model

This folder is a copy of `../mvp/` with the Q1 model from the repository's top-level `model/` directory wired in by following the repository's `AGENT.md`. `../mvp/` stays the rules-only version (no model), so both can be compared side by side. Everything outside the Q1 model is the same as `../mvp/` at the time of the copy; changes to one folder are not copied to the other.

Serve this folder over HTTP, for example:

```
cd app/frontend/mvp-q1-model && python3 -m http.server 8000
```

then open http://localhost:8000/. No installation, login, backend, or build step is required. The on-device Q1 model loads with `fetch()`, which browsers block on `file://`; opening `index.html` directly still works, but on keywords plus rules only. When hosting, serve the `model/` JSON files gzipped (`emotion-tfidf.json` is about 4 MB raw).

Published version of the rules-only MVP (not this folder): https://wolverine-wellbeing-guide.qyou777.chatgpt.site/

The experience uses Arjun's `michigan-quiz` visual system, Model of Well-being flower, questionnaire wording, transitions, responsive behavior, and reviewer drawer.

The product is framed as a private resource navigator and outreach guide. It does not perform a clinical assessment, provide a diagnosis or treatment, monitor a person, or replace a mental health professional. It does not impersonate a social worker; all student-facing wording is fixed and reviewable.

## On-device Q1 model (prototype)

A small model from `model/` (branch `feat/q1-cnn-classifier`, candidate `cand-t44` plus the retrained crisis CNN) reads the optional Q1 text in the browser. Wiring follows the repository's `AGENT.md`:

- **Crisis is add-only.** The safety screen shows when the keyword check matches *or* the model's crisis score is at least `meta.json` `crisisThreshold` (0.44). The model can add the screen, never remove one.
- **It never changes eligibility or scores.** Its emotion scores only order resources whose reviewed total is exactly equal, using the `EMOTION_TAGS` in `js/content.js`. Those tags are empty until reviewers agree them, so today the results are the same as the rules alone.
- **Fails safe to rules.** If the model files or runtime fail to load, or the model is still loading 3 seconds after Q1, the page runs on keywords plus rules.
- **Private.** Q1 text and scores stay in page memory: not logged, stored, put in URLs or the DOM, or sent. After the model files load the page makes no further request. Emotion labels and scores are never shown; Reviewer Mode only says whether the tie-break was used.
- **Not validated.** The model's test sets are team-written, it has not seen real student text, and the crisis model still needs CAPS review. The production gate in `model/` reports `ready: false`, so the Draft banner stays.

Files: `model/` (bundle: `emotion-tfidf.json`, `crisis.onnx`, `vocab.json`, `meta.json`), `js/q1/` (`classify.js`, `tokenize.js`, `tfidf.js` from `model/web/src/`, plus `load.js`), `vendor/ort/` (onnxruntime-web 1.31.1, WebAssembly build; see its README).

The recommendation engine uses a reviewed hybrid rule system:

- audience is a hard eligibility gate;
- Q1 is optional, unscored, memory-only, and checked locally for fixed safety language and by the on-device model (add-only);
- Q2 routes the adaptive Q3 and can create cross-dimensional bridge options;
- Q3 uses explicit answer-to-resource tables: 6 points for an exact rule and 3 for an approved broad rule;
- an explicitly approved cross-dimensional resource can receive a 1-point bridge bonus;
- Q4 contributes 2 support-style points, or a neutral 1 point for `Not sure`;
- Q5 contributes 0–1 pace point;
- only resources with positive Q3 points can appear, and results within 1 point of the top score are shown, up to 3; exact ties use the model's emotion fit for tagged resources, then name.

`js/content.js` keeps resource metadata separate from `EXACT_RULES`, `BROAD_RULES`, and `BRIDGE_RULES`, matching the intended future database boundary. `js/app.js` contains rendering, scoring, reviewer explanations, and transitions. `css/styles.css` contains the public and reviewer presentation.

Reviewer Mode is intentionally retained for committee review. It shows the fixed formula, point values, sample cases, and a row-by-row score table. It does not send or save answers.

Q1 now explains that the anonymous guide processes the message only on the page and cannot respond directly. Q2 uses non-numeric social-norm language to reinforce that overlapping concerns and using support are common. Numeric norms must not be published until U-M approves the source, population, wording, owner, and review date. The proposed content-governance model assigns a staff ambassador or subject-matter reviewer to each well-being dimension.

The landing page and results both provide access to the complete labeled resource directory.
