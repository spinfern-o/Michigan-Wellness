# Q1 model handoff: plugging the emotion and crisis model into the quiz

For whoever builds the quiz's multiple-choice questions (MCQs) and resource list. The model side is finished: the browser now runs candidate `cand-t75` (a tf-idf model and a small sentence encoder, averaged). Its code is frozen at `exp-freeze-4` once the owner tags it. The quiz side needs only what's below.

## The seven emotion categories (final)

`anger`, `disgust`, `fear`, `joy`, `sadness`, `surprise`, `neutral`

These are the categories used to redirect students to resources. Spell them exactly as shown, in lowercase. Definitions and examples are in `model/data/ANNOTATION_GUIDE.md`.

## What the model gives you

```js
import { createClassifier } from './model/web/src/classify.js';
import { route } from './model/web/src/route.js';

// When the quiz starts: begin loading, but never await it here.
let clf = null;
createClassifier().then((c) => { clf = c; });  // resolves once meta.json and crisis.onnx (about 5.5 MB) load; the emotion model keeps loading in the background; null only if the crisis side fails

// At Q1 submit: use the classifier only if it has already resolved; never block the keyword check or routing on it.
const out = clf && await clf.classify(q1Text);  // runs in the browser, no network, nothing stored
const result = route(answers, resources, { keywordHit, model: out ?? null, crisisThreshold: clf?.meta.crisisThreshold });
// out = { emotions: { anger: 0.03, disgust: 0.01, fear: 0.71, joy: 0.02, sadness: 0.40, surprise: 0.05, neutral: 0.02 },
//         crisisScore: 0.04 }    or null on failure
```

- Each emotion score is a probability from 0 to 1, scored independently, so the seven don't sum to 1.
- Empty, whitespace-only or emoji-only Q1 text returns all zeros.
- If `clf` or `out` is `null`, call `route` with `model: null`. The quiz then runs on rules and keywords only. This includes a `crisis.onnx` download that is still running or has stalled: the library has no load timeout, so don't `await createClassifier()` on the submit path.
- Until the emotion model has loaded, or if it fails to load or score (or one call takes over 2 s), `classify()` returns the real `crisisScore` with all seven emotions at 0. `route()` treats that the same as no emotion tie-break, so you need no special case.
- If you need yes/no per category, for example to log nothing but show a category, the model's tuned cutoff is **0.35**: a category is "present" when its score is ≥ 0.35 (from `model/experiments/frozen/cand-t75/FROZEN.json`; the older cand-t44 used 0.25). `route()` doesn't need the cutoff.

## What the quiz side provides

**1. Answers** in the shape `route()` expects:

```js
{ audience: 'student', campus: 'ann-arbor',
  q2: { dimensions: ['emotional'], focus: 'emotional' },
  q3: 'anxiety',          // subtopic id; 'something-else' sends the student to the browse screen
  q4: 'peer',             // support type; 'not-sure' skips this match
  q5: 'now' }             // speed
```

`audience` values `prefer-not-to-say` and `student-and-employee` see every audience's resources.

**2. Resources.** Each one carries `emotions`, a list drawn from the seven categories above:

```js
{ id, name, url, howItDiffers, audience: [...], campus: [...], dimension,
  subtopics: [...], supportType: [...], speed: [...],
  emotions: ['sadness', 'fear'] }        // which feelings this resource suits; [] is fine
```

**3. `keywordHit`**: `true` when the crisis keyword matcher fires on the Q1 text. The matcher lives in the quiz, not in this repo.

```js
const result = route(answers, resources, { keywordHit, model: out, crisisThreshold: clf?.meta.crisisThreshold });
// { screen: 'crisis' } | { screen: 'browse', dimension } | { screen: 'results', options: [up to 3 resources] }
```

## How emotion affects the redirect today

- Ranking uses the MCQ answers first: subtopic match 3 points, support type 2, speed 1.
- **Emotion only breaks ties between resources with equal MCQ scores.** It never lifts a resource above a higher-scored one. `neutral` is ignored.
- This is a deliberate safety decision, recorded in the deck and safety brief as ruling R14. Letting emotion override the MCQ answers would mean changing `route.js` and that decision with the reviewers.
- Crisis always comes first: a keyword hit, or `crisisScore` ≥ `crisisThreshold`, opens the crisis screen. The model can add a crisis screen but never remove one.

## Hosting

- Build the bundle with `cd model && HF_HUB_OFFLINE=1 .venv/bin/python -m qexp.browser bundle cand-t75`. It needs the `sentence-transformers/all-MiniLM-L6-v2` weights in the local Hugging Face cache (`~/.cache/huggingface/hub`).
- Serve these files from `model/web/public/` at `/model/`:

  | File | Raw | gzip |
  |---|---|---|
  | `meta.json` | 0.5 KB | |
  | `crisis.onnx` | 6.1 MB | 5.5 MB |
  | `emotion-tfidf.json` | 4.1 MB | 1.2 MB |
  | `emotion-encoder.onnx` | 90 MB | 83 MB (gzip barely helps) |
  | `encoder-vocab.json` | 0.3 MB | 0.12 MB |

- The crisis model's vocabulary is inside `crisis.onnx`; there is no separate `vocab.json` any more. A `crisis.onnx` without it makes `createClassifier()` resolve `null`.
- The page also downloads onnxruntime-web's `ort-wasm-simd-threaded.wasm` (14.8 MB raw, 3.8 MB gzip), so the first visit totals about 94 MB gzip.
- `parity.json`, `analyzer.json` and `encoder-cases.json` are for tests only; leave them off the server.
- The encoder is about 83 MB on the first visit. Serve the `.onnx` files with long-lived caching (for example `Cache-Control: public, max-age=31536000, immutable`), and check that the host allows a 90 MB static file. Call `createClassifier()` early, for example when the quiz starts, not when Q1 is submitted.
- `createClassifier()` now resolves as soon as `crisis.onnx` arrives, before the encoder. On a slow or failed encoder download, crisis scoring still works and emotions stay 0 (one `console.warn` that names no text or scores). It resolves `null` only if `meta.json` or `crisis.onnx` fails; then it is rules and keywords only.
- Cap the Q1 text box at a sensible length, for example 1,000 characters. Very long pastes are slow on phones.

## Before real students use it

`cd model && .venv/bin/python -m qexp.final gate` must report `ready: true`. That requires:
- the real-student holdout evaluation;
- the crisis model's CAPS sign-off and recall checks;
- the ranking check, which needs the real resource list above plus a set of example quiz answers with the resources a person judges relevant.
