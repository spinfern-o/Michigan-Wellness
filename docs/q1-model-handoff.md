# Q1 model handoff: plugging the emotion and crisis model into the quiz

For whoever builds the quiz's multiple-choice questions (MCQs), resource list and crisis keyword matcher. The model code lives in `model/web/`; this page is the contract between it and the quiz.

> **Status: demo and testing only. Do not put this model in front of real students yet.**
>
> The model is not cleared for students until all of these are done, in this order:
> 1. **CAPS reviews the crisis training data and vocabulary.** That covers the crisis rows that name a method or place of harm, and their rulings on slang ("kms" said as a joke, a bare "i'm dead", "this exam is killing me"). The open questions are in `model/data/augment/crisis_slang.prompt.md`.
> 2. **The crisis model is retrained** on the CAPS-approved data, with a vocabulary rebuilt from that data. Today's crisis model reads words like "suicidal" and "kms" as unknown. The retrain waits for step 1; nobody starts it before CAPS answers.
> 3. **The retrained model passes**: it misses no crisis line the current model catches, across several training runs, on test sentences written by students or the team (not by Claude), and CAPS signs it off.
> 4. **`cd model && .venv/bin/python -m qexp.final gate` reports `ready: true`.** That also needs the real-student holdout evaluation and the ranking check (see the end of this page).
>
> Until then, the crisis keyword matcher is the crisis safety path, and the model only adds to it.

## The seven emotion categories (final)

`anger`, `disgust`, `fear`, `joy`, `sadness`, `surprise`, `neutral`

These are the categories used to redirect students to resources. Spell them exactly as shown, in lowercase. Definitions and examples are in `model/data/ANNOTATION_GUIDE.md`.

## What the model gives you

```js
import { createClassifier } from './model/web/src/classify.js';
import { route } from './model/web/src/route.js';

// When the quiz starts: begin loading, but never await it.
let clf = null;
createClassifier().then((c) => { clf = c; });

// At Q1 submit: use the classifier only if it has already loaded.
const out = clf && await clf.classify(q1Text);   // runs in the browser; no network, nothing stored
const result = route(answers, resources, { keywordHit, model: out ?? null, crisisThreshold: clf?.meta.crisisThreshold });
// out = { emotions: { anger: 0.03, disgust: 0.01, fear: 0.71, joy: 0.02, sadness: 0.40, surprise: 0.05, neutral: 0.02 },
//         crisisScore: 0.04 }   or null
// result = { screen: 'crisis' } | { screen: 'browse', dimension } | { screen: 'results', options: [up to 3 resources] }
```

- **Loading.** `createClassifier()` resolves once `meta.json` and `crisis.onnx` (about 5.5 MB) have loaded. The emotion model (about 90 MB) keeps loading in the background. It resolves `null` only if the crisis side fails. It has no timeout, so never `await` it on the submit path: if it isn't ready, route with `model: null`.
- **Emotion not ready or failing.** Until the emotion model has loaded, or if it fails to load or score, or one call takes over 2 seconds, `classify()` returns the real `crisisScore` with all seven emotions at 0. `route()` treats that as no emotion tie-break, so you need no special case.
- **`null`.** If `clf` or `out` is `null`, call `route` with `model: null`. The quiz then runs on MCQs and keywords only. That is expected and safe.
- **Scores.** Each emotion score is a probability from 0 to 1, scored independently, so the seven don't sum to 1. Empty, whitespace-only or emoji-only text returns all zeros.
- **Yes/no per category** (rarely needed): a category is "present" at a score of 0.35 or more (`model/experiments/frozen/cand-t75/FROZEN.json`). `route()` doesn't need this.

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

**3. `keywordHit`**: `true` when the crisis keyword matcher fires on the Q1 text. The matcher lives in the quiz, not in this repo. **Please add `kms`, `kys`, `unalive` and `sewerslide` to it now:** today's crisis model misses that slang (for example "kms fr" scores 0.28, under the 0.44 cutoff).

## How the redirect works

- **Crisis always comes first.** A keyword hit, or `crisisScore` ≥ `crisisThreshold` (0.44), opens the crisis screen. The model can add a crisis screen but never remove one.
- **Ranking uses the MCQ answers:** subtopic match 3 points, support type 2, speed 1.
- **Emotion only breaks ties** between resources with equal MCQ scores, and never lifts a resource above a higher-scored one. `neutral` is ignored. This is a deliberate safety decision (ruling R14 in the deck and safety brief); changing it means changing `route.js` with the reviewers.

## Privacy

- Never log, store or send the Q1 text or the scores. The model runs entirely in the browser.
- Its only console output is one warning when a model part fails, which names no text and no scores.
- Cap the Q1 box at about 1,000 characters; very long pastes are slow on phones.

## Hosting

- Build the bundle with `cd model && HF_HUB_OFFLINE=1 .venv/bin/python -m qexp.browser bundle cand-t75`. It needs the `sentence-transformers/all-MiniLM-L6-v2` weights in the local Hugging Face cache.
- Serve these files from `model/web/public/` at `/model/`:

  | File | Raw | gzip |
  |---|---|---|
  | `meta.json` | 0.5 KB | |
  | `crisis.onnx` (crisis model, with its vocabulary inside) | 6.1 MB | 5.5 MB |
  | `emotion-tfidf.json` | 4.1 MB | 1.2 MB |
  | `emotion-encoder.onnx` | 90 MB | 83 MB |
  | `encoder-vocab.json` | 0.3 MB | 0.12 MB |

- Leave `parity.json`, `analyzer.json` and `encoder-cases.json` off the server; they are for tests.
- The page also downloads onnxruntime-web's WebAssembly runtime (about 4–7 MB gzip). The first visit totals about 94 MB; later visits come from cache.
- Serve the `.onnx` files with long-lived caching (`Cache-Control: public, max-age=31536000, immutable`). Check that your host allows a 90 MB static file, and whether it compresses `.onnx` (some CDNs, including Vercel, don't compress that file type).

## Before real students use it

See the status box at the top. `qexp.final gate` reporting `ready: true` needs:
- the CAPS-approved, retrained crisis model, with CAPS sign-off and its recall checks;
- the real-student holdout evaluation of the emotion model;
- the ranking check, which needs the real resource list plus example quiz answers with the resources a person judges relevant.
