# Q1 model handoff: plugging the emotion and crisis model into the quiz

For whoever builds the quiz's multiple-choice questions (MCQs), resource list and crisis keyword matcher. The model code lives in `model/web/`; this page is the contract between it and the quiz.

> **Status: cleared by CAPS for launch (2026-12-24).** `python -m qexp.final gate` reports `ready: true` under a CAPS waiver.
>
> What was done, in order:
> 1. **CAPS reviewed the crisis training data and vocabulary** (rulings 2026-12-22; open slang questions in `model/data/augment/crisis_slang.prompt.md`).
> 2. **The crisis model was retrained** on the CAPS-approved data. The crisis model is now the earlier crisis CNN OR-ed with two heads: a small tf-idf crisis head that loads right after the CNN, and a MiniLM crisis head that arrives with the emotion encoder. A text is flagged if any one of them flags it.
> 3. **CAPS signed it off on 2026-12-24** (first the CNN plus MiniLM head, then the same plus the tf-idf head, under `exp-freeze-11`). It misses no crisis user the earlier model catches, across 4 training runs, and passes CAPS's bars on held-out Reddit users. Its test texts are real people's posts and team-written answers, never text written by Claude.
> 4. **CAPS waived the real-student checks (`waive: emotion-holdout`, 2026-12-24).** The emotion model and the resource ranking have **not** been tested on real U-M student answers; CAPS judged the training good enough to launch and review after release. Emotion only breaks ties between resources (it never hides or delays crisis help). The crisis checks are not waived: crisis recall lower bound ≥ 0.80 per user on the Reddit C-SSRS data and at most 10% of ordinary answers flagged, both passing.
>
> Still true after launch: the crisis keyword matcher is the crisis safety path, and the model only adds to it. Plan the post-launch review of real answers with CAPS (collecting student answers for evaluation likely needs an IRB determination and a consent notice).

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

- **Loading.** `createClassifier()` resolves once `meta.json` and `crisis.onnx` (about 5.5 MB) have loaded. The emotion model (about 90 MB) keeps loading in the background. It resolves `null` only if the crisis side fails. It has no timeout, so never `await` it on the submit path: if it isn't ready, route with `model: null`. Each `classify()` call scores crisis first, then emotion; if the crisis run takes over 3 seconds, `classify()` resolves `null` (route with `model: null`), so a slow phone never freezes the submit button. A call can take up to about 5 seconds in the worst case (3 s crisis + 2 s emotion).
- **Crisis before the emotion model loads.** `crisis-tfidf.json` (about 0.23 MB gzip) loads right after `crisis.onnx`, a few milliseconds after `createClassifier()` resolves on a desktop. Until the emotion model (the encoder) has loaded, `crisisScore` is the higher of the crisis CNN and this tf-idf head. The same holds when the encoder fails or is late, and on plain HTTP: when `crypto.subtle` is missing the pairing check falls back to a built-in SHA-256, so both heads still pair on HTTP. In that state, crisis recall on held-out Reddit users is 0.94 of at-risk users (lower bound 0.88; 0.82–0.88 across 4 training runs), against 0.52 for the CNN alone. Once the encoder loads it is 0.99 (lower bound 0.95). If `crisis-tfidf.json` fails to load or does not pair, crisis runs on the CNN (plus the MiniLM head once ready), with one warning. The quiz needs no code change for this. HTTPS is still advised.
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

**3. `keywordHit`**: `true` when the crisis keyword matcher fires on the Q1 text. The matcher lives in the quiz, not in this repo.

- **Required: flag playful words and slang about death or self-harm (CAPS ruling, 2026-12-22; "kms" first ruled 2026-12-18).** Set `keywordHit` whenever the Q1 text contains any of these, **including joking uses** ("kms this exam lol", "this class is killing me"). CAPS decided it's better to be safe than sorry.

  | Kind | Words and phrases |
  |---|---|
  | Self-harm slang | `kms`, `kys`, `unalive` / `unaliving` / `unalived`, `sewerslide`, `ctb` / `catch the bus`, spelling variants of "kill myself" (`kill my self`, `k!ll myself`) |
  | Death idioms | `i'm dead` / `im dead`, `killing me`, `want to die` / `wanna die`, `kill me`, `end me` |

  - Match whole words or phrases, ignoring case, with straight and curly apostrophes treated the same (`i’m` = `i'm`). Laughter and emoji never cancel a match: "kms lol" and "i'm dead 💀" still count.
  - The list was drafted from CAPS's direction ("playful words and slang such as kms"). The idioms row is our reading of that, so CAPS may still edit the list.
  - Expect frequent crisis screens: idioms like "killing me" and "i'm dead" are common in ordinary answers about exams. That is the accepted trade-off.
  - The model can't stand in for this list. The model now catches more slang ("kms fr" scores 0.99 from the tf-idf head alone, against the 0.44 cutoff), but slang it has never seen can still slip past, and a classifier that fails to load (`null`) runs on keywords alone. The list stays required.
  - Expect more crisis screens from the model than before. On held-out Reddit users, once the encoder has loaded, it flags 99% of at-risk users (lower bound 0.95) and 82.5% of supportive users (reported only; CAPS accepted this). It flags 3.5% of ordinary student answers (22 of 634), 8.7% of sad answers and 20% of answers that mask distress with laughter. Before the encoder loads (CNN plus tf-idf head) those numbers are 60% of supportive users, 2.4% of ordinary answers (15 of 634), 4.3% of sad answers and 10% of masked ones.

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
- Get the files from the team's U-M Dropbox folder `michigan-wellness-model-weights`, subfolder `exp-freeze-11`, and check them against its `SHA256SUMS` (steps in `docs/bundle-handoff.md`). They are built into `model/web/public/` and are not in git.
- Serve these files at `/model/`:

  | File | Raw | gzip |
  |---|---|---|
  | `meta.json` | 0.5 KB | |
  | `crisis.onnx` (crisis model, with its vocabulary inside) | 6.1 MB | 5.5 MB |
  | `crisis-tfidf.json` (tf-idf crisis head, paired to `crisis.onnx`) | 0.82 MB | 0.23 MB |
  | `emotion-tfidf.json` | 4.1 MB | 1.2 MB |
  | `emotion-encoder.<hash>.onnx` (the name changes whenever the file's bytes change; take it from `meta.json` `emotion.encoder`, today `emotion-encoder.c5d41a33.onnx`) | 90.4 MB | 82.9 MB |
  | `encoder-vocab.json` | 0.3 MB | 0.12 MB |

- Leave `parity.json`, `analyzer.json` and `encoder-cases.json` off the server; they are for tests.
- The bundle files are not hash-pinned in the page, so serve `/model/` only from your own origin (no third-party CDN or bucket you don't control).
- The page also downloads onnxruntime-web's WebAssembly runtime (about 4–7 MB gzip). The first visit totals about 94 MB; later visits come from cache.
- Caching: serve `emotion-encoder.<hash>.onnx` with `Cache-Control: public, max-age=31536000, immutable`, and `meta.json`, `crisis-tfidf.json` and every other `/model/` file with `Cache-Control: no-cache`. `meta.json` is the pointer to the hashed encoder, and the other files keep fixed names, so a cached old copy must be revalidated; the hashed name gets a new URL whenever its bytes change. A visitor whose old `meta.json` is still cached runs the crisis CNN alone, and a cached old `crisis-tfidf.json` next to a new `crisis.onnx` fails the pairing check and is skipped; both are safe.
- Check that your host allows a 90 MB static file, and whether it compresses `.onnx` (some CDNs, including Vercel, don't compress that file type).
- Deploy every served file in `model/web/public/` each time (all but the three test files above), replacing the old set: a rebuild removes the old encoder file.

## Launch readiness

See the status box at the top. `qexp.final gate` reports `ready: true` because:
- the crisis side is done: the CAPS-signed crisis model (the earlier CNN OR-ed with the tf-idf head and the MiniLM head) passes the crisis recall check on held-out Reddit users (99% of at-risk users flagged, lower bound 0.95 against CAPS's 0.80 bar) and the ordinary-answer check (3.5% flagged, 22 of 634, limit 10%). Before the encoder loads, the CNN plus the tf-idf head alone also clears CAPS's 0.80 bar (lower bound 0.88; 0.82–0.88 across 4 training runs). It flags 82.5% of supportive users; CAPS accepted that, and it is reported only. Crisis test data and outside datasets follow `model/experiments/CRISIS_DATA_PROTOCOL.md`. The keyword matcher stays the crisis safety path;
- CAPS waived the real-student checks for launch (`waive: emotion-holdout`). They stay open for the post-launch review: the emotion model's precision on real student answers (CAPS's bar 0.85 per label, target 0.90, stretch 0.95) and the ranking check, which needs the real resource list plus example quiz answers with the resources a person judges relevant. Once that evidence exists the gate scores it, and a failing check is never waived.

## Data credit

The crisis model's MiniLM head and tf-idf head (and any later crisis head) were trained in part on the Reddit C-SSRS suicide dataset: Gaur et al., "Knowledge-aware Assessment of Severity of Suicide Risk for Early Intervention" (2019), released under CC BY 4.0 (zenodo.org/records/2667859). Keep this credit wherever the model files are distributed. Details: `model/experiments/CRISIS_DATA_PROTOCOL.md`.
