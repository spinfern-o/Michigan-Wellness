# Q1 model handoff: plugging the emotion and crisis model into the quiz

For whoever builds the quiz's multiple-choice questions (MCQs), resource list and crisis keyword matcher. The model code lives in `model/web/`; this page is the contract between it and the quiz.

> **Status: demo and testing only. Do not put this model in front of real students yet.**
>
> The model is not cleared for students until all of these are done, in this order:
> 1. **CAPS reviews the crisis training data and vocabulary.** That covers the crisis rows that name a method or place of harm, and their remaining slang questions (playful slang and death idioms, joking or not, are already decided: they count as crisis; CAPS may still edit the idioms row). The open questions are in `model/data/augment/crisis_slang.prompt.md`.
> 2. **The crisis model is retrained** on the CAPS-approved data, with a vocabulary rebuilt from that data. Today's crisis model reads words like "suicidal" and "kms" as unknown. The retrain waits for step 1; nobody starts it before CAPS answers.
> 3. **The retrained model passes**: it misses no crisis line the current model catches, across several training runs, on test sentences written by students or the team (not by Claude), and CAPS signs it off.
> 4. **`cd model && .venv/bin/python -m qexp.final gate` reports `ready: true`.** CAPS's bars (2026-12-22): crisis recall lower bound ≥ 0.80 per user on the Reddit C-SSRS data, at most 10% of ordinary student answers flagged, and each emotion label's precision ≥ 0.85 on real student answers (target 0.90). Crisis false alarms on Reddit supportive users are reported, not gated. That also needs the real-student holdout evaluation and the ranking check (see the end of this page).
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

- **Loading.** `createClassifier()` resolves once `meta.json` and `crisis.onnx` (about 5.5 MB) have loaded. The emotion model (about 90 MB) keeps loading in the background. It resolves `null` only if the crisis side fails. It has no timeout, so never `await` it on the submit path: if it isn't ready, route with `model: null`. Each `classify()` call scores crisis first, then emotion; if the crisis run takes over 3 seconds, `classify()` resolves `null` (route with `model: null`), so a slow phone never freezes the submit button. A call can take up to about 5 seconds in the worst case (3 s crisis + 2 s emotion).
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
  - The model can't stand in for this list: today's crisis model misses most of this slang (for example "kms fr" scores 0.28, under the 0.44 cutoff).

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
- The bundle files are not hash-pinned in the page, so serve `/model/` only from your own origin (no third-party CDN or bucket you don't control), with immutable caching.
- The page also downloads onnxruntime-web's WebAssembly runtime (about 4–7 MB gzip). The first visit totals about 94 MB; later visits come from cache.
- Serve the `.onnx` files with long-lived caching (`Cache-Control: public, max-age=31536000, immutable`). Check that your host allows a 90 MB static file, and whether it compresses `.onnx` (some CDNs, including Vercel, don't compress that file type).

## Before real students use it

See the status box at the top. `qexp.final gate` reporting `ready: true` needs:
- the CAPS-approved, retrained crisis model, with CAPS sign-off and its recall checks; crisis test data and outside datasets follow `model/experiments/CRISIS_DATA_PROTOCOL.md` (CAPS accepted the Reddit C-SSRS dataset and its label mapping on 2026-12-22, so the gate now measures the crisis model on it: the shipped model flags only 49% of at-risk users and 32% of supportive users, and fails the crisis recall check (lower bound 0.43 against CAPS's 0.80 bar) while passing the ordinary-answer check (1.4% flagged, limit 10%); its false alarms on supportive users are reported only. That is why the keyword matcher stays the crisis safety path. CAPS has not signed off the crisis model itself);
- the real-student holdout evaluation of the emotion model, where every label's precision must be at least 0.85 (CAPS target 0.90, stretch 0.95);
- the ranking check, which needs the real resource list plus example quiz answers with the resources a person judges relevant.
