**Status:** implemented

# Crisis-first loading in the browser classifier

**Goal (one sentence):** crisis detection works as soon as `meta.json` and `crisis.onnx` (about 5.5 MB gzip) are loaded and validated, and no emotion-side failure (load, config or per-call scoring) can take it away.

**Task type:** browser port. No model, data, bundle or threshold changes.

**Unchanged contract:** `createClassifier()` returns `{ classify, meta }` or `null`. `classify(text)` returns `{ emotions, crisisScore }` or `null`. `route.js` is not edited. Crisis wins (keyword hit or `crisisScore >= meta.crisisThreshold`), emotion only breaks ties (R14), and any crisis-side failure returns `null`.

## Acceptance criteria

- [x] `createClassifier()` resolves with a non-null classifier while every emotion-side load is a promise that never settles. Each parity text then returns `crisisScore` within `parityTolerance` of `parity.json` and all 7 emotions at 0, with no `console.warn`. This holds for all 3 fixture bundles and for `QCNN_BUNDLE_DIR=public`. (Task 1 test `resolves before the emotion side ... never resolves`, run in Task 2 and Task 4)
- [x] When every emotion-side load rejects: same result, and exactly 1 `console.warn`. (Task 1 test `... when its load rejects`)
- [x] An invalid `meta.emotion` (unknown type, bad weights, bad maxTokens), reversed emotion labels, a missing emotion file, a missing vocab, or a missing or corrupt encoder: the classifier is non-null, `crisisScore` matches parity, emotions are all 0, and there is exactly 1 warn. (Task 1 test `scores crisis alone for a bad emotion bundle`)
- [x] If emotion scoring throws on one call, that call returns the real `crisisScore` with all-0 emotions and 1 warn that does not contain the text. The next call scores emotion again. (Task 1 test `keeps the crisis score when emotion scoring throws on one call`)
- [x] If `crisis.onnx` fails to load or is corrupt, `createClassifier()` returns `null`. If the crisis session run rejects, `classify()` returns `null`. (Task 1 tests `resolves null when crisis.onnx fails to load or is corrupt` and `resolves null when the crisis session run rejects`)
- [x] All existing guarantees still pass: Python parity, no-token zeros without a session run, the vocab checks, no network on classify, null on invalid meta. (Task 2 `npx vitest run`: 75 passed, 1 skipped)
- [x] All-zero emotions route exactly like `model: null`. (Task 1 `route.test.js` test `all-zero emotions rank exactly like a null model`)
- [x] `docs/q1-model-handoff.md` says that `createClassifier()` now resolves before the encoder arrives, and that emotions are 0 until it does. (Task 3 grep)
- [x] Nothing under `model/web/public/` changes. (Task 4 `git status --porcelain model/web/public` prints nothing)

## Traced artifacts

| Artifact | Written by | Read by | Cached / pinned | Served |
|---|---|---|---|---|
| `model/web/src/classify.js` | hand-edited (this plan) | quiz app import (`docs/q1-model-handoff.md:14`); `model/web/test/classify.test.js`; `qexp/browser.py:356` `record_parity` runs that test file | frozen at `exp-freeze-3` (`protocol.py:83-87`: any change under `model/` that is not append_only, regenerated or unfrozen is reported). It is not hashed in `bundle_sha256`: `browser.py:352` hashes bundle files only. | Yes, as part of the quiz's JS bundle, not under `/model/` |
| `model/web/test/classify.test.js`, `model/web/test/route.test.js` | hand-edited | vitest, `record_parity` | frozen (the `unfrozen = ["tests"]` entry means `model/tests`, not `model/web/test`) | No |
| `docs/q1-model-handoff.md` | hand-edited | teammates | outside `model/`, so not checked by the freeze (`_root` = `model/`, `protocol.py:22`) | No |
| `model/web/public/*` | `qexp.browser bundle` | `classify.js` at runtime | `bundle_sha256` in `final/quiz-effect.json` (`final.py:208-211`) | Yes. **Not touched.** |
| `.claude/agents/model-integrator.md:13` | owner | integrator agent | | No. It says "Any failure while loading or scoring must still return null". That now conflicts for emotion failures. See Decisions. |

Callers of `createClassifier`: `grep -rn createClassifier --exclude-dir=node_modules` shows only the handoff doc, plans/specs and `classify.test.js`. No in-repo app code calls it.

## Measurements (all measured on this tree, prototype in `/private/tmp/claude-501/s/082386693297/scratchpad/crisis-first/web/`)

- Baseline, repo, `cd model/web && npx vitest run`: **measured** `Tests 63 passed | 1 skipped (64)`. `QCNN_BUNDLE_DIR=public npx vitest run test/classify.test.js`: **measured** `10 passed (10)`.
- New tests against the **current** `classify.js` (prototype tests plus old src): **measured** 11 failed on fixtures (`emotion throws on one call` x3, `never resolves` x3 (by timeout), `rejects` x3, `bad emotion bundle` x2) and 4 failed on public. So the tests catch the bug.
- Prototype `classify.js` plus the new tests, in the scratchpad copy with `scripts/`: **measured** `Test Files 7 passed (7)`, `Tests 75 passed | 1 skipped (76)`. Public `classify + tfidf + wordpiece` (the `record_parity` set): `21 passed (21)`. Repeated 3x with the same result each time (flakiness check; vitest's `vi.waitFor` is used).
- Resolve time vs emotion-ready time, public bundle, Node, local disk (`timing.mjs`, 3 runs each): **measured** old resolve 200-214 ms (emotion ready 221-234 ms); new resolve 120-124 ms (emotion ready 220-223 ms). Local disk hides the network. **Predicted** for the browser: resolve ≈ time to download `crisis.onnx` (5.5 MB gzip) instead of all of `/model/*` (about 90 MB gzip, handoff:69-78), because the emotion fetches start only after the crisis session exists.
- Crisis scoring while the 90 MB encoder session is still being created (`concurrent.mjs`, public, 3 runs): **measured** 147 parity texts, 6 got zero emotions (still loading or no tokens), max |crisis − parity| = 1.49e-7 (tolerance 1e-4).
- `classify.js` size: **measured** raw 3675 → 4191 B, `gzip -9` 1455 → 1697 B.

## Design decisions (settled)

1. **Load order:** `meta.json`, then `crisis.onnx`, then `crisisVocab` and the crisis session. Only then does the emotion side start, in the background (one un-awaited promise with a rejection handler). Emotion is not fetched in parallel with crisis, so it cannot compete with `crisis.onnx` for bandwidth on a slow link. If crisis fails, no orphan 83 MB download starts. Cost: emotion-ready time = crisis + encoder, about 6 % later (5.5 of about 94 MB, **predicted** from handoff sizes).
2. **Invalid `meta.emotion` at load only disables emotion; it no longer nulls the classifier.** `meta.emotion` is read only by the emotion engine. The crisis side has its own checks (threshold range, labels, maxLen at `classify.js:22`; vocab identity via `crisisVocab`, `onnxmeta.js:57-65`). Nulling the classifier on a bad emotion config would drop crisis detection for an emotion-only defect, which is the failure this plan removes. The checks on `meta.crisisThreshold`, `labels` and `maxLen` stay fatal (null).
3. **No new "emotion ready" field.** All-zero emotions route exactly like `model: null`: crisis uses only `crisisScore` (`route.js:4`). The emotion tie-break sums `model.emotions[e] || 0` (`route.js:12`), so every resource gets 0. The sort then falls through to the id order (`route.js:20`), the same as the `model ? … : 0` null branch. The handoff's yes/no cutoff (0.35) reads all-0 as "no category present", which is the honest answer when emotion is unknown. Task 1 adds a route test that pins this equivalence.
4. **Warn policy:** an emotion load failure warns once. Emotion scoring throws (and emotion calls that time out after 2 s) share that one warn: at most one emotion warn per classifier (updated by owner decision (c)). The warn holds only `e?.message`, never text or scores. A throw on one call does not disable emotion for later calls. The crisis-side failure keeps its warn, reworded to name crisis.
5. **Empty-token input:** unchanged (`classify.js:65`): zeros, `crisisScore: 0`, no session run.

## Tasks

### Task 1: tests first (they must fail on today's `classify.js`)

Files: `model/web/test/classify.test.js`, `model/web/test/route.test.js`. Reuse the existing loaders, `describe.each(DIRS)`, the `ort.InferenceSession.create` spy pattern and `withVocab`. Apply exactly the diff in Appendix B. It contains:

- helpers after `afterEach`: `ZEROS`; `top(parity)`, the most crisis-like parity text (`parity[0]` is the empty string, **measured**); `hang = () => new Promise(() => {})`; `ready(c)`, which is `vi.waitFor` until `classify('i feel sad').emotions.joy > 0` (timeout 30 s, interval 20 ms).
- `matches Python probabilities` and `returns zeros and never runs a session…`: `await ready(c)` after create. The second test also calls `run.mockClear()` after `ready`.
- `resolves null when a session run rejects` becomes `resolves null when the crisis session run rejects`. Break session index 0 (crisis is now always created first, before the emotion side starts), wait until `n === sessions`, then expect `null`. The old index `sessions - 1` broke the **emotion** session on the CNN and encoder bundles.
- new `keeps the crisis score when emotion scoring throws on one call`. Arm a one-shot throw: on session index 1 for the CNN and encoder bundles, or on the tf-idf `intercept` iterator for `tfidf_lr` (it has no emotion session). Expect all-0 emotions, crisis within `tol` of `top(parity).crisis`, exactly 1 warn that does not contain the text, and full parity emotions on the next call.
- new pair `resolves before the emotion side and scores crisis alone when its load never resolves / rejects`. Every non-crisis `loadBytes` and every non-meta `loadJson` hangs or rejects. `createClassifier` raced against a 2 s timer must win and be non-null. Every parity text gives all-0 emotions and crisis within `tol`. Warn count is 0 (hang) or 1 (reject).
- new `resolves null when crisis.onnx fails to load or is corrupt`: a rejecting crisis loader and the bytes `[1,2,3]` each give `null`; 2 warns.
- `resolves null for a bad emotion bundle` becomes `scores crisis alone for a bad emotion bundle`. Same cases. Each must give a non-null classifier, exactly 1 warn (awaited with `vi.waitFor`), all-0 emotions and crisis within `tol`.
- `route.test.js`: `all-zero emotions rank exactly like a null model (crisis-only classifier)`.

Test hygiene invariant: every test whose classifier's emotion side fails awaits its warn before it ends, so a late background warn cannot land in the next test's spy.

Check (repo, still on today's `classify.js`):
```
cd /Users/larrywang/umich-wellness-mproduct/model/web && npx vitest run test/classify.test.js test/route.test.js
```
Expected: **measured** (same tests with the old src in the scratchpad): 11 failed. They are `keeps the crisis score…` x3, `…never resolves` x3, `…rejects` x3, and `scores crisis alone for a bad emotion bundle` x2 (tfidf, encoder; skipped on CNN). The route test passes, because `route.js` already behaves this way.

### Task 2: `classify.js`

File: `model/web/src/classify.js`. Replace the file with Appendix A. Shape:

- `async function loadEmotion(meta, { loadBytes, loadJson }, run)` moves the engine pick, the `meta.emotion` checks, the emotion file loads, `createTfidf`, the label check, `createWordPiece` and the emotion session creation out of `createClassifier` unchanged. Every former `return null` becomes a `throw`. It returns `emotionScores(text, ids)`.
- `createClassifier(loaders = defaults)` loads `meta.json`, keeps its fatal checks, then `await loaders.loadBytes('crisis.onnx')`, `crisisVocab`, and the crisis session. Then `loadEmotion(meta, loaders, run).then((f) => { emotionScores = f; }, off)`, where `off` warns once and returns `null`.
- `classify`: same no-token path. Then `const [e, c] = await Promise.all([emotionScores?.(s, ids).catch(off), run(crisis, ids).catch(() => null)])`. If `!c`, return `null`. Otherwise return the emotions (or `zeros()` when `e` is null) and `crisisScore: c[0]`.

Check:
```
cd /Users/larrywang/umich-wellness-mproduct/model/web && npx vitest run
cd /Users/larrywang/umich-wellness-mproduct/model/web && QCNN_BUNDLE_DIR=public npx vitest run test/classify.test.js test/tfidf.test.js test/wordpiece.test.js
```
Expected: **measured** in the scratchpad copy: `Test Files 7 passed (7)`, `Tests 75 passed | 1 skipped (76)` (actual: 76); public `21 passed (21)`.

### Task 3: handoff doc

File: `docs/q1-model-handoff.md`.
- Line 17 comment becomes: `// resolves once meta.json and crisis.onnx (about 5.5 MB) load; the emotion model keeps loading in the background; null only if the crisis side fails`.
- After line 25, add: "Until the emotion model has loaded, or if it fails to load or score, `classify()` returns the real `crisisScore` with all seven emotions at 0. `route()` treats that the same as no emotion tie-break, so you need no special case."
- Line 81 becomes: "`createClassifier()` now resolves as soon as `crisis.onnx` arrives, before the encoder. On a slow or failed encoder download, crisis scoring still works and emotions stay 0 (one `console.warn` that names no text or scores). It resolves `null` only if `meta.json` or `crisis.onnx` fails; then it is rules and keywords only."
- Line 3: change "frozen at `exp-freeze-3`" to "`exp-freeze-4`".

Check:
```
grep -n "before the encoder" /Users/larrywang/umich-wellness-mproduct/docs/q1-model-handoff.md
grep -c "exp-freeze-4" /Users/larrywang/umich-wellness-mproduct/docs/q1-model-handoff.md
```
Expected: **predicted** (text written in this task): 1 matching line; count `1`.

### Task 4: scope and freeze check (integrator), then the owner re-tags

```
cd /Users/larrywang/umich-wellness-mproduct && git status --porcelain model/web/public model/experiments
cd /Users/larrywang/umich-wellness-mproduct/model && .venv/bin/python -c "from qexp.protocol import load_protocol, check_frozen; check_frozen(load_protocol())"
```
Expected: **predicted**. The first command prints nothing, because no bundle or experiment file is touched. The second raises `RuntimeError: freeze check failed:` and lists exactly `frozen path changed since exp-freeze-3: web/src/classify.js`, `web/test/classify.test.js` and `web/test/route.test.js`. The deciding condition is `protocol.py:85-87` (path not under append_only, regenerated or unfrozen). **Measured** today: `check_frozen ok`.

Owner (not the integrator): commit the change. Set `tag = "exp-freeze-4"` in `model/experiments/protocol.toml [freeze]`, with a comment such as `exp-freeze-4: crisis-first loading`. Commit, then `git tag exp-freeze-4`, as was done for `exp-freeze-3` (`6d680c9`, a one-line protocol.toml change). Re-run the second command; **predicted** it then raises nothing.

## Risk checklist

1. **Served-file privacy:** n/a for `/model/`. No file under `model/web/public/` changes (Task 4 check). `classify.js` reaches students through the quiz bundle. The new code adds only two fixed warn strings plus `e?.message`, with no paths, names, timestamps or training text (`classify.js.diff`). Emotion warns (at most one per classifier, updated by owner decision (c)) are tested not to contain the input text (Task 1 `keeps the crisis score…`).
2. **Trust boundaries:** **risk**, guarded by Task 1. The checks on meta (threshold, labels, maxLen) and crisis (`crisisVocab` size and identity) are unchanged and still fatal (`resolves null when meta is invalid`, the vocab tests, `resolves null when crisis.onnx fails to load or is corrupt`). Bad emotion inputs (unknown type, weights, maxTokens, reversed labels, missing or corrupt files) now end in all-0 emotions plus the real crisis score (`scores crisis alone for a bad emotion bundle`). Pre-existing and unchanged: the encoder output length is not checked. A crafted encoder could yield `NaN` emotions, and `route.js:12` maps `NaN || 0` to 0, so that is harmless to routing. Not fixed here.
3. **Shortcuts and eval independence:** n/a. No data or training change.
4. **Freeze and append-only:** **risk**, guarded by Task 4. Touched paths `model/web/src/classify.js`, `model/web/test/classify.test.js` and `model/web/test/route.test.js` are frozen (covered by `protocol.py:83-87`). `docs/q1-model-handoff.md` is outside `model/`. No append-only path is touched. The owner bumps to `exp-freeze-4`.
5. **Variance:** n/a for training (none). The test runs were repeated 3x on fixtures and on public with identical counts (**measured**), and the timing runs 3x (spread under 15 ms).
6. **Stale state:** **risk**, guarded by Task 4 and Decision (a). `final/quiz-effect.json` `browser_parity` was recorded with today's `classify.test.js`. The gate re-checks only bundle hashes (`final.py:208-211`), so the record silently survives a `classify.js` change. The scoring math is moved, not changed, and the public parity suite passes (**measured**), but the record is not re-run. No generated fixtures or bundle hashes go stale: `public/` and `test/fixtures*` are unchanged.
7. **Fail-safe:** **risk**, guarded by Task 1. Crisis load or scoring failure gives `null` (`resolves null when crisis.onnx fails…`, `resolves null when the crisis session run rejects`). A crisis failure can never surface as `crisisScore: 0`: `classify` returns `null` when `c` is null. Emotion failures can no longer remove crisis (the hang/reject/throw/bad-bundle tests). `route.js` is untouched, so crisis-first routing is unchanged. Crisis scores while the encoder is loading match parity to 1.49e-7 (**measured**, `concurrent.mjs`).
8. **Browser cost:** served payload unchanged (0 bytes). `classify.js` +516 B raw / +242 B gzip (**measured**). Time until the crisis model can score: **predicted** about 5.5 MB gzip of download instead of about 94 MB (handoff:69-78), because emotion fetches start after crisis. Parity reached: crisis max diff 1.49e-7; emotion within 1e-4 per the public parity test (**measured**).

## Decisions I could not settle from the code

a. Should the owner re-run `python -m qexp.browser parity cand-t75` after `exp-freeze-4`, so that `quiz-effect.json` records parity under the new `classify.js`? It rebuilds `public/` (needs the HF cache). The gate does not demand it (`final.py:208-211` checks bundle hashes only).
b. `.claude/agents/model-integrator.md:13` says "Any failure while loading or scoring must still return `null`." Under this plan that holds for the crisis side only. The owner should reword it to "any crisis-side failure", or the integrator may refuse Task 2. This plan does not edit agent config.
c. Should repeated per-call emotion throws also warn every time, as designed here (one warn per failing call), or only once per classifier?

## Appendix (the scratchpad can be cleared; these are the prototype files verbatim)

### A. `model/web/src/classify.js` after Task 2

```js
import * as ort from 'onnxruntime-web';
import { tokenize, encode } from './tokenize.js';
import { createTfidf } from './tfidf.js';
import { createWordPiece } from './wordpiece.js';
import { crisisVocab } from './onnxmeta.js';

const get = async (path) => {
  const r = await fetch(path);
  if (!r.ok) throw new Error(String(r.status));
  return r;
};
const defaults = {
  loadBytes: async (n) => new Uint8Array(await (await get(`/model/${n}`)).arrayBuffer()),
  loadJson: async (n) => (await get(`/model/${n}`)).json(),
};
const ENGINES = ['cnn', 'tfidf_lr', 'tfidf_encoder']; // meta.emotion.type; bundles without meta.emotion run the CNN

// Builds emotionScores(text, ids) -> 7 probabilities, or throws. Only ever called in the background.
async function loadEmotion(meta, { loadBytes, loadJson }, run) {
  const engine = meta.emotion?.type ?? 'cnn';
  if (!ENGINES.includes(engine)) throw new Error(`unknown emotion type ${engine}`);
  const em = meta.emotion;
  const mix = engine === 'tfidf_encoder';
  if (mix) {
    const w = em.weights;
    const okW = Array.isArray(w) && w.length === 2 && w.every((x) => Number.isFinite(x) && x > 0) && Math.abs(w[0] + w[1] - 1) < 1e-9;
    if (!okW || !(Number.isInteger(em.maxTokens) && em.maxTokens >= 2 && em.maxTokens <= 256)) throw new Error('bad meta.emotion');
  }
  const [emotionSource, encBytes, encVocab] = await Promise.all([
    engine === 'cnn' ? loadBytes('emotion.onnx') : loadJson(em.file),
    mix ? loadBytes(em.encoder) : null, mix ? loadJson(em.vocab) : null,
  ]);
  if (engine === 'cnn') {
    const session = await ort.InferenceSession.create(emotionSource);
    return async (text, ids) => run(session, ids);
  }
  const model = createTfidf(emotionSource);
  if (model.labels.some((l, i) => l !== meta.labels[i])) throw new Error('emotion labels do not match meta');
  if (!mix) return async (text) => model.predict(text);
  const wp = createWordPiece(encVocab, em.maxTokens);
  const enc = await ort.InferenceSession.create(encBytes);
  const [w0, w1] = em.weights;
  return async (text) => {
    const a = model.predict(text);
    const ids = wp(text);
    const e = (await enc.run({ ids: new ort.Tensor('int64', BigInt64Array.from(ids, BigInt), [1, ids.length]) })).probs.data;
    return a.map((x, k) => w0 * x + w1 * e[k]);
  };
}

// Resolves once meta.json and crisis.onnx are validated; the emotion side loads in the background and scores 0 until ready.
export async function createClassifier(loaders = defaults) {
  try {
    const meta = await loaders.loadJson('meta.json');
    const t = meta.crisisThreshold;
    if (!(Number.isFinite(t) && t > 0 && t < 1) || meta.labels?.length !== 7 || meta.maxLen !== 64) return null;
    const cb = await loaders.loadBytes('crisis.onnx');
    const vocab = crisisVocab(cb); // throws if missing or not this model's -> warn + null below
    const index = new Map(vocab.map((t, i) => [t, i]));
    const run = async (s, ids) => (await s.run({ ids: new ort.Tensor('int64', ids, [1, meta.maxLen]) })).probs.data;
    const crisis = await ort.InferenceSession.create(cb);
    const zeros = () => Object.fromEntries(meta.labels.map((l) => [l, 0]));
    const off = (e) => { console.warn('emotion model unavailable; crisis model still runs:', e?.message); return null; }; // never the text or scores
    let emotionScores = null;
    loadEmotion(meta, loaders, run).then((f) => { emotionScores = f; }, off);

    const classify = async (text) => {
      const s = typeof text === 'string' ? text : '';
      const tokens = tokenize(s);
      if (!tokens.length) return { emotions: zeros(), crisisScore: 0 };
      const ids = encode(tokens, index, meta.maxLen);
      const [e, c] = await Promise.all([emotionScores?.(s, ids).catch(off), run(crisis, ids).catch(() => null)]);
      if (!c) return null; // crisis failed: rules-only fallback, never a 0 posing as a score
      return { emotions: e ? Object.fromEntries(meta.labels.map((l, i) => [l, e[i]])) : zeros(), crisisScore: c[0] };
    };
    return { classify, meta };
  } catch (e) {
    console.warn('crisis model unavailable; quiz runs on rules only:', e?.message); // never the text or scores
    return null;
  }
}
```

### B. Task 1 diff (`classify.test.js`, `route.test.js`)

```diff
--- /Users/larrywang/umich-wellness-mproduct/model/web/test/classify.test.js	2026-12-15 15:35:21
+++ b/model/web/test/classify.test.js	2026-12-15 21:05:01
@@ -17,6 +17,12 @@
 
 afterEach(() => vi.restoreAllMocks());
 
+const ZEROS = Array(7).fill(0);
+const top = (parity) => parity.reduce((a, b) => (b.crisis > a.crisis ? b : a)); // the most crisis-like parity text
+const hang = () => new Promise(() => {});
+// The emotion side loads in the background: wait until a scored text gets real emotion values.
+const ready = (c) => vi.waitFor(async () => expect((await c.classify('i feel sad')).emotions.joy).toBeGreaterThan(0), { timeout: 30000, interval: 20 });
+
 describe.each(DIRS)('classifier %s', (dir) => {
   const p = (n) => new URL(n, dir);
   const loadBytes = async (n) => new Uint8Array(readFileSync(p(n)));
@@ -29,6 +35,7 @@
   it('matches Python probabilities', async () => {
     expect(parity.length).toBeGreaterThanOrEqual(11);
     const c = await createClassifier({ loadBytes, loadJson });
+    await ready(c);
     for (const e of parity) {
       const r = await c.classify(e.text);
       c.meta.labels.forEach((l, i) => expect(Math.abs(r.emotions[l] - e.emotion[i]), e.text).toBeLessThanOrEqual(tol));
@@ -45,6 +52,8 @@
       return s;
     });
     const c = await createClassifier({ loadBytes, loadJson });
+    await ready(c);
+    run.mockClear();
     for (const t of ['', '   ', '🙂']) {
       const r = await c.classify(t);
       expect(r.crisisScore).toBe(0);
@@ -79,18 +88,76 @@
     expect(warn).toHaveBeenCalledTimes(bad.length);
   });
 
-  it('resolves null when a session run rejects', async () => {
+  it('resolves null when the crisis session run rejects', async () => {
     const create = ort.InferenceSession.create.bind(ort.InferenceSession);
     let n = 0;
     vi.spyOn(ort.InferenceSession, 'create').mockImplementation(async (...a) => {
       const s = await create(...a);
-      if (n++ === sessions - 1) s.run = async () => { throw new Error('boom'); }; // crisis is created first
+      if (n++ === 0) s.run = async () => { throw new Error('boom'); }; // crisis is created first, before the emotion side starts
       return s;
     });
     const c = await createClassifier({ loadBytes, loadJson });
+    await vi.waitFor(() => expect(n).toBe(sessions));
     expect(await c.classify('i am happy')).toBeNull();
   });
 
+  it('keeps the crisis score when emotion scoring throws on one call', async () => {
+    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
+    let armed = false;
+    const create = ort.InferenceSession.create.bind(ort.InferenceSession);
+    let n = 0;
+    vi.spyOn(ort.InferenceSession, 'create').mockImplementation(async (...a) => {
+      const s = await create(...a);
+      if (n++ === 1) { const r = s.run.bind(s); s.run = async (...x) => { if (armed) { armed = false; throw new Error('boom'); } return r(...x); }; }
+      return s;
+    });
+    // tfidf_lr has no emotion session: make predict() throw by arming its intercept iterator
+    const lj = sessions === 2 ? loadJson : async (n) => {
+      const d = await loadJson(n);
+      if (n !== meta.emotion.file) return d;
+      const it = d.intercept;
+      return { ...d, intercept: { length: it.length, [Symbol.iterator]: () => { if (armed) { armed = false; throw new Error('boom'); } return it[Symbol.iterator](); } } };
+    };
+    const c = await createClassifier({ loadBytes, loadJson: lj });
+    await ready(c);
+    const e = top(parity);
+    armed = true;
+    const r = await c.classify(e.text);
+    expect(armed).toBe(false);
+    expect(Object.values(r.emotions)).toEqual(ZEROS);
+    expect(Math.abs(r.crisisScore - e.crisis)).toBeLessThanOrEqual(tol);
+    expect(warn).toHaveBeenCalledTimes(1);
+    expect(JSON.stringify(warn.mock.calls)).not.toContain(e.text);
+    const again = await c.classify(e.text); // the next call scores emotion again
+    c.meta.labels.forEach((l, i) => expect(Math.abs(again.emotions[l] - e.emotion[i])).toBeLessThanOrEqual(tol));
+  });
+
+  for (const [name, fail] of [['never resolves', hang], ['rejects', async () => { throw new Error('404'); }]]) {
+    it(`resolves before the emotion side and scores crisis alone when its load ${name}`, async () => {
+      const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
+      const lb = async (n) => (n === 'crisis.onnx' ? loadBytes(n) : fail());
+      const lj = async (n) => (n === 'meta.json' ? loadJson(n) : fail());
+      const c = await Promise.race([createClassifier({ loadBytes: lb, loadJson: lj }), new Promise((r) => setTimeout(() => r("timeout"), 2000))]);
+      expect(c).not.toBe('timeout');
+      expect(c).not.toBeNull();
+      if (fail !== hang) await vi.waitFor(() => expect(warn).toHaveBeenCalledTimes(1));
+      for (const e of parity) {
+        const r = await c.classify(e.text);
+        expect(Object.values(r.emotions), e.text).toEqual(ZEROS);
+        expect(Math.abs(r.crisisScore - e.crisis), e.text).toBeLessThanOrEqual(tol);
+      }
+      expect(warn).toHaveBeenCalledTimes(fail === hang ? 0 : 1);
+    });
+  }
+
+  it('resolves null when crisis.onnx fails to load or is corrupt', async () => {
+    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
+    const lb = async (n) => { if (n === 'crisis.onnx') throw new Error('404'); return loadBytes(n); };
+    expect(await createClassifier({ loadBytes: lb, loadJson })).toBeNull();
+    expect(await createClassifier({ loadBytes: async (n) => (n === 'crisis.onnx' ? new Uint8Array([1, 2, 3]) : loadBytes(n)), loadJson })).toBeNull();
+    expect(warn).toHaveBeenCalledTimes(2);
+  });
+
   it('makes no network request on classify', async () => {
     const c = await createClassifier({ loadBytes, loadJson });
     const f = vi.spyOn(globalThis, 'fetch');
@@ -122,7 +189,7 @@
     }
   });
 
-  it.runIf(Boolean(meta.emotion))('resolves null for a bad emotion bundle', async () => {
+  it.runIf(Boolean(meta.emotion))('scores crisis alone for a bad emotion bundle', async () => {
     const doc = await loadJson(meta.emotion.file);
     const cases = {
       'reversed labels': async (n) => (n === meta.emotion.file ? { ...doc, labels: [...doc.labels].reverse() } : loadJson(n)),
@@ -138,7 +205,19 @@
       lb['missing encoder'] = async (n) => { if (n === meta.emotion.encoder) throw new Error('404'); return loadBytes(n); };
       lb['corrupt encoder'] = async (n) => (n === meta.emotion.encoder ? new Uint8Array([1, 2, 3]) : loadBytes(n));
     }
-    for (const [name, lj] of Object.entries(cases)) expect(await createClassifier({ loadBytes, loadJson: lj }), name).toBeNull();
-    for (const [name, b] of Object.entries(lb)) expect(await createClassifier({ loadBytes: b, loadJson }), name).toBeNull();
+    const e = top(parity);
+    const check = async (name, loaders) => {
+      const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
+      const c = await createClassifier(loaders);
+      expect(c, name).not.toBeNull();
+      await vi.waitFor(() => expect(warn, name).toHaveBeenCalledTimes(1));
+      const r = await c.classify(e.text);
+      expect(Object.values(r.emotions), name).toEqual(ZEROS);
+      expect(Math.abs(r.crisisScore - e.crisis), name).toBeLessThanOrEqual(tol);
+      expect(warn, name).toHaveBeenCalledTimes(1);
+      warn.mockRestore();
+    };
+    for (const [name, lj] of Object.entries(cases)) await check(name, { loadBytes, loadJson: lj });
+    for (const [name, b] of Object.entries(lb)) await check(name, { loadBytes: b, loadJson });
   });
 });
--- /Users/larrywang/umich-wellness-mproduct/model/web/test/route.test.js	2026-12-01 18:42:07
+++ b/model/web/test/route.test.js	2026-12-15 21:06:17
@@ -23,6 +23,10 @@
     expect(route(A, R, opts).screen).toBe('results');
     expect(route(A, R, { ...opts, keywordHit: true }).screen).toBe('crisis');
   });
+  test('all-zero emotions rank exactly like a null model (crisis-only classifier)', () => {
+    const rs = [mk('z', { emotions: ['sadness'] }), mk('b', { speed: ['now'] }), mk('a', { emotions: ['fear'] }), mk('c'), mk('y', { emotions: ['joy'] })];
+    expect(route(A, rs, { ...opts, model: { emotions: Z, crisisScore: 0.1 } })).toEqual(route(A, rs, opts));
+  });
   test('something-else goes to browse', () =>
     expect(route({ ...A, q3: 'something-else' }, R, opts)).toEqual({ screen: 'browse', dimension: 'emotional' }));
   test('Q3 match outranks emotion-only match', () => {
```
