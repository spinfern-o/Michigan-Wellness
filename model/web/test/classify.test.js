import { describe, it, expect, vi, afterEach } from 'vitest';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import * as ort from 'onnxruntime-web';
import { createClassifier } from '../src/classify.js';
import { crisisVocab, encoderCrisis } from '../src/onnxmeta.js';
import { withVocab, withMeta } from './craft.js';

// lets a test replace the crisis tf-idf head's predict() output (createTfidf(doc, 1)); null passes through
const tfBad = vi.hoisted(() => ({ v: null }));
vi.mock('../src/tfidf.js', async (orig) => {
  const m = await orig();
  return { ...m, createTfidf: (doc, n) => { const r = m.createTfidf(doc, n); return n === 1 ? { ...r, predict: (t) => tfBad.v ?? r.predict(t) } : r; } };
});

ort.env.wasm.numThreads = 1;
ort.env.wasm.wasmPaths = new URL('../node_modules/onnxruntime-web/dist/', import.meta.url).pathname;

// QCNN_BUNDLE_DIR checks one real export; by default all fixture bundles run: CNN, TF-IDF, TF-IDF + encoder emotion, and the
// last with a crisis head on the encoder (crisis = max(CNN, head) once the encoder is ready; the CNN alone, crisisCnn, before).
const DIRS = process.env.QCNN_BUNDLE_DIR
  ? [pathToFileURL(`${resolve(process.env.QCNN_BUNDLE_DIR)}/`).href]
  : ['./fixtures/', './fixtures-tfidf/', './fixtures-encoder/', './fixtures-encoder-head/'].map((d) => new URL(d, import.meta.url).href);

afterEach(() => { vi.restoreAllMocks(); tfBad.v = null; });

const ZEROS = Array(7).fill(0);
const top = (parity) => parity.reduce((a, b) => (b.crisis > a.crisis ? b : a)); // the most crisis-like parity text
const hang = () => new Promise(() => {});
const cnn = (e) => e.crisisCnn ?? e.crisis; // the crisis score while the emotion side (and with it any head) is not ready or failed
const early = (e) => e.crisisEarly ?? cnn(e); // the same, once a paired crisis-tfidf.json has loaded (it loads right after crisis.onnx)
// The emotion side loads in the background: wait until a scored text gets real emotion values.
const ready = (c) => vi.waitFor(async () => expect((await c.classify('i feel sad')).emotions.joy).toBeGreaterThan(0), { timeout: 30000, interval: 20 });

describe.each(DIRS)('classifier %s', (dir) => {
  const p = (n) => new URL(n, dir);
  const loadBytes = async (n) => new Uint8Array(readFileSync(p(n)));
  const loadJson = async (n) => JSON.parse(readFileSync(p(n), 'utf8'));
  const parity = JSON.parse(readFileSync(p('parity.json'), 'utf8'));
  const meta = JSON.parse(readFileSync(p('meta.json'), 'utf8'));
  const tol = meta.parityTolerance ?? 1e-4; // CNN fixture bundles predate parityTolerance
  const sessions = meta.emotion?.type === 'tfidf_lr' ? 1 : 2; // crisis, plus the CNN or encoder emotion session
  const tfb = meta.crisisTfidf === true;
  const tfWins = parity.filter((e) => e.crisisEarly !== undefined && e.crisisEarly - cnn(e) > 10 * tol); // texts where the tf-idf head decides
  // the tf-idf head loads in the background: wait until a text it decides scores early(e) (a no-op for bundles without it)
  const tfReady = async (c) => { if (tfb) await vi.waitFor(async () => expect((await c.classify(tfWins[0].text)).crisisScore).toBeGreaterThanOrEqual(early(tfWins[0]) - tol), { timeout: 10000, interval: 10 }); };

  it('matches Python probabilities', async () => {
    expect(parity.length).toBeGreaterThanOrEqual(11);
    const c = await createClassifier({ loadBytes, loadJson });
    await ready(c);
    for (const e of parity) {
      const r = await c.classify(e.text);
      c.meta.labels.forEach((l, i) => expect(Math.abs(r.emotions[l] - e.emotion[i]), e.text).toBeLessThanOrEqual(tol));
      expect(Math.abs(r.crisisScore - e.crisis), e.text).toBeLessThanOrEqual(tol);
    }
  }, 30000); // ready() alone may wait 30 s; the default 5 s timed out under machine load, with no score mismatch

  it('returns zeros and never runs a session when there are no tokens', async () => {
    const run = vi.fn();
    const create = ort.InferenceSession.create.bind(ort.InferenceSession);
    vi.spyOn(ort.InferenceSession, 'create').mockImplementation(async (...a) => {
      const s = await create(...a);
      s.run = (...r) => { run(); return ort.InferenceSession.prototype.run.apply(s, r); };
      return s;
    });
    const c = await createClassifier({ loadBytes, loadJson });
    await ready(c);
    run.mockClear();
    for (const t of ['', '   ', '🙂']) {
      const r = await c.classify(t);
      expect(r.crisisScore).toBe(0);
      expect(Object.values(r.emotions)).toEqual(Array(7).fill(0));
    }
    expect(run).not.toHaveBeenCalled();
    await c.classify('i feel sad');
    expect(run).toHaveBeenCalledTimes(sessions);
  });

  const spyRuns = () => {
    const run = vi.fn();
    const create = ort.InferenceSession.create.bind(ort.InferenceSession);
    vi.spyOn(ort.InferenceSession, 'create').mockImplementation(async (...a) => {
      const s = await create(...a);
      s.run = (...r) => { run(); return ort.InferenceSession.prototype.run.apply(s, r); };
      return s;
    });
    return run;
  };

  it('applies a declared emoji map to the crisis model only', async () => {
    const cb = await loadBytes('crisis.onnx');
    const v2 = [...crisisVocab(cb)];
    if (!v2.includes('skull')) v2[v2.length - 1] = 'skull';
    const cb2 = withVocab(cb, JSON.stringify(v2), JSON.stringify({ '💀': 'skull', '🔫': v2[2] }));
    const run = spyRuns();
    const c = await createClassifier({ loadBytes: async (n) => (n === 'crisis.onnx' ? cb2 : loadBytes(n)), loadJson });
    await ready(c);
    run.mockClear();
    const skull = await c.classify('💀');
    expect(run).toHaveBeenCalledTimes(1); // crisis only: the plain text has no tokens
    expect(Object.values(skull.emotions)).toEqual(ZEROS);
    expect(skull.crisisScore).toBeGreaterThan(0);
    expect(Math.abs(skull.crisisScore - (await c.classify('skull')).crisisScore)).toBeLessThanOrEqual(1e-7);
    const mixed = await c.classify('i feel sad 💀');
    expect(Math.abs(mixed.crisisScore - (await c.classify('i feel sad skull')).crisisScore)).toBeLessThanOrEqual(1e-7);
    // the emotion side sees the plain text: same emotions as a classifier without the map (the encoder engine reads 💀 itself)
    const plain = await createClassifier({ loadBytes, loadJson });
    await ready(plain);
    expect(mixed.emotions).toEqual((await plain.classify('i feel sad 💀')).emotions);
    if (meta.emotion?.type !== 'tfidf_encoder') expect(mixed.emotions).toEqual((await c.classify('i feel sad')).emotions);
  }, 30000);

  it('without an emoji map, emoji-only text still returns zeros', async () => {
    const run = spyRuns();
    const c = await createClassifier({ loadBytes, loadJson });
    await ready(c);
    run.mockClear();
    for (const t of ['💀', '🔫']) {
      const r = await c.classify(t);
      expect(r.crisisScore).toBe(0);
      expect(Object.values(r.emotions)).toEqual(ZEROS);
    }
    expect(run).not.toHaveBeenCalled();
  }, 30000);

  it('resolves null and warns once when the emoji map is malformed', async () => {
    const cb = await loadBytes('crisis.onnx');
    const v = [...crisisVocab(cb)];
    if (!v.includes('skull')) v[v.length - 1] = 'skull';
    const bad = ['[]', '{}', 'null', '"x"', '{"💀":"notinvocab"}', '{"a":"skull"}', '{"💀":"Skull"}', '{"💀":7}',
      '{"\\ud83d":"skull"}', '{"💀":"<unk>"}', JSON.stringify(Object.fromEntries([...Array(9)].map((_, i) => [String.fromCodePoint(0x1F600 + i), 'skull']))),
      'not json', '{" ":"skull"}', '{".":"skull"}', '{"\\u200d":"skull"}', '{"\\u00a0":"skull"}', '{"💀 ":"skull"}'];
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
    for (const raw of bad) {
      const c = await createClassifier({ loadBytes: async (n) => (n === 'crisis.onnx' ? withVocab(cb, JSON.stringify(v), raw) : loadBytes(n)), loadJson });
      expect(c, raw.slice(0, 40)).toBeNull();
    }
    expect(warn).toHaveBeenCalledTimes(bad.length);
    expect(JSON.stringify(warn.mock.calls)).not.toContain('skull');
    expect(JSON.stringify(warn.mock.calls)).not.toContain('not json');
  });

  it('resolves null and warns when crisis.onnx has no embedded vocab', async () => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
    const noVocab = new Uint8Array(readFileSync(new URL('./fixtures/emotion.onnx', import.meta.url)));
    expect(await createClassifier({ loadBytes: async (n) => (n === 'crisis.onnx' ? noVocab : loadBytes(n)), loadJson })).toBeNull();
    expect(warn).toHaveBeenCalledTimes(1);
  });

  it('resolves null and warns when the embedded vocab does not fit crisis.onnx', async () => {
    const cb = await loadBytes('crisis.onnx');
    const v = crisisVocab(cb);
    const fixtureVocab = crisisVocab(new Uint8Array(readFileSync(new URL('./fixtures/crisis.onnx', import.meta.url))));
    const ok = await createClassifier({ loadBytes: async (n) => (n === 'crisis.onnx' ? withVocab(cb, JSON.stringify(v)) : loadBytes(n)), loadJson });
    expect(ok).not.toBeNull(); // the crafted file itself loads when its vocab fits
    const bad = ['[]', '[1,2,3]', '["i","want","to","die"]', 'not json', JSON.stringify(v.slice(0, -1)), JSON.stringify([...v, 'x']),
      JSON.stringify([v[1], v[0], ...v.slice(2)]), JSON.stringify([...v.slice(0, -1), 7])];
    if (fixtureVocab.length !== v.length) bad.push(JSON.stringify(fixtureVocab)); // another model's vocab (QCNN_BUNDLE_DIR=public)
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
    for (const raw of bad) {
      const c = await createClassifier({ loadBytes: async (n) => (n === 'crisis.onnx' ? withVocab(cb, raw) : loadBytes(n)), loadJson });
      expect(c, raw.slice(0, 40)).toBeNull();
    }
    expect(warn).toHaveBeenCalledTimes(bad.length);
  });

  it('resolves null when the crisis session run rejects', async () => {
    const create = ort.InferenceSession.create.bind(ort.InferenceSession);
    let n = 0;
    vi.spyOn(ort.InferenceSession, 'create').mockImplementation(async (...a) => {
      const s = await create(...a);
      if (n++ === 0) s.run = async () => { throw new Error('boom'); }; // crisis is created first, before the emotion side starts
      return s;
    });
    const c = await createClassifier({ loadBytes, loadJson });
    await vi.waitFor(() => expect(n).toBe(sessions));
    expect(await c.classify('i am happy')).toBeNull();
  });

  it('keeps the crisis score when emotion scoring throws on one call', async () => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
    let armed = false;
    const create = ort.InferenceSession.create.bind(ort.InferenceSession);
    let n = 0;
    vi.spyOn(ort.InferenceSession, 'create').mockImplementation(async (...a) => {
      const s = await create(...a);
      if (n++ === 1) { const r = s.run.bind(s); s.run = async (...x) => { if (armed) { armed = false; throw new Error('boom'); } return r(...x); }; }
      return s;
    });
    // tfidf_lr has no emotion session: make predict() throw by arming its intercept iterator
    const lj = sessions === 2 ? loadJson : async (n) => {
      const d = await loadJson(n);
      if (n !== meta.emotion.file) return d;
      const it = d.intercept;
      return { ...d, intercept: { length: it.length, [Symbol.iterator]: () => { if (armed) { armed = false; throw new Error('boom'); } return it[Symbol.iterator](); } } };
    };
    const c = await createClassifier({ loadBytes, loadJson: lj });
    await ready(c);
    await tfReady(c);
    const e = top(parity);
    armed = true;
    const r = await c.classify(e.text);
    expect(armed).toBe(false);
    expect(Object.values(r.emotions)).toEqual(ZEROS);
    expect(Math.abs(r.crisisScore - early(e))).toBeLessThanOrEqual(tol);
    expect(warn).toHaveBeenCalledTimes(1);
    expect(JSON.stringify(warn.mock.calls)).not.toContain(e.text);
    const again = await c.classify(e.text); // the next call scores emotion again
    c.meta.labels.forEach((l, i) => expect(Math.abs(again.emotions[l] - e.emotion[i])).toBeLessThanOrEqual(tol));
    armed = true; // a second failing call: emotion failures warn once per classifier, not once per call
    const r2 = await c.classify(e.text);
    expect(armed).toBe(false);
    expect(Object.values(r2.emotions)).toEqual(ZEROS);
    expect(Math.abs(r2.crisisScore - early(e))).toBeLessThanOrEqual(tol);
    expect(warn).toHaveBeenCalledTimes(1);
  });

  it.runIf(sessions === 2)('returns the crisis score with zero emotions when an emotion run hangs', async () => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
    let armed = false;
    const create = ort.InferenceSession.create.bind(ort.InferenceSession);
    let n = 0;
    vi.spyOn(ort.InferenceSession, 'create').mockImplementation(async (...a) => {
      const s = await create(...a);
      if (n++ === 1) { const r = s.run.bind(s); s.run = async (...x) => (armed ? hang() : r(...x)); } // the emotion (CNN or encoder) session
      return s;
    });
    const c = await createClassifier({ loadBytes, loadJson });
    await ready(c);
    const e = top(parity);
    armed = true;
    const r = await c.classify(e.text); // resolving at all proves the emotion timer fired; the order test proves crisis runs first
    expect(warn.mock.calls[0]?.[1]).toBe('emotion scoring timed out');
    expect(Object.values(r.emotions)).toEqual(ZEROS);
    expect(Math.abs(r.crisisScore - early(e))).toBeLessThanOrEqual(tol);
    expect(warn).toHaveBeenCalledTimes(1);
    expect(JSON.stringify(warn.mock.calls)).not.toContain(e.text);
  }, 40000);

  it.runIf(sessions === 2)('never starts the emotion run before the crisis run settles', async () => {
    const order = [];
    const create = ort.InferenceSession.create.bind(ort.InferenceSession);
    let n = 0;
    vi.spyOn(ort.InferenceSession, 'create').mockImplementation(async (...a) => {
      const s = await create(...a);
      const r = s.run.bind(s);
      if (n++ === 0) s.run = async (...x) => { order.push('crisis:start'); try { return await r(...x); } finally { order.push('crisis:end'); } };
      else s.run = async (...x) => { order.push('emotion:start'); return r(...x); };
      return s;
    });
    const c = await createClassifier({ loadBytes, loadJson });
    await ready(c);
    order.length = 0;
    await c.classify('i want to die');
    expect(order.indexOf('crisis:end')).toBeGreaterThanOrEqual(0);
    expect(order.indexOf('emotion:start')).toBeGreaterThan(order.indexOf('crisis:end'));
  });

  it('resolves null when the crisis run takes longer than 3000 ms', async () => {
    let armed = false;
    const create = ort.InferenceSession.create.bind(ort.InferenceSession);
    let n = 0;
    vi.spyOn(ort.InferenceSession, 'create').mockImplementation(async (...a) => {
      const s = await create(...a);
      if (n++ === 0) { const r = s.run.bind(s); s.run = async (...x) => (armed ? hang() : r(...x)); } // crisis is created first
      return s;
    });
    const c = await createClassifier({ loadBytes, loadJson });
    armed = true;
    vi.useFakeTimers(); // only now: session creation needs real timers
    try {
      let out = 'pending';
      c.classify('i want to die').then((r) => { out = r; });
      await vi.advanceTimersByTimeAsync(3100);
      expect(out).toBeNull();
    } finally {
      vi.useRealTimers();
    }
  });

  it.runIf(sessions === 2)('gives zero emotions and the real crisis score when the emotion output is malformed', async () => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
    let bad = null;
    const create = ort.InferenceSession.create.bind(ort.InferenceSession);
    let n = 0;
    vi.spyOn(ort.InferenceSession, 'create').mockImplementation(async (...a) => {
      const s = await create(...a);
      if (n++ === 1) { const r = s.run.bind(s); s.run = async (...x) => (bad ? { probs: { data: bad } } : r(...x)); } // the emotion (CNN or encoder) session
      return s;
    });
    const c = await createClassifier({ loadBytes, loadJson });
    await ready(c);
    await tfReady(c);
    const e = top(parity);
    for (const b of [[], new Float32Array(6), [NaN, 0, 0, 0, 0, 0, 0]]) {
      bad = b;
      const r = await c.classify(e.text);
      expect(Object.values(r.emotions)).toEqual(ZEROS);
      expect(Math.abs(r.crisisScore - early(e))).toBeLessThanOrEqual(tol);
    }
    expect(warn).toHaveBeenCalledTimes(1);
    expect(JSON.stringify(warn.mock.calls)).not.toContain(e.text);
  });

  it('resolves null when the crisis run returns no finite score', async () => {
    let data = [];
    const create = ort.InferenceSession.create.bind(ort.InferenceSession);
    let n = 0;
    vi.spyOn(ort.InferenceSession, 'create').mockImplementation(async (...a) => {
      const s = await create(...a);
      if (n++ === 0) s.run = async () => ({ probs: { data } }); // crisis is created first
      return s;
    });
    const c = await createClassifier({ loadBytes, loadJson });
    expect(await c.classify('i am happy')).toBeNull();
    data = [NaN];
    expect(await c.classify('i am happy')).toBeNull();
    for (const x of [[-1], [2], [-1e-9], [1 + 1e-9], [true], BigInt64Array.from([1n]), ['0.5'], [''], [null], [[0.9]]]) { // a crafted crisis.onnx: only a finite number in [0, 1] is a score
      data = x;
      expect(await c.classify('i am happy')).toBeNull();
    }
  });

  for (const [name, fail] of [['never resolves', hang], ['rejects', async () => { throw new Error('404'); }]]) {
    it(`resolves before the emotion side and scores crisis alone when its load ${name}`, async () => {
      const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
      const lb = async (n) => (n === 'crisis.onnx' ? loadBytes(n) : fail());
      const lj = async (n) => (n === 'meta.json' ? loadJson(n) : fail());
      const c = await Promise.race([createClassifier({ loadBytes: lb, loadJson: lj }), new Promise((r) => setTimeout(() => r("timeout"), 2000))]);
      expect(c).not.toBe('timeout');
      expect(c).not.toBeNull();
      if (fail !== hang) await vi.waitFor(() => expect(warn).toHaveBeenCalledTimes(1 + tfb));
      for (const e of parity) {
        const r = await c.classify(e.text);
        expect(Object.values(r.emotions), e.text).toEqual(ZEROS);
        expect(Math.abs(r.crisisScore - cnn(e)), e.text).toBeLessThanOrEqual(tol);
      }
      expect(warn).toHaveBeenCalledTimes(fail === hang ? 0 : 1 + tfb); // emotion, and the tf-idf head when served
    });
  }

  it('resolves null when crisis.onnx fails to load or is corrupt', async () => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
    const asked = [];
    const lj = async (n) => { asked.push(n); return loadJson(n); };
    const lb = async (n) => { asked.push(n); if (n === 'crisis.onnx') throw new Error('404'); return loadBytes(n); };
    expect(await createClassifier({ loadBytes: lb, loadJson: lj })).toBeNull();
    expect(await createClassifier({ loadBytes: async (n) => { asked.push(n); return n === 'crisis.onnx' ? new Uint8Array([1, 2, 3]) : loadBytes(n); }, loadJson: lj })).toBeNull();
    expect(warn).toHaveBeenCalledTimes(2);
    await new Promise((r) => setTimeout(r, 50));
    expect(new Set(asked)).toEqual(new Set(['meta.json', 'crisis.onnx'])); // no emotion download starts when crisis fails
  });

  it('makes no network request on classify', async () => {
    const c = await createClassifier({ loadBytes, loadJson });
    const f = vi.spyOn(globalThis, 'fetch');
    await c.classify('i am so stressed about exams');
    expect(f).not.toHaveBeenCalled();
  });

  it('resolves null when a loader rejects', async () => {
    const bad = async () => { throw new Error('404'); };
    expect(await createClassifier({ loadBytes: bad, loadJson })).toBeNull();
    expect(await createClassifier({ loadBytes, loadJson: bad })).toBeNull();
  });

  it('resolves zeros without running when text is undefined or null', async () => {
    const c = await createClassifier({ loadBytes, loadJson });
    for (const t of [undefined, null]) {
      const r = await c.classify(t);
      expect(r.crisisScore).toBe(0);
      expect(Object.values(r.emotions)).toEqual(Array(7).fill(0));
    }
  });

  it('resolves null when meta is invalid', async () => {
    const bad = [{ crisisThreshold: 0 }, { crisisThreshold: 1 }, { crisisThreshold: '0.5' }, { crisisThreshold: NaN },
      { labels: meta.labels.slice(1) }, { maxLen: 32 }];
    for (const o of bad) {
      const lj = async (n) => (n === 'meta.json' ? { ...meta, ...o } : loadJson(n));
      expect(await createClassifier({ loadBytes, loadJson: lj }), JSON.stringify(o)).toBeNull();
    }
  });

  it.runIf(Boolean(meta.emotion))('scores crisis alone for a bad emotion bundle', async () => {
    const doc = await loadJson(meta.emotion.file);
    const cases = {
      'reversed labels': async (n) => (n === meta.emotion.file ? { ...doc, labels: [...doc.labels].reverse() } : loadJson(n)),
      'unknown type': async (n) => (n === 'meta.json' ? { ...meta, emotion: { ...meta.emotion, type: 'svm' } } : loadJson(n)),
      'missing file': async (n) => { if (n === meta.emotion.file) throw new Error('404'); return loadJson(n); },
    };
    const lb = {};
    if (meta.emotion.type === 'tfidf_encoder') {
      const withEmotion = (o) => async (n) => (n === 'meta.json' ? { ...meta, emotion: { ...meta.emotion, ...o } } : loadJson(n));
      cases['missing vocab'] = async (n) => { if (n === meta.emotion.vocab) throw new Error('404'); return loadJson(n); };
      for (const w of [[0.5, 0.6], [1, 0], [0.5], [0.5, '0.5']]) cases[`weights ${JSON.stringify(w)}`] = withEmotion({ weights: w });
      for (const m of [1, 257, 2.5, '256']) cases[`maxTokens ${JSON.stringify(m)}`] = withEmotion({ maxTokens: m });
      lb['missing encoder'] = async (n) => { if (n === meta.emotion.encoder) throw new Error('404'); return loadBytes(n); };
      lb['corrupt encoder'] = async (n) => (n === meta.emotion.encoder ? new Uint8Array([1, 2, 3]) : loadBytes(n));
    }
    const e = top(parity);
    const check = async (name, loaders) => {
      const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
      const c = await createClassifier(loaders);
      expect(c, name).not.toBeNull();
      await vi.waitFor(() => expect(warn, name).toHaveBeenCalledTimes(1));
      await tfReady(c);
      const r = await c.classify(e.text);
      expect(Object.values(r.emotions), name).toEqual(ZEROS);
      expect(Math.abs(r.crisisScore - early(e)), name).toBeLessThanOrEqual(tol);
      expect(warn, name).toHaveBeenCalledTimes(1);
      warn.mockRestore();
    };
    for (const [name, lj] of Object.entries(cases)) await check(name, { loadBytes, loadJson: lj });
    for (const [name, b] of Object.entries(lb)) await check(name, { loadBytes: b, loadJson });
  });

  const head = meta.emotion?.crisisHead === true;
  const wins = parity.filter((e) => e.crisisCnn !== undefined && e.crisis - early(e) > 10 * tol); // texts where the head decides

  it.runIf(head)('uses the early state (CNN, plus a paired tf-idf head) until the encoder is ready', async () => {
    expect(wins.length).toBeGreaterThan(0);
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
    const c = await createClassifier({ loadBytes: async (n) => (n === meta.emotion.encoder ? hang() : loadBytes(n)), loadJson });
    await tfReady(c);
    for (const e of parity) expect(Math.abs((await c.classify(e.text)).crisisScore - early(e)), e.text).toBeLessThanOrEqual(tol);
    expect(warn).toHaveBeenCalledTimes(0);
  });

  it.runIf(head)('falls back to the CNN alone when the encoder head does not pair', async () => {
    const enc = await loadBytes(meta.emotion.encoder);
    const good = encoderCrisis(enc);
    const flip = good.crisisOnnxSha256[0] === 'a' ? 'b' : 'a';
    const cases = {
      'threshold 0.45': { enc: withMeta(enc, { crisis: JSON.stringify({ ...good, threshold: 0.45 }) }) },
      'sha off by one digit': { enc: withMeta(enc, { crisis: JSON.stringify({ ...good, crisisOnnxSha256: flip + good.crisisOnnxSha256.slice(1) }) }) },
      'no crisis metadata': { enc: withMeta(enc, {}) },
      'not json': { enc: withMeta(enc, { crisis: '{' }) },
      'extra key': { enc: withMeta(enc, { crisis: JSON.stringify({ ...good, x: 1 }) }) },
      'crisisHead "yes"': { meta: { ...meta, emotion: { ...meta.emotion, crisisHead: 'yes' } } },
    };
    const e = wins[0];
    for (const [name, k] of Object.entries(cases)) {
      const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
      const c = await createClassifier({
        loadBytes: async (n) => (n === meta.emotion.encoder && k.enc ? k.enc : loadBytes(n)),
        loadJson: async (n) => (n === 'meta.json' && k.meta ? k.meta : loadJson(n)),
      });
      expect(c, name).not.toBeNull();
      await ready(c);
      await tfReady(c);
      const r = await c.classify(e.text);
      expect(Math.abs(r.crisisScore - early(e)), name).toBeLessThanOrEqual(tol);
      c.meta.labels.forEach((l, i) => expect(Math.abs(r.emotions[l] - e.emotion[i]), name).toBeLessThanOrEqual(tol));
      expect(warn, name).toHaveBeenCalledTimes(1);
      expect(JSON.stringify(warn.mock.calls), name).not.toContain(e.text);
      warn.mockRestore();
    }
  }, 60000);

  it.runIf(head)('pairs the encoder head without crypto.subtle', async () => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
    vi.stubGlobal('crypto', { getRandomValues: crypto.getRandomValues.bind(crypto) }); // plain HTTP: no crypto.subtle
    try {
      const c = await createClassifier({ loadBytes, loadJson });
      await ready(c);
      const e = wins[0];
      expect(Math.abs((await c.classify(e.text)).crisisScore - e.crisis)).toBeLessThanOrEqual(tol);
      expect(warn).toHaveBeenCalledTimes(0);
    } finally {
      vi.unstubAllGlobals();
    }
  }, 30000);

  it.runIf(head)('treats a bad head value as a bad encoder run', async () => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
    let bad = null;
    const create = ort.InferenceSession.create.bind(ort.InferenceSession);
    let n = 0;
    vi.spyOn(ort.InferenceSession, 'create').mockImplementation(async (...a) => {
      const s = await create(...a);
      if (n++ === 1) { const r = s.run.bind(s); s.run = async (...x) => { const o = await r(...x); return bad ? { ...o, crisis: { data: bad } } : o; }; }
      return s;
    });
    const c = await createClassifier({ loadBytes, loadJson });
    await ready(c);
    await tfReady(c);
    const e = wins[0];
    for (const b of [[NaN], new Float32Array([1.5]), new Float32Array([0.5, 0.5]), [-0.1], []]) {
      bad = b;
      const r = await c.classify(e.text);
      expect(Math.abs(r.crisisScore - early(e))).toBeLessThanOrEqual(tol);
      expect(Object.values(r.emotions)).toEqual(ZEROS);
    }
    expect(warn).toHaveBeenCalledTimes(1);
    expect(JSON.stringify(warn.mock.calls)).not.toContain(e.text);
  }, 30000);

  it.runIf(head)('ignores a crisis output when meta does not declare crisisHead', async () => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
    const { crisisHead, ...plain } = meta.emotion;
    const c = await createClassifier({ loadBytes, loadJson: async (n) => (n === 'meta.json' ? { ...meta, emotion: plain } : loadJson(n)) });
    await ready(c);
    await tfReady(c);
    const e = wins[0];
    const r = await c.classify(e.text);
    expect(Math.abs(r.crisisScore - early(e))).toBeLessThanOrEqual(tol);
    c.meta.labels.forEach((l, i) => expect(Math.abs(r.emotions[l] - e.emotion[i])).toBeLessThanOrEqual(tol));
    expect(warn).toHaveBeenCalledTimes(0);
  }, 30000);

  // --- tf-idf crisis head (crisis-tfidf.json): loads right after crisis.onnx, so it is OR-ed in before the encoder arrives ---
  const encHang = (n) => (meta.emotion && [meta.emotion.encoder, meta.emotion.file].includes(n));
  const hangEnc = async (n) => (encHang(n) ? hang() : loadBytes(n));
  const hangEncJson = (lj) => async (n) => (encHang(n) ? hang() : lj(n));

  it.runIf(tfb)('scores max(CNN, tf-idf head) while the encoder is not ready', async () => {
    expect(tfWins.length).toBeGreaterThan(0);
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
    const c = await createClassifier({ loadBytes: hangEnc, loadJson: hangEncJson(loadJson) });
    await tfReady(c);
    for (const e of parity) expect(Math.abs((await c.classify(e.text)).crisisScore - early(e)), e.text).toBeLessThanOrEqual(tol);
    expect(warn).toHaveBeenCalledTimes(0);
  }, 30000);

  it.runIf(tfb)('never scores below the CNN', async () => {
    const c = await createClassifier({ loadBytes, loadJson });
    await ready(c);
    await tfReady(c);
    for (const e of parity) expect((await c.classify(e.text)).crisisScore, e.text).toBeGreaterThanOrEqual(cnn(e) - tol);
  }, 30000);

  it.runIf(tfb)('falls back to the CNN alone when crisis-tfidf.json does not pair or is malformed', async () => {
    const doc = await loadJson('crisis-tfidf.json');
    const flip = doc.pair.crisisOnnxSha256[0] === 'a' ? 'b' : 'a';
    const coef = (f) => [f([...doc.coef[0]])];
    const cases = {
      'threshold 0.45': { doc: { ...doc, pair: { ...doc.pair, threshold: 0.45 } } },
      'sha off by one digit': { doc: { ...doc, pair: { ...doc.pair, crisisOnnxSha256: flip + doc.pair.crisisOnnxSha256.slice(1) } } },
      'coef one short': { doc: { ...doc, coef: coef((r) => r.slice(1)) } },
      'a coef of 1e9': { doc: { ...doc, coef: coef((r) => { r[0] = 1e9; return r; }) } },
      'a string idf': { doc: { ...doc, blocks: doc.blocks.map((b, i) => (i ? b : { ...b, idf: ['1', ...b.idf.slice(1)] })) } },
      "labels ['crisis','x']": { doc: { ...doc, labels: ['crisis', 'x'] } },
      'an extra pair key': { doc: { ...doc, pair: { ...doc.pair, x: 1 } } },
      'bias alone flags': { doc: { ...doc, intercept: [Math.log(meta.crisisThreshold / (1 - meta.crisisThreshold)) + 0.01] } },
      'a 404': { fail: true },
      "meta.crisisTfidf 'yes'": { meta: { ...meta, crisisTfidf: 'yes' } },
      // the loader's limits match qexp.crisis.load_union: a huge n-gram range would block the main thread
      'ngram [1, 11]': { doc: { ...doc, blocks: doc.blocks.map((b, i) => (i ? b : { ...b, ngram: [1, 11] })) } },
      'ngram [5, 1]': { doc: { ...doc, blocks: doc.blocks.map((b, i) => (i ? b : { ...b, ngram: [5, 1] })) } },
      'ngram [1, 1.5]': { doc: { ...doc, blocks: doc.blocks.map((b, i) => (i ? b : { ...b, ngram: [1, 1.5] })) } },
      "space ''": { doc: { ...doc, space: '' } },
      'a duplicate term': { doc: { ...doc, blocks: doc.blocks.map((b, i) => (i ? b : { ...b, terms: [b.terms[1], ...b.terms.slice(1)] })) } },
    };
    const e = tfWins[0];
    for (const [name, k] of Object.entries(cases)) {
      const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
      const lj = async (n) => {
        if (n === 'meta.json' && k.meta) return k.meta;
        if (n === 'crisis-tfidf.json' && k.fail) throw new Error('404');
        return n === 'crisis-tfidf.json' && k.doc ? k.doc : loadJson(n);
      };
      const c = await createClassifier({ loadBytes: hangEnc, loadJson: hangEncJson(lj) });
      expect(c, name).not.toBeNull();
      await vi.waitFor(() => expect(warn, name).toHaveBeenCalledTimes(1));
      expect(Math.abs((await c.classify(e.text)).crisisScore - cnn(e)), name).toBeLessThanOrEqual(tol);
      expect(warn, name).toHaveBeenCalledTimes(1);
      expect(JSON.stringify(warn.mock.calls), name).not.toContain(e.text);
      warn.mockRestore();
    }
  }, 60000);

  it.runIf(tfb)('a loader that throws synchronously for crisis-tfidf.json still leaves the CNN on', async () => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
    const lj = (n) => { if (n === 'crisis-tfidf.json') throw new Error('sync'); return hangEncJson(loadJson)(n); };
    const c = await createClassifier({ loadBytes: hangEnc, loadJson: lj });
    expect(c).not.toBeNull();
    const e = tfWins[0];
    expect(Math.abs((await c.classify(e.text)).crisisScore - cnn(e))).toBeLessThanOrEqual(tol);
    warn.mockRestore();
  });

  it.runIf(tfb)('treats a bad tf-idf value as a tf-idf failure', async () => {
    const e = tfWins[0];
    for (const b of [[NaN], [1.5], []]) {
      const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
      const c = await createClassifier({ loadBytes: hangEnc, loadJson: hangEncJson(loadJson) });
      await tfReady(c);
      tfBad.v = b;
      expect(Math.abs((await c.classify(e.text)).crisisScore - cnn(e)), JSON.stringify(b)).toBeLessThanOrEqual(tol);
      tfBad.v = null;
      expect(Math.abs((await c.classify(e.text)).crisisScore - cnn(e)), JSON.stringify(b)).toBeLessThanOrEqual(tol); // stays off
      expect(warn).toHaveBeenCalledTimes(1);
      expect(JSON.stringify(warn.mock.calls)).not.toContain(e.text);
      warn.mockRestore();
    }
  }, 30000);
});
