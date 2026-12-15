import { describe, it, expect, vi, afterEach } from 'vitest';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import * as ort from 'onnxruntime-web';
import { createClassifier } from '../src/classify.js';
import { crisisVocab } from '../src/onnxmeta.js';
import { withVocab } from './craft.js';

ort.env.wasm.numThreads = 1;
ort.env.wasm.wasmPaths = new URL('../node_modules/onnxruntime-web/dist/', import.meta.url).pathname;

// QCNN_BUNDLE_DIR checks one real export; by default all fixture bundles run: CNN, TF-IDF and TF-IDF + encoder emotion.
const DIRS = process.env.QCNN_BUNDLE_DIR
  ? [pathToFileURL(`${resolve(process.env.QCNN_BUNDLE_DIR)}/`).href]
  : ['./fixtures/', './fixtures-tfidf/', './fixtures-encoder/'].map((d) => new URL(d, import.meta.url).href);

afterEach(() => vi.restoreAllMocks());

describe.each(DIRS)('classifier %s', (dir) => {
  const p = (n) => new URL(n, dir);
  const loadBytes = async (n) => new Uint8Array(readFileSync(p(n)));
  const loadJson = async (n) => JSON.parse(readFileSync(p(n), 'utf8'));
  const parity = JSON.parse(readFileSync(p('parity.json'), 'utf8'));
  const meta = JSON.parse(readFileSync(p('meta.json'), 'utf8'));
  const tol = meta.parityTolerance ?? 1e-4; // CNN fixture bundles predate parityTolerance
  const sessions = meta.emotion?.type === 'tfidf_lr' ? 1 : 2; // crisis, plus the CNN or encoder emotion session

  it('matches Python probabilities', async () => {
    expect(parity.length).toBeGreaterThanOrEqual(11);
    const c = await createClassifier({ loadBytes, loadJson });
    for (const e of parity) {
      const r = await c.classify(e.text);
      c.meta.labels.forEach((l, i) => expect(Math.abs(r.emotions[l] - e.emotion[i]), e.text).toBeLessThanOrEqual(tol));
      expect(Math.abs(r.crisisScore - e.crisis), e.text).toBeLessThanOrEqual(tol);
    }
  });

  it('returns zeros and never runs a session when there are no tokens', async () => {
    const run = vi.fn();
    const create = ort.InferenceSession.create.bind(ort.InferenceSession);
    vi.spyOn(ort.InferenceSession, 'create').mockImplementation(async (...a) => {
      const s = await create(...a);
      s.run = (...r) => { run(); return ort.InferenceSession.prototype.run.apply(s, r); };
      return s;
    });
    const c = await createClassifier({ loadBytes, loadJson });
    for (const t of ['', '   ', '🙂']) {
      const r = await c.classify(t);
      expect(r.crisisScore).toBe(0);
      expect(Object.values(r.emotions)).toEqual(Array(7).fill(0));
    }
    expect(run).not.toHaveBeenCalled();
    await c.classify('i feel sad');
    expect(run).toHaveBeenCalledTimes(sessions);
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

  it('resolves null when a session run rejects', async () => {
    const create = ort.InferenceSession.create.bind(ort.InferenceSession);
    let n = 0;
    vi.spyOn(ort.InferenceSession, 'create').mockImplementation(async (...a) => {
      const s = await create(...a);
      if (n++ === sessions - 1) s.run = async () => { throw new Error('boom'); }; // crisis is created first
      return s;
    });
    const c = await createClassifier({ loadBytes, loadJson });
    expect(await c.classify('i am happy')).toBeNull();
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

  it.runIf(Boolean(meta.emotion))('resolves null for a bad emotion bundle', async () => {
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
    for (const [name, lj] of Object.entries(cases)) expect(await createClassifier({ loadBytes, loadJson: lj }), name).toBeNull();
    for (const [name, b] of Object.entries(lb)) expect(await createClassifier({ loadBytes: b, loadJson }), name).toBeNull();
  });
});
