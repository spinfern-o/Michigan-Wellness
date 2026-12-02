import { describe, it, expect, vi, afterEach } from 'vitest';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import * as ort from 'onnxruntime-web';
import { createClassifier } from '../src/classify.js';

ort.env.wasm.numThreads = 1;
ort.env.wasm.wasmPaths = new URL('../node_modules/onnxruntime-web/dist/', import.meta.url).pathname;

// QCNN_BUNDLE_DIR checks one real export; by default both fixture bundles run: CNN emotion and TF-IDF emotion.
const DIRS = process.env.QCNN_BUNDLE_DIR
  ? [pathToFileURL(`${resolve(process.env.QCNN_BUNDLE_DIR)}/`).href]
  : [new URL('./fixtures/', import.meta.url).href, new URL('./fixtures-tfidf/', import.meta.url).href];

afterEach(() => vi.restoreAllMocks());

describe.each(DIRS)('classifier %s', (dir) => {
  const p = (n) => new URL(n, dir);
  const loadBytes = async (n) => new Uint8Array(readFileSync(p(n)));
  const loadJson = async (n) => JSON.parse(readFileSync(p(n), 'utf8'));
  const parity = JSON.parse(readFileSync(p('parity.json'), 'utf8'));
  const meta = JSON.parse(readFileSync(p('meta.json'), 'utf8'));
  const tol = meta.parityTolerance ?? 1e-4; // CNN fixture bundles predate parityTolerance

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
    expect(run).toHaveBeenCalledTimes(meta.emotion ? 1 : 2); // TF-IDF emotion runs no ONNX session
  });

  it('resolves null when a session run rejects', async () => {
    const create = ort.InferenceSession.create.bind(ort.InferenceSession);
    let n = 0;
    vi.spyOn(ort.InferenceSession, 'create').mockImplementation(async (...a) => {
      const s = await create(...a);
      if (n++ === (meta.emotion ? 0 : 1)) s.run = async () => { throw new Error('boom'); }; // TF-IDF bundles create one session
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
    for (const [name, lj] of Object.entries(cases)) expect(await createClassifier({ loadBytes, loadJson: lj }), name).toBeNull();
  });
});
