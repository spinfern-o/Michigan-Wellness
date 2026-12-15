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

export async function createClassifier({ loadBytes, loadJson } = defaults) {
  try {
    const meta = await loadJson('meta.json');
    const t = meta.crisisThreshold;
    if (!(Number.isFinite(t) && t > 0 && t < 1) || meta.labels?.length !== 7 || meta.maxLen !== 64) return null;
    const engine = meta.emotion?.type ?? 'cnn';
    if (!ENGINES.includes(engine)) return null;
    const em = meta.emotion;
    const mix = engine === 'tfidf_encoder';
    if (mix) {
      const w = em.weights;
      const okW = Array.isArray(w) && w.length === 2 && w.every((x) => Number.isFinite(x) && x > 0) && Math.abs(w[0] + w[1] - 1) < 1e-9;
      if (!okW || !(Number.isInteger(em.maxTokens) && em.maxTokens >= 2 && em.maxTokens <= 256)) return null;
    }
    const [cb, emotionSource, encBytes, encVocab] = await Promise.all([
      loadBytes('crisis.onnx'),
      engine === 'cnn' ? loadBytes('emotion.onnx') : loadJson(em.file),
      mix ? loadBytes(em.encoder) : null, mix ? loadJson(em.vocab) : null,
    ]);
    const vocab = crisisVocab(cb); // throws if missing or not this model's -> warn + null below
    const index = new Map(vocab.map((t, i) => [t, i]));
    const run = async (s, ids) => (await s.run({ ids: new ort.Tensor('int64', ids, [1, meta.maxLen]) })).probs.data;
    const crisis = await ort.InferenceSession.create(cb);
    let emotionScores;
    if (engine !== 'cnn') {
      const model = createTfidf(emotionSource); // throws on a malformed file -> null below
      if (model.labels.some((l, i) => l !== meta.labels[i])) return null;
      emotionScores = async (text) => model.predict(text);
      if (mix) {
        const wp = createWordPiece(encVocab, em.maxTokens);
        const enc = await ort.InferenceSession.create(encBytes);
        const [w0, w1] = em.weights;
        emotionScores = async (text) => {
          const a = model.predict(text);
          const ids = wp(text);
          const e = (await enc.run({ ids: new ort.Tensor('int64', BigInt64Array.from(ids, BigInt), [1, ids.length]) })).probs.data;
          return a.map((x, k) => w0 * x + w1 * e[k]);
        };
      }
    } else {
      const session = await ort.InferenceSession.create(emotionSource);
      emotionScores = async (text, ids) => run(session, ids);
    }

    const classify = async (text) => {
      const s = typeof text === 'string' ? text : '';
      const tokens = tokenize(s);
      if (!tokens.length) return { emotions: Object.fromEntries(meta.labels.map((l) => [l, 0])), crisisScore: 0 };
      const ids = encode(tokens, index, meta.maxLen);
      let e, c;
      try {
        [e, c] = await Promise.all([emotionScores(s, ids), run(crisis, ids)]);
      } catch {
        return null; // rules-only fallback
      }
      return { emotions: Object.fromEntries(meta.labels.map((l, i) => [l, e[i]])), crisisScore: c[0] };
    };
    return { classify, meta };
  } catch (e) {
    console.warn('emotion/crisis model unavailable; quiz runs on rules only:', e?.message); // never the text or scores
    return null;
  }
}
