import * as ort from 'onnxruntime-web';
import { tokenize, encode } from './tokenize.js';

const get = async (path) => {
  const r = await fetch(path);
  if (!r.ok) throw new Error(String(r.status));
  return r;
};
const defaults = {
  loadBytes: async (n) => new Uint8Array(await (await get(`/model/${n}`)).arrayBuffer()),
  loadJson: async (n) => (await get(`/model/${n}`)).json(),
};

export async function createClassifier({ loadBytes, loadJson } = defaults) {
  try {
    const [eb, cb, vocab, meta] = await Promise.all([
      loadBytes('emotion.onnx'), loadBytes('crisis.onnx'), loadJson('vocab.json'), loadJson('meta.json'),
    ]);
    const t = meta.crisisThreshold;
    if (!(Number.isFinite(t) && t > 0 && t < 1) || meta.labels?.length !== 7 || meta.maxLen !== 64) return null;
    const index = new Map(vocab.map((t, i) => [t, i]));
    const [emotion, crisis] = await Promise.all([eb, cb].map((b) => ort.InferenceSession.create(b)));
    const run = async (s, ids) => (await s.run({ ids: new ort.Tensor('int64', ids, [1, meta.maxLen]) })).probs.data;

    const classify = async (text) => {
      const tokens = tokenize(typeof text === 'string' ? text : '');
      if (!tokens.length) return { emotions: Object.fromEntries(meta.labels.map((l) => [l, 0])), crisisScore: 0 };
      const ids = encode(tokens, index, meta.maxLen);
      let e, c;
      try {
        [e, c] = await Promise.all([run(emotion, ids), run(crisis, ids)]);
      } catch {
        return null; // rules-only fallback
      }
      return { emotions: Object.fromEntries(meta.labels.map((l, i) => [l, e[i]])), crisisScore: c[0] };
    };
    return { classify, meta };
  } catch {
    return null;
  }
}
