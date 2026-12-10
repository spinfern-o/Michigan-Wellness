import * as ort from '../../vendor/ort/ort.wasm.bundle.min.mjs'; // vendored, no CDN (AGENT.md rule 5)
import { tokenize, encode } from './tokenize.js';
import { createTfidf } from './tfidf.js';

// MVP wiring: the .wasm sits beside the vendored runtime, resolved from this file so any site path works.
// Only the .wasm is given, so the runtime uses its bundled JS glue. One thread: the crisis CNN is tiny and
// multithreading would need cross-origin isolation headers.
ort.env.wasm.wasmPaths = { wasm: new URL('../../vendor/ort/ort-wasm-simd-threaded.wasm', import.meta.url).href };
ort.env.wasm.numThreads = 1;

const get = async (path) => {
  const r = await fetch(path);
  if (!r.ok) throw new Error(String(r.status));
  return r;
};
const defaults = {
  loadBytes: async (n) => new Uint8Array(await (await get(`/model/${n}`)).arrayBuffer()),
  loadJson: async (n) => (await get(`/model/${n}`)).json(),
};
const ENGINES = ['cnn', 'tfidf_lr']; // meta.emotion.type; bundles without meta.emotion run the CNN

export async function createClassifier({ loadBytes, loadJson } = defaults) {
  try {
    const meta = await loadJson('meta.json');
    const t = meta.crisisThreshold;
    if (!(Number.isFinite(t) && t > 0 && t < 1) || meta.labels?.length !== 7 || meta.maxLen !== 64) return null;
    const engine = meta.emotion?.type ?? 'cnn';
    if (!ENGINES.includes(engine)) return null;
    const [cb, vocab, emotionSource] = await Promise.all([
      loadBytes('crisis.onnx'), loadJson('vocab.json'),
      engine === 'cnn' ? loadBytes('emotion.onnx') : loadJson(meta.emotion.file),
    ]);
    const index = new Map(vocab.map((t, i) => [t, i]));
    const run = async (s, ids) => (await s.run({ ids: new ort.Tensor('int64', ids, [1, meta.maxLen]) })).probs.data;
    const crisis = await ort.InferenceSession.create(cb);
    let emotionScores;
    if (engine === 'tfidf_lr') {
      const model = createTfidf(emotionSource); // throws on a malformed file -> null below
      if (model.labels.some((l, i) => l !== meta.labels[i])) return null;
      emotionScores = async (text) => model.predict(text);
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
  } catch {
    return null;
  }
}
