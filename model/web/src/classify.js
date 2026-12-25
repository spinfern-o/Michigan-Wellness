import * as ort from 'onnxruntime-web';
import { tokenize, encode } from './tokenize.js';
import { createTfidf } from './tfidf.js';
import { createWordPiece } from './wordpiece.js';
import { sha256hex } from './sha256.js';
import { crisisVocab, crisisEmoji, encoderCrisis } from './onnxmeta.js';

const get = async (path) => {
  const r = await fetch(path);
  if (!r.ok) throw new Error(String(r.status));
  return r;
};
const defaults = {
  loadBytes: async (n) => new Uint8Array(await (await get(`/model/${n}`)).arrayBuffer()),
  loadJson: async (n) => (await get(`/model/${n}`)).json(),
};
const EMOTION_MS = 2000;
const CRISIS_MS = 3000;
const ENGINES = ['cnn', 'tfidf_lr', 'tfidf_encoder']; // meta.emotion.type; bundles without meta.emotion run the CNN

const hex = (buf) => Array.from(new Uint8Array(buf), (b) => b.toString(16).padStart(2, '0')).join('');
// crypto.subtle exists only in a secure context; on plain HTTP the pure-JS hash keeps the same byte-identity check
const digest = async (bytes) => (globalThis.crypto?.subtle ? hex(await crypto.subtle.digest('SHA-256', bytes)) : sha256hex(bytes));

// Whether the encoder's crisis head may be OR-ed into crisisScore: meta declares it, and the encoder names this crisis.onnx
// and this threshold. Throws (textless) when it does not pair; the caller then warns once and runs the CNN alone.
async function headPairs(meta, encBytes, enc, cbSha) {
  const want = meta.emotion?.crisisHead;
  if (want === undefined) return false;
  if (want !== true || meta.emotion.type !== 'tfidf_encoder') throw new Error('bad meta.emotion.crisisHead');
  const p = encoderCrisis(encBytes);
  if (!p || !enc.outputNames.includes('crisis') || p.threshold !== meta.crisisThreshold
    || p.crisisOnnxSha256 !== await cbSha()) throw new Error('encoder crisis head does not pair with crisis.onnx');
  return true;
}

// Builds emotionScores(text, ids) -> { e: 7 probabilities, h: the paired crisis head's output or null }, or throws. Only
// ever called in the background. A head that does not pair calls headOff once and leaves emotion on.
async function loadEmotion(meta, { loadBytes, loadJson }, run, cbSha, headOff) {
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
    return async (text, ids) => ({ e: await run(session, ids), h: null });
  }
  const model = createTfidf(emotionSource);
  if (model.labels.some((l, i) => l !== meta.labels[i])) throw new Error('emotion labels do not match meta');
  if (!mix) return async (text) => ({ e: model.predict(text), h: null });
  const wp = createWordPiece(encVocab, em.maxTokens);
  const enc = await ort.InferenceSession.create(encBytes);
  const head = await headPairs(meta, encBytes, enc, cbSha).catch((e) => headOff(e));
  const [w0, w1] = em.weights;
  return async (text) => {
    const a = model.predict(text);
    const ids = wp(text);
    const out = await enc.run({ ids: new ort.Tensor('int64', BigInt64Array.from(ids, BigInt), [1, ids.length]) });
    const e = out.probs.data;
    return { e: a.map((x, k) => w0 * x + w1 * e[k]), h: head ? (out.crisis?.data ?? []) : null }; // a missing output is a bad value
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
    const emoji = crisisEmoji(cb, vocab); // [] for the shipped bundle; throws if malformed -> warn + null below
    const mapped = (s) => emoji.reduce((x, [k, w]) => x.replaceAll(k, ` ${w} `), s); // crisis input only
    const index = new Map(vocab.map((t, i) => [t, i]));
    const run = async (s, ids) => (await s.run({ ids: new ort.Tensor('int64', ids, [1, meta.maxLen]) })).probs.data;
    const crisis = await ort.InferenceSession.create(cb);
    const zeros = () => Object.fromEntries(meta.labels.map((l) => [l, 0]));
    let warned = false; // emotion-side failures warn once per classifier, not once per call
    const off = (e) => { if (!warned) console.warn('emotion model unavailable; crisis model still runs:', e?.message); warned = true; return null; }; // never the text or scores
    let emotionScores = null;
    // a hung emotion call must never hold back the crisis score: give up on emotion for this call after EMOTION_MS
    const timed = (p) => {
      let t;
      const late = new Promise((r) => { t = setTimeout(() => r(off(new Error('emotion scoring timed out'))), EMOTION_MS); });
      return Promise.race([p, late]).finally(() => clearTimeout(t));
    };
    // a head that does not pair (e.g. a cached older encoder) leaves crisis on the shipped CNN alone, with one warning
    const headOff = (e) => { console.warn('crisis head unavailable; crisis model runs alone:', e?.message); return false; }; // never the text
    let cbHash = null;
    const cbSha = () => (cbHash ??= digest(cb)); // crisis.onnx is hashed at most once per classifier
    loadEmotion(meta, loaders, run, cbSha, headOff).then((f) => { emotionScores = f; }, off);

    const classify = async (text) => {
      const s = typeof text === 'string' ? text : '';
      const ctoks = tokenize(mapped(s));
      if (!ctoks.length) return { emotions: zeros(), crisisScore: 0 };
      const ids = encode(ctoks, index, meta.maxLen);
      const ptoks = emoji.length ? tokenize(s) : ctoks; // the emotion side never sees the emoji map
      // crisis first, alone and bounded: a slow or hung crisis run means rules-only, never a frozen quiz
      let ct;
      const late = new Promise((r) => { ct = setTimeout(() => r(null), CRISIS_MS); });
      const c = await Promise.race([run(crisis, ids).catch(() => null), late]).finally(() => clearTimeout(ct));
      if (!(Number.isFinite(c?.[0]) && c[0] >= 0 && c[0] <= 1)) return null; // crisis failed or gave no probability (Number.isFinite never coerces): rules-only fallback
      const r = ptoks.length ? await (emotionScores && timed(emotionScores(s, ptoks === ctoks ? ids : encode(ptoks, index, meta.maxLen)).catch(off))) : null;
      let e = r?.e ?? null, h = r?.h ?? null;
      if (e && !(e.length === 7 && Array.prototype.every.call(e, Number.isFinite))) { e = off(new Error('bad emotion output')); h = null; }
      // a head value that is not one finite number in [0, 1] is a bad encoder run: zero emotions, the CNN alone
      if (h !== null && !(h.length === 1 && typeof h[0] === 'number' && h[0] >= 0 && h[0] <= 1)) { e = off(new Error('bad crisis head output')); h = null; }
      return { emotions: e ? Object.fromEntries(meta.labels.map((l, i) => [l, e[i]])) : zeros(), crisisScore: h === null ? c[0] : Math.max(c[0], h[0]) };
    };
    return { classify, meta };
  } catch (e) {
    console.warn('crisis model unavailable; quiz runs on rules only:', e?.message); // never the text or scores
    return null;
  }
}
