// Minimal protobuf reading for ONNX files: onnxruntime-web exposes neither metadata_props nor initializer shapes.
// Only the few fields needed are decoded; everything else (node lists, weight bytes) is skipped by its length.
import { tokenize } from './tokenize.js';

const text = new TextDecoder();
const bad = () => { throw new Error('bad onnx file'); };
const str = (bytes, s, e) => text.decode(bytes.subarray(s, e));

// Calls f(field, wire, value, start, end, at) for each field of the message in bytes[i, stop): value is set for
// wire type 0, [start, end) is the payload otherwise, and [at, end) is the whole field. Throws on a malformed message.
export function fields(bytes, f, i = 0, stop = bytes.length) {
  const varint = () => {
    let n = 0, s = 1, b;
    do { if (i >= stop) bad(); b = bytes[i++]; n += (b & 127) * s; s *= 128; } while (b & 128);
    return n;
  };
  while (i < stop) {
    const at = i, tag = varint(), wire = tag % 8;
    let value, start;
    if (wire === 0) value = varint();
    else if (wire === 1 || wire === 5) { start = i; i += wire === 1 ? 8 : 4; }
    else if (wire === 2) { const len = varint(); start = i; i += len; }
    else bad();
    if (!Number.isSafeInteger(i) || i > stop) bad(); // also catches NaN from an over-long varint
    f(Math.floor(tag / 8), wire, value, start, i, at);
  }
}

// ModelProto.metadata_props (field 14, StringStringEntryProto { key = 1, value = 2 }) -> { key: value }.
export function onnxMetadata(bytes) {
  const out = {};
  fields(bytes, (f, wire, _, s, e) => {
    if (f !== 14 || wire !== 2) return;
    let k = '', v = '';
    fields(bytes, (g, w, __, s2, e2) => { if (w === 2 && g === 1) k = str(bytes, s2, e2); else if (w === 2 && g === 2) v = str(bytes, s2, e2); }, s, e);
    out[k] = v;
  });
  return out;
}

// Dims of graph initializer `name` (ModelProto.graph = 7, GraphProto.initializer = 5, TensorProto { dims = 1, name = 8 }).
// shortcut: packed dims are not read (ONNX is proto2, exporters write them unpacked); the caller then sees no match and fails closed.
export function initializerDims(bytes, name) {
  let found;
  fields(bytes, (f, wire, _, s, e) => {
    if (f !== 7 || wire !== 2) return;
    fields(bytes, (g, w, __, s2, e2) => {
      if (g !== 5 || w !== 2) return;
      let n, dims = [];
      fields(bytes, (h, w3, v3, s3, e3) => { if (h === 8 && w3 === 2) n = str(bytes, s3, e3); else if (h === 1 && w3 === 0) dims.push(v3); }, s2, e2);
      if (n === name) found = dims;
    }, s, e);
  });
  return found;
}

// The token list embedded in a CNN crisis.onnx. Throws unless it is this model's: strings, <pad> and <unk> first, and
// one token per embedding row. Mirrors qcnn.export.onnx_vocab.
export function crisisVocab(bytes) {
  const raw = onnxMetadata(bytes).vocab;
  if (raw === undefined) throw new Error('crisis.onnx has no embedded vocab');
  const v = JSON.parse(raw);
  const rows = initializerDims(bytes, 'emb.weight')?.[0];
  if (!Array.isArray(v) || v.length < 3 || !v.every((t) => typeof t === 'string') || v[0] !== '<pad>' || v[1] !== '<unk>' || v.length !== rows || new Set(v).size !== v.length) {
    throw new Error('crisis.onnx vocab does not fit the model');
  }
  return v;
}

// The emoji map a crisis.onnx declares, as [[emoji, word], ...] in file order; [] when absent. Throws unless it is 1-8
// well-formed keys with no tokens of their own, each mapping to a word token of this vocab. Mirrors qcnn.export._emoji.
export function crisisEmoji(bytes, vocab) {
  const raw = onnxMetadata(bytes).emoji;
  if (raw === undefined) return [];
  let e = null;
  try { e = JSON.parse(raw); } catch { /* falls through to the textless malformed error */ }
  const at = new Map(vocab.map((t, i) => [t, i]));
  const pairs = e && typeof e === 'object' && !Array.isArray(e) ? Object.entries(e) : [];
  // keys are symbols only (So), so a space, '.', ZWJ or NBSP key cannot inject words into every answer
  const ok = ([k, w]) => k !== '' && k.isWellFormed() && /^\p{So}+$/u.test(k) && tokenize(k).length === 0
    && typeof w === 'string' && /^[a-z0-9']+$/.test(w) && (at.get(w) ?? 0) >= 2;
  if (pairs.length < 1 || pairs.length > 8 || !pairs.every(ok)) throw new Error('crisis.onnx emoji map is malformed');
  return pairs;
}

// The crisis head pairing an emotion-encoder.onnx declares ({ threshold, crisisOnnxSha256 }), or null when absent. Throws
// unless it is exactly those two keys, a threshold in (0, 1) and 64 lowercase hex. Mirrors qexp.browser.export_encoder.
export function encoderCrisis(bytes) {
  const raw = onnxMetadata(bytes).crisis;
  if (raw === undefined) return null;
  let p = null;
  try { p = JSON.parse(raw); } catch { /* falls through to the textless malformed error */ }
  const ok = p && typeof p === 'object' && !Array.isArray(p) && Object.keys(p).length === 2
    && typeof p.threshold === 'number' && Number.isFinite(p.threshold) && p.threshold > 0 && p.threshold < 1
    && typeof p.crisisOnnxSha256 === 'string' && /^[0-9a-f]{64}$/.test(p.crisisOnnxSha256);
  if (!ok) throw new Error('crisis head pairing is malformed');
  return { threshold: p.threshold, crisisOnnxSha256: p.crisisOnnxSha256 };
}
