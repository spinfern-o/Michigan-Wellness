// Test helpers: a copy of an ONNX file whose metadata_props is replaced by `entries` ({ key: raw }; undefined values are
// skipped, so withMeta(bytes, {}) strips them all). withVocab(bytes, raw, emojiRaw) = withMeta(bytes, { vocab: raw, emoji: emojiRaw }).
import { fields } from '../src/onnxmeta.js';

const varint = (n) => { const o = []; while (n > 127) { o.push((n % 128) | 128); n = Math.floor(n / 128); } o.push(n); return o; };
const ld = (field, payload) => [...varint(field * 8 + 2), ...varint(payload.length), ...payload];
const utf8 = (s) => [...new TextEncoder().encode(s)];

export function withMeta(bytes, entries) {
  const parts = [];
  fields(bytes, (f, wire, value, start, end, at) => { if (f !== 14) parts.push(bytes.subarray(at, end)); });
  for (const [k, raw] of Object.entries(entries)) {
    if (raw !== undefined) parts.push(Uint8Array.from(ld(14, [...ld(1, utf8(k)), ...ld(2, utf8(raw))])));
  }
  const out = new Uint8Array(parts.reduce((n, p) => n + p.length, 0));
  let o = 0;
  for (const p of parts) { out.set(p, o); o += p.length; }
  return out;
}

export const withVocab = (bytes, raw, emojiRaw) => withMeta(bytes, { vocab: raw, emoji: emojiRaw });
