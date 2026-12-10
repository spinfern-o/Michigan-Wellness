// Loads the on-device Q1 model once, at page start (AGENT.md "How to wire it" step 4).
// window.q1Model is a promise of the classifier, or of null when anything fails; app.js then runs on
// keywords plus rules only. Paths are relative so the site works under any base path.
// Nothing here logs, stores or sends Q1 text: classify() runs in memory and returns numbers.
import * as ort from '../../vendor/ort/ort.wasm.bundle.min.mjs';
import { createClassifier } from './classify.js';

const WASM = new URL('../../vendor/ort/ort-wasm-simd-threaded.wasm', import.meta.url).href;

// Some static hosts answer a missing file with the site's index.html and status 200. Treat an HTML answer
// as missing, so the page falls back to rules without runtime errors.
const get = async (url) => {
  const r = await fetch(url);
  if (!r.ok || (r.headers.get('content-type') || '').includes('text/html')) throw new Error('missing');
  return r;
};
const bytesOf = async (url) => new Uint8Array(await (await get(url)).arrayBuffer());

// A host that cannot serve .onnx gets the file as base64 inside JSON; meta.packed maps the name,
// e.g. {"crisis.onnx": "crisis.onnx.json"}. Size and sha256 are checked before the bytes are used.
async function unpack(url) {
  const p = await (await get(url)).json();
  const bin = atob(p.data);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  if (out.length !== p.bytes) throw new Error('size');
  if (crypto.subtle) {
    const h = [...new Uint8Array(await crypto.subtle.digest('SHA-256', out))].map((b) => b.toString(16).padStart(2, '0')).join('');
    if (h !== p.sha256) throw new Error('sha256');
  }
  return out;
}

async function load() {
  const meta = await (await get('model/meta.json')).json();
  const packed = meta.packed || {};
  // Give the runtime the .wasm bytes directly: this works whatever MIME type the host sends for .wasm.
  ort.env.wasm.wasmBinary = await bytesOf(WASM);
  return createClassifier({
    loadBytes: (name) => (packed[name] ? unpack('model/' + packed[name]) : bytesOf('model/' + name)),
    loadJson: async (name) => (name === 'meta.json' ? meta : (await get('model/' + name)).json()),
  });
}

window.q1Model = load().catch(() => null);
