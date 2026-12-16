import { describe, it, expect } from 'vitest';
import { readFileSync } from 'node:fs';
import { tokenize, encode } from '../src/tokenize.js';
import { onnxMetadata } from '../src/onnxmeta.js';

const fx = (n) => JSON.parse(readFileSync(new URL(`./fixtures/${n}`, import.meta.url), 'utf8'));

describe('tokenize', () => {
  it('normalizes curly apostrophes, caps, and drops emoji', () => {
    expect(tokenize("I Can’t 🙂 SLEEP")).toEqual(["i", "can't", "sleep"]);
    expect(tokenize("  ")).toEqual([]);
  });
  it('encode pads, maps unknown to 1, truncates', () => {
    const idx = new Map([['a', 5]]);
    expect([...encode(['a', 'zz'], idx, 4)]).toEqual([5n, 1n, 0n, 0n]);
    expect(encode(['a', 'a', 'a'], idx, 2).length).toBe(2);
  });
  it('matches Python ids for every parity entry', () => {
    const vocab = JSON.parse(onnxMetadata(readFileSync(new URL('./fixtures/crisis.onnx', import.meta.url))).vocab);
    const idx = new Map(vocab.map((t, i) => [t, i]));
    for (const p of fx('parity.json')) {
      expect([...encode(tokenize(p.text), idx, 64)].map(Number), p.text).toEqual(p.ids);
    }
  });
});
