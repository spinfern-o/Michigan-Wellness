import { describe, it, expect } from 'vitest';
import { readFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { sha256hex } from '../src/sha256.js';

const ref = (b) => createHash('sha256').update(b).digest('hex');

describe('sha256hex', () => {
  it('equals node:crypto on the padding edge lengths', () => {
    for (const s of ['', 'abc']) expect(sha256hex(new TextEncoder().encode(s)), s).toBe(ref(s));
    for (const n of [55, 56, 64, 1000]) {
      const b = Uint8Array.from({ length: n }, (_, i) => (i * 31 + 7) & 255);
      expect(sha256hex(b), String(n)).toBe(ref(b));
    }
  });

  it('equals node:crypto on the fixture crisis.onnx', () => {
    const b = new Uint8Array(readFileSync(new URL('./fixtures-encoder-head/crisis.onnx', import.meta.url)));
    expect(sha256hex(b)).toBe(ref(b));
  });
});
