import { describe, it, expect } from 'vitest';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { createWordPiece } from '../src/wordpiece.js';

// QCNN_BUNDLE_DIR checks a real encoder bundle; default is the tiny encoder fixture (same real MiniLM vocab).
const dir = process.env.QCNN_BUNDLE_DIR ? pathToFileURL(`${resolve(process.env.QCNN_BUNDLE_DIR)}/`) : new URL('./fixtures-encoder/', import.meta.url);
const load = (n) => JSON.parse(readFileSync(new URL(n, dir), 'utf8'));
const vocab = load('encoder-vocab.json');

describe('wordpiece', () => {
  const enc = createWordPiece(vocab, 256);

  it('ids equal HF tokenizers for every case', () => {
    const cases = load('encoder-cases.json');
    expect(cases.length).toBeGreaterThan(35);
    for (const r of cases) expect(enc(r.text), JSON.stringify(r.text.slice(0, 40))).toEqual(r.ids);
  });

  it('lowercases per code point (no Greek final sigma)', () => {
    expect(enc('ΟΔΥΣΣΕΥΣ ΣΟΦΟΣ').slice(-3)).toEqual([29730, 29733, 102]);
  });

  it('throws when a special token is missing', () => {
    expect(() => createWordPiece(vocab.filter((t) => t !== '[UNK]'))).toThrow();
  });
});
