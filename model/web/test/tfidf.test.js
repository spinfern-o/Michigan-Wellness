import { describe, it, expect } from 'vitest';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { createTfidf, wordNgrams, charWbNgrams } from '../src/tfidf.js';
import { tokenize } from '../src/tokenize.js';

// QCNN_BUNDLE_DIR checks a real export; default is the tiny TF-IDF fixture bundle.
const dir = process.env.QCNN_BUNDLE_DIR ? pathToFileURL(`${resolve(process.env.QCNN_BUNDLE_DIR)}/`) : new URL('./fixtures-tfidf/', import.meta.url);
const load = (n) => JSON.parse(readFileSync(new URL(n, dir), 'utf8'));
const meta = load('meta.json');
const doc = load(meta.emotion.file);
const [wordBlock, charBlock] = ['word', 'char'].map((n) => doc.blocks.find((b) => b.name === n));

describe('tfidf scorer', () => {
  it("word and char n-grams equal sklearn's for every analyzer case", () => {
    for (const row of load('analyzer.json')) {
      expect(wordNgrams(row.text, wordBlock.ngram), JSON.stringify(row.text.slice(0, 40))).toEqual(row.word);
      expect(charWbNgrams(row.text, charBlock.ngram, doc.space), JSON.stringify(row.text.slice(0, 40))).toEqual(row.char);
    }
  });

  it('probabilities match Python within parityTolerance', () => {
    const m = createTfidf(doc);
    const rows = load('parity.json').filter((r) => tokenize(r.text).length);
    expect(rows.length).toBeGreaterThan(0);
    for (const r of rows) {
      const p = m.predict(r.text);
      (r.tfidf ?? r.emotion).forEach((e, k) => expect(Math.abs(p[k] - e), `${r.text.slice(0, 40)} ${doc.labels[k]}`).toBeLessThanOrEqual(meta.parityTolerance));
    }
  });

  it('unknown n-grams give sigmoid(intercept)', () => {
    const p = createTfidf(doc).predict('xq 0v xj');
    doc.intercept.forEach((b, k) => expect(Math.abs(p[k] - 1 / (1 + Math.exp(-b)))).toBeLessThan(1e-12));
  });

  it('malformed documents throw', () => {
    const coef = doc.coef.map((r, i) => (i === 0 ? r.slice(1) : r));
    for (const bad of [{ ...doc, format: 'x' }, { ...doc, labels: doc.labels.slice(0, 6) }, { ...doc, coef }]) {
      expect(() => createTfidf(bad)).toThrow();
    }
  });
});
