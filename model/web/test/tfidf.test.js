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

describe('one-label tfidf doc (the crisis head)', () => {
  const one = {
    format: 'tfidf_lr/1', labels: ['crisis'], space: ' \t\n',
    blocks: [
      { name: 'word', analyzer: 'word', ngram: [1, 1], sublinear_tf: true, terms: ['sad', 'alone', 'fine'], idf: [1.5, 2, 1.25] },
      { name: 'char', analyzer: 'char_wb', ngram: [2, 2], sublinear_tf: true, terms: [' s', 'sa', 'ne'], idf: [1.1, 1.7, 1.3] },
    ],
    coef: [[0.8, 1.2, -0.9, 0.3, 0.6, -0.4]], intercept: [-2.5],
  };
  const sig = (z) => 1 / (1 + Math.exp(-z));
  // l2-normalised sublinear tf-idf per block, by hand: counts are known for each text
  const block = (counts, idf, coef) => {
    const v = counts.map((n, j) => (n ? (1 + Math.log(n)) * idf[j] : 0));
    const norm = Math.hypot(...v);
    return norm ? v.reduce((s, x, j) => s + coef[j] * (x / norm), 0) : 0;
  };
  const hand = (wc, cc) => sig(-2.5 + block(wc, [1.5, 2, 1.25], [0.8, 1.2, -0.9]) + block(cc, [1.1, 1.7, 1.3], [0.3, 0.6, -0.4]));

  it('scores exactly like score_exported', () => {
    const m = createTfidf(one, 1);
    expect(m.predict('sad sad alone')[0]).toBeCloseTo(hand([2, 1, 0], [2, 2, 1]), 12); // " sad " x2 gives " s","sa"; " alone " gives "ne"
    expect(m.predict('fine')[0]).toBeCloseTo(hand([0, 0, 1], [0, 0, 1]), 12);
    expect(m.predict('xq zz')[0]).toBeCloseTo(sig(-2.5), 12); // no known n-gram: sigmoid(intercept)
  });

  it('createTfidf(doc) still needs 7 labels', () => {
    expect(() => createTfidf(one)).toThrow('need 7 labels');
  });
});
