// On-device TF-IDF + logistic regression, the same numbers as model/qexp/browser.py score_exported().
// Reproduces scikit-learn's `word` and `char_wb` analyzers; the parity fixtures pin every detail.

const FORMAT = 'tfidf_lr/1';
const WORD = /[\p{L}\p{N}_]{2,}/gu; // sklearn's (?u)\b\w\w+\b: maximal runs of 2+ word characters
const splitters = new Map();

// Python's str.split() whitespace, as exported in doc.space; \u{...} escapes keep the class valid in u-mode.
const splitter = (space) => {
  if (!splitters.has(space)) {
    const cls = Array.from(space, (c) => `\\u{${c.codePointAt(0).toString(16)}}`).join('');
    splitters.set(space, new RegExp(`[${cls}]+`, 'u'));
  }
  return splitters.get(space);
};

export function wordNgrams(text, [lo, hi]) {
  const toks = text.toLowerCase().match(WORD) ?? [];
  const out = [];
  for (let n = lo; n <= hi; n++) {
    for (let i = 0; i + n <= toks.length; i++) out.push(toks.slice(i, i + n).join(' '));
  }
  return out;
}

export function charWbNgrams(text, [lo, hi], space) {
  const out = [];
  for (const word of text.toLowerCase().split(splitter(space))) {
    if (!word) continue;
    const w = Array.from(` ${word} `); // code points, like Python slicing
    for (let n = lo; n <= hi; n++) {
      const last = Math.max(1, w.length - n + 1);
      for (let i = 0; i < last; i++) out.push(w.slice(i, i + n).join(''));
      if (w.length <= n) break; // sklearn: once the whole padded word fits in n, larger n are skipped
    }
  }
  return out;
}

// n: the label count the caller expects (7 emotions; 1 for the crisis head)
export function createTfidf(doc, n = 7) {
  if (doc?.format !== FORMAT) throw new Error(`tfidf model format ${doc?.format} is not ${FORMAT}`);
  if (doc.labels?.length !== n || doc.intercept?.length !== n || doc.coef?.length !== n) throw new Error(`need ${n} labels, intercepts and coef rows`);
  if (typeof doc.space !== 'string' || !doc.space) throw new Error('tfidf model needs a non-empty space');
  const blocks = doc.blocks.map((b) => {
    // same limits as qexp.crisis.load_union: a huge n-gram range would block the main thread on every answer
    const [lo, hi] = Array.isArray(b.ngram) && b.ngram.length === 2 ? b.ngram : [];
    if (!(Number.isInteger(lo) && Number.isInteger(hi) && lo >= 1 && lo <= hi && hi <= 10)) throw new Error(`block ${b.name}: ngram must be [lo, hi] with 1 <= lo <= hi <= 10`);
    if (!b.terms.every((x) => typeof x === 'string') || new Set(b.terms).size !== b.terms.length) throw new Error(`block ${b.name}: terms must be unique strings`);
    if (b.terms.length !== b.idf.length) throw new Error(`block ${b.name}: ${b.terms.length} terms but ${b.idf.length} idf values`);
    return { ...b, index: new Map(b.terms.map((t, i) => [t, i])) };
  });
  const total = blocks.reduce((s, b) => s + b.terms.length, 0);
  if (doc.coef.some((r) => r.length !== total)) throw new Error(`every coef row needs ${total} values`);

  const predict = (text) => {
    const logits = Float64Array.from(doc.intercept);
    let offset = 0;
    for (const b of blocks) {
      const grams = b.analyzer === 'word' ? wordNgrams(text, b.ngram) : charWbNgrams(text, b.ngram, doc.space);
      const counts = new Map();
      for (const g of grams) {
        const j = b.index.get(g);
        if (j !== undefined) counts.set(j, (counts.get(j) ?? 0) + 1); // unknown n-grams are ignored
      }
      const vals = [];
      let sq = 0;
      for (const [j, n] of counts) {
        const v = (b.sublinear_tf ? 1 + Math.log(n) : n) * b.idf[j];
        vals.push([j, v]);
        sq += v * v;
      }
      const norm = Math.sqrt(sq);
      for (const [j, v] of vals) {
        for (let k = 0; k < logits.length; k++) logits[k] += doc.coef[k][offset + j] * (v / norm);
      }
      offset += b.terms.length;
    }
    return logits.map((z) => 1 / (1 + Math.exp(-z)));
  };
  return { labels: doc.labels, predict };
}
