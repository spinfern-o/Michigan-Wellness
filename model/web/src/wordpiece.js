// BERT uncased WordPiece, as HF tokenizers' BertNormalizer + BertPreTokenizer + WordPiece for all-MiniLM-L6-v2.
const CONTROL = /[\p{Cc}\p{Cf}\p{Cn}\p{Co}\p{Cs}]/u; // tokenizers' is_control (\t \n \r excepted below)
const SPACE = /[\t\n\r ]|\p{White_Space}/u;          // tokenizers' is_whitespace (Rust char::is_whitespace)
const PUNCT = /[!-/:-@[-`{-~]|\p{P}/u;                // ASCII punctuation or Unicode P*
const isCjk = (c) => (c >= 0x4e00 && c <= 0x9fff) || (c >= 0x3400 && c <= 0x4dbf) || (c >= 0x20000 && c <= 0x2a6df) ||
  (c >= 0x2a700 && c <= 0x2b73f) || (c >= 0x2b740 && c <= 0x2b81f) || (c >= 0x2b920 && c <= 0x2ceaf) ||
  (c >= 0xf900 && c <= 0xfaff) || (c >= 0x2f800 && c <= 0x2fa1f);

export function createWordPiece(vocab, maxLen = 256) {
  const index = new Map(vocab.map((t, i) => [t, i]));
  const [CLS, SEP, UNK] = ['[CLS]', '[SEP]', '[UNK]'].map((t) => index.get(t));
  if ([CLS, SEP, UNK].includes(undefined)) throw new Error('encoder vocab lacks [CLS]/[SEP]/[UNK]');
  const piece = (word) => {
    const ch = Array.from(word);
    if (ch.length > 100) return [UNK];
    const out = [];
    for (let s = 0; s < ch.length;) {
      let e = ch.length, id;
      for (; e > s; e--) {
        id = index.get((s ? '##' : '') + ch.slice(s, e).join(''));
        if (id !== undefined) break;
      }
      if (e === s) return [UNK];
      out.push(id); s = e;
    }
    return out;
  };
  return (text) => {
    let t = '';
    for (const c of text) {
      if (c === '\0' || c === '�' || (CONTROL.test(c) && !'\t\n\r'.includes(c))) continue;
      const cp = c.codePointAt(0);
      t += SPACE.test(c) ? ' ' : isCjk(cp) ? ` ${c} ` : c;
    }
    t = Array.from(t.normalize('NFD').replace(/\p{Mn}/gu, ''), (c) => c.toLowerCase()).join(''); // per char: no final-sigma rule, as tokenizers
    const ids = [];
    let word = '';
    const flush = () => { if (word) ids.push(...piece(word)); word = ''; };
    for (const c of t) {
      if (SPACE.test(c)) flush();
      else if (PUNCT.test(c)) { flush(); ids.push(...piece(c)); }
      else word += c;
    }
    flush();
    return [CLS, ...ids.slice(0, maxLen - 2), SEP];
  };
}
