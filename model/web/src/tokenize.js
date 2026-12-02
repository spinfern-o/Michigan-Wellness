export const tokenize = (text) =>
  text.normalize('NFKC').replace(/[’‘ʼ]/g, "'").toLowerCase().match(/[a-z0-9']+/g) ?? [];

export function encode(tokens, index, maxLen) {
  const ids = new BigInt64Array(maxLen);
  tokens.slice(0, maxLen).forEach((t, i) => { ids[i] = BigInt(index.get(t) ?? 1); });
  return ids;
}
