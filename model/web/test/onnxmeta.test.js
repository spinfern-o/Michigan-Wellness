import { describe, it, expect } from 'vitest';
import { readFileSync } from 'node:fs';
import { onnxMetadata, initializerDims, crisisVocab, crisisEmoji } from '../src/onnxmeta.js';
import { withVocab } from './craft.js';

const bytes = (n) => new Uint8Array(readFileSync(new URL(`./fixtures/${n}`, import.meta.url)));

describe('onnxMetadata', () => {
  it('reads the vocab embedded in crisis.onnx', () => {
    const vocab = JSON.parse(onnxMetadata(bytes('crisis.onnx')).vocab);
    expect(vocab.slice(0, 2)).toEqual(['<pad>', '<unk>']);
    expect(vocab.length).toBe(90);
    expect(crisisVocab(bytes('crisis.onnx'))).toEqual(vocab);
    expect(initializerDims(bytes('crisis.onnx'), 'emb.weight')).toEqual([90, 100]);
  });
  it('throws on a corrupt file and finds no vocab in a model without one', () => {
    expect(() => onnxMetadata(new Uint8Array([0x0f]))).toThrow(); // wire type 7
    expect(() => onnxMetadata(new Uint8Array([0x72, 0x05, 0x0a]))).toThrow(); // length past the end
    expect(() => onnxMetadata(new Uint8Array([0x72, ...Array(200).fill(0x80), 0x01]))).toThrow(); // 200-byte varint -> NaN length
    expect(() => onnxMetadata(new Uint8Array([0x72, 0x80]))).toThrow(); // truncated varint
    expect(onnxMetadata(bytes('emotion.onnx')).vocab).toBeUndefined();
    expect(() => crisisVocab(bytes('emotion.onnx'))).toThrow(/no embedded vocab/);
  });
  it('rejects an embedded vocab that does not fit the model', () => {
    const cb = bytes('crisis.onnx');
    const v = crisisVocab(cb);
    expect(crisisVocab(withVocab(cb, JSON.stringify(v)))).toEqual(v); // the helper itself is sound
    for (const raw of ['[]', '[1,2,3]', '["i","want","to","die"]', 'not json', '{"a":1}', JSON.stringify(v.slice(0, -1)),
      JSON.stringify([...v, 'x']), JSON.stringify([v[1], v[0], ...v.slice(2)]), JSON.stringify([...v.slice(0, -1), null]),
      JSON.stringify([...v.slice(0, -1), v[2]])]) { // duplicate token: right size, but a later entry would win in the Map

      expect(() => crisisVocab(withVocab(cb, raw)), raw.slice(0, 40)).toThrow();
    }
  });
  it('reads a declared emoji map, and none from the fixture', () => {
    const cb = bytes('crisis.onnx');
    const v = crisisVocab(cb);
    expect(crisisEmoji(cb, v)).toEqual([]);
    const map = { '💀': v[2], '🔫': v[3] };
    expect(crisisEmoji(withVocab(cb, JSON.stringify(v), JSON.stringify(map)), v)).toEqual([['💀', v[2]], ['🔫', v[3]]]);
  });
});
