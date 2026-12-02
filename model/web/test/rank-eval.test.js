import { describe, test, expect } from 'vitest';
import { rankEval } from '../scripts/rank-eval.mjs';

const Z = { anger: 0, disgust: 0, fear: 0, joy: 0, sadness: 0, surprise: 0, neutral: 0 };
const A = { audience: 'student', campus: 'ann-arbor', q2: { dimensions: ['emotional'], focus: 'emotional' }, q3: 'anxiety', q4: 'peer', q5: 'now' };
const mk = (id, o = {}) => ({
  id, name: `n-${id}`, url: `https://x/${id}`, howItDiffers: `d-${id}`,
  audience: ['student'], campus: ['ann-arbor'], dimension: 'emotional',
  subtopics: [], supportType: [], speed: [], emotions: [], ...o,
});

describe('rankEval', () => {
  test('tie-sensitive only when emotion can change the output', () => {
    const tied = [mk('a', { speed: ['now'] }), mk('b', { speed: ['now'] }), mk('c', { speed: ['now'] }), mk('z', { speed: ['now'], emotions: ['sadness'] })];
    const ranked = [mk('a', { subtopics: ['anxiety'] }), mk('b', { subtopics: ['anxiety'] }), mk('c', { subtopics: ['anxiety'] }), mk('z', { emotions: ['sadness'] })];
    const scen = [{ id: 's1', answers: A, relevant: [] }];
    expect(rankEval(tied, scen, {}).tieSensitive).toBe(1);
    expect(rankEval(ranked, scen, {}).tieSensitive).toBe(0);
  });

  test('hitAt3 counts scenarios with a relevant id in the top 3', () => {
    const rs = [mk('a', { speed: ['now'] }), mk('b', { speed: ['now'] }), mk('c', { speed: ['now'] }), mk('z', { speed: ['now'], emotions: ['sadness'] })];
    const scen = [{ id: 's1', answers: A, relevant: ['z'] }, { id: 's2', answers: A, relevant: ['a'] }];
    const sad = { s1: { ...Z, sadness: 0.9 }, s2: { ...Z, sadness: 0.9 } };
    const r = rankEval(rs, scen, { cand: sad, flat: { s1: Z, s2: Z } });
    expect(r.n).toBe(2);
    expect(r.nullHitAt3).toBe(0.5);          // null model: a, b, c by id -> only s2 hits
    expect(r.perModel.cand.hitAt3).toBe(1);  // sadness lifts z into the top 3 for s1; a still shown for s2
    expect(r.perModel.flat.hitAt3).toBe(0.5);
  });

  test('changedVsNull counts top-3 differences from the null model', () => {
    const rs = [mk('a', { speed: ['now'] }), mk('b', { speed: ['now'] }), mk('c', { speed: ['now'] }), mk('z', { speed: ['now'], emotions: ['joy'] })];
    const scen = [{ id: 's1', answers: A, relevant: [] }, { id: 's2', answers: A, relevant: [] }];
    const r = rankEval(rs, scen, { m: { s1: { ...Z, joy: 0.8 }, s2: Z } });
    expect(r.perModel.m.changedVsNull).toBe(1);
  });

  test('browse and crisis screens give no options and never hit', () => {
    const scen = [{ id: 's1', answers: { ...A, q3: 'something-else' }, relevant: ['a'] }];
    const r = rankEval([mk('a')], scen, { m: { s1: Z } });
    expect(r.nullHitAt3).toBe(0);
    expect(r.perModel.m.hitAt3).toBe(0);
  });

  test('a scenario without scores is an error, not a rules-only pass', () => {
    expect(() => rankEval([mk('a')], [{ id: 's1', answers: A, relevant: [] }], { m: {} })).toThrow(/s1/);
  });
});
