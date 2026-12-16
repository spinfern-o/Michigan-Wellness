import { describe, test, expect } from 'vitest';
import { route } from '../src/route.js';

const Z = { anger: 0, disgust: 0, fear: 0, joy: 0, sadness: 0, surprise: 0, neutral: 0 };
const A = { audience: 'student', campus: 'ann-arbor', q2: { dimensions: ['emotional'], focus: 'emotional' }, q3: 'anxiety', q4: 'peer', q5: 'now' };
const mk = (id, o = {}) => ({
  id, name: `n-${id}`, url: `https://x/${id}`, howItDiffers: `d-${id}`,
  audience: ['student'], campus: ['ann-arbor'], dimension: 'emotional',
  subtopics: [], supportType: [], speed: [], emotions: [], ...o,
});
const R = [mk('a'), mk('b'), mk('c'), mk('d'), mk('e')];
const opts = { keywordHit: false, model: null, crisisThreshold: 0.4 };
const ids = (r) => r.options.map((o) => o.id);

describe('route', () => {
  test('keyword hit wins over low model score', () =>
    expect(route(A, R, { ...opts, keywordHit: true, model: { emotions: Z, crisisScore: 0.02 } }).screen).toBe('crisis'));
  test('model alone can open crisis screen', () =>
    expect(route(A, R, { ...opts, model: { emotions: Z, crisisScore: 0.41 } }).screen).toBe('crisis'));
  test('crisisScore equal to threshold is crisis', () =>
    expect(route(A, R, { ...opts, model: { emotions: Z, crisisScore: 0.4 } }).screen).toBe('crisis'));
  test('null model gives results; keyword still works', () => {
    expect(route(A, R, opts).screen).toBe('results');
    expect(route(A, R, { ...opts, keywordHit: true }).screen).toBe('crisis');
  });
  test('all-zero emotions rank exactly like a null model (crisis-only classifier)', () => {
    const rs = [mk('z', { emotions: ['sadness'] }), mk('b', { speed: ['now'] }), mk('a', { emotions: ['fear'] }), mk('c'), mk('y', { emotions: ['joy'] })];
    expect(route(A, rs, { ...opts, model: { emotions: Z, crisisScore: 0.1 } })).toEqual(route(A, rs, opts));
  });
  test('something-else goes to browse', () =>
    expect(route({ ...A, q3: 'something-else' }, R, opts)).toEqual({ screen: 'browse', dimension: 'emotional' }));
  test('Q3 match outranks emotion-only match', () => {
    const rs = [mk('y', { emotions: ['sadness'] }), mk('x', { subtopics: ['anxiety'] })];
    const model = { emotions: { ...Z, sadness: 1 }, crisisScore: 0 };
    expect(ids(route(A, rs, { ...opts, model }))).toEqual(['x', 'y']);
  });
  test('emotion breaks ties even when id sorts later', () => {
    const rs = [mk('a', { speed: ['now'] }), mk('z', { speed: ['now'], emotions: ['sadness'] })];
    const model = { emotions: { ...Z, sadness: 0.9 }, crisisScore: 0 };
    expect(ids(route(A, rs, { ...opts, model }))).toEqual(['z', 'a']);
  });
  test('output never exposes emotion', () => {
    const model = { emotions: { ...Z, sadness: 0.9 }, crisisScore: 0 };
    const r = route(A, [mk('a', { emotions: ['sadness'] })], { ...opts, model });
    expect(Object.keys(r.options[0]).sort()).toEqual(['howItDiffers', 'id', 'name', 'url']);
    expect(JSON.stringify(r)).not.toMatch(/sadness|anger|disgust|fear|joy|surprise|neutral/);
  });
  test('max 3, filtered, deterministic', () => {
    const rs = [...R, mk('f', { campus: ['flint'] }), mk('g', { audience: ['employee'] }), mk('h', { dimension: 'physical' })];
    const r1 = route(A, rs, opts);
    expect(r1.options).toHaveLength(3);
    expect(ids(r1)).toEqual(['a', 'b', 'c']);
    expect(route(A, rs, opts)).toEqual(r1);
  });
  test('prefer-not-to-say matches every audience', () =>
    expect(ids(route({ ...A, audience: 'prefer-not-to-say' }, [mk('g', { audience: ['employee'] })], opts))).toEqual(['g']));
  test('no eligible candidates gives empty options', () =>
    expect(route(A, [mk('f', { campus: ['flint'] })], opts)).toEqual({ screen: 'results', options: [] }));
  test('rule score beats any emotion sum (A q3+q4 counterexample)', () => {
    const rs = [mk('a', { supportType: ['peer'], emotions: ['sadness'] }), mk('x', { subtopics: ['anxiety'] })];
    const model = { emotions: { ...Z, sadness: 1 }, crisisScore: 0 };
    expect(ids(route(A, rs, { ...opts, model }))).toEqual(['x', 'a']);
  });
  test('higher rule score beats four emotion tags at p=1', () => {
    const rs = [mk('a', { supportType: ['peer'], emotions: ['sadness', 'anger', 'fear', 'disgust'] }), mk('x', { subtopics: ['anxiety'] })];
    const model = { emotions: { ...Z, sadness: 1, anger: 1, fear: 1, disgust: 1 }, crisisScore: 0 };
    expect(ids(route(A, rs, { ...opts, model }))).toEqual(['x', 'a']);
  });
  test('equal rule score (q4+q5 = q3) is broken by emotion', () => {
    const rs = [mk('a', { subtopics: ['anxiety'] }), mk('z', { supportType: ['peer'], speed: ['now'], emotions: ['sadness'] })];
    const model = { emotions: { ...Z, sadness: 0.5 }, crisisScore: 0 };
    expect(ids(route(A, rs, { ...opts, model }))).toEqual(['z', 'a']);
  });
  test('q4 not-sure never earns the support bonus', () => {
    const rs = [mk('a'), mk('z', { supportType: ['not-sure'] })];
    expect(ids(route({ ...A, q4: 'not-sure' }, rs, opts))).toEqual(['a', 'z']);
  });
  test('crisis wins over something-else', () =>
    expect(route({ ...A, q3: 'something-else' }, R, { ...opts, keywordHit: true }).screen).toBe('crisis'));
});
