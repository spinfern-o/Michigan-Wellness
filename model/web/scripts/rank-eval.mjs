// Phase 6: does a model's emotion output change, or improve, the resources the quiz shows?
// Calls route() exactly as the quiz does; duplicates none of its scoring.
import { readFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';
import { route } from '../src/route.js';

const LABELS = ['anger', 'disgust', 'fear', 'joy', 'sadness', 'surprise', 'neutral'];
const ZERO = Object.fromEntries(LABELS.map((l) => [l, 0]));
const NO_CRISIS = { keywordHit: false, crisisThreshold: Infinity }; // ranking only; crisis is evaluated separately

const top3 = (answers, resources, emotions) => {
  const r = route(answers, resources, { ...NO_CRISIS, model: emotions ? { emotions, crisisScore: 0 } : null });
  return r.screen === 'results' ? r.options.map((o) => o.id) : [];
};
const same = (a, b) => a.length === b.length && a.every((x, i) => x === b[i]);

export function rankEval(resources, scenarios, scoresByModel) {
  const nullTop = new Map(scenarios.map((s) => [s.id, top3(s.answers, resources, null)]));
  const hit = (s, ids) => ids.some((id) => s.relevant.includes(id));
  const tieSensitive = scenarios.filter((s) =>
    LABELS.some((l) => !same(top3(s.answers, resources, { ...ZERO, [l]: 1 }), nullTop.get(s.id)))).length;
  const perModel = {};
  for (const [name, byScenario] of Object.entries(scoresByModel)) {
    const tops = scenarios.map((s) => {
      // a missing score must never fall back to rules-only: that would make ranking_non_inferior pass by default
      if (!byScenario[s.id]) throw new Error(`${name}: no emotion scores for scenario ${s.id}`);
      return [s, top3(s.answers, resources, byScenario[s.id])];
    });
    perModel[name] = {
      hitAt3: tops.filter(([s, ids]) => hit(s, ids)).length / scenarios.length,
      changedVsNull: tops.filter(([s, ids]) => !same(ids, nullTop.get(s.id))).length,
    };
  }
  return {
    n: scenarios.length,
    tieSensitive,
    nullHitAt3: scenarios.filter((s) => hit(s, nullTop.get(s.id))).length / scenarios.length,
    perModel,
  };
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const [resourcesPath, scenariosPath, ...models] = process.argv.slice(2);
  if (!resourcesPath || !scenariosPath || !models.length) {
    console.error('usage: node scripts/rank-eval.mjs resources.json scenarios.json name=scores.json...');
    process.exit(2);
  }
  const read = (p) => JSON.parse(readFileSync(p, 'utf8'));
  const scores = Object.fromEntries(models.map((m) => { const [n, p] = m.split('='); return [n, read(p)]; }));
  console.log(JSON.stringify(rankEval(read(resourcesPath), read(scenariosPath), scores), null, 2));
}
