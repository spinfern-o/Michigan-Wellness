const OPEN = ['prefer-not-to-say', 'student-and-employee'];

export function route(answers, resources, { keywordHit, model, crisisThreshold }) {
  if (keywordHit || (model && model.crisisScore >= crisisThreshold)) return { screen: 'crisis' };
  if (answers.q3 === 'something-else') return { screen: 'browse', dimension: answers.q2.focus };

  const score = (r) => {
    let s = 0;
    if (r.subtopics.includes(answers.q3)) s += 3;
    if (answers.q4 !== 'not-sure' && r.supportType.includes(answers.q4)) s += 2;
    if (r.speed.includes(answers.q5)) s += 1;
    if (model) {
      const sum = r.emotions.filter((e) => e !== 'neutral').reduce((t, e) => t + (model.emotions[e] || 0), 0);
      s += Math.min(1, sum);
    }
    return s;
  };

  const options = resources
    .filter((r) =>
      (OPEN.includes(answers.audience) || r.audience.includes(answers.audience)) &&
      r.campus.includes(answers.campus) &&
      answers.q2.dimensions.includes(r.dimension))
    .map((r) => ({ r, s: score(r) }))
    .sort((x, y) => y.s - x.s || (x.r.id < y.r.id ? -1 : x.r.id > y.r.id ? 1 : 0))
    .slice(0, 3)
    .map(({ r }) => ({ id: r.id, name: r.name, url: r.url, howItDiffers: r.howItDiffers }));
  return { screen: 'results', options };
}
