const OPEN = ['prefer-not-to-say', 'student-and-employee'];

export function route(answers, resources, { keywordHit, model, crisisThreshold }) {
  if (keywordHit || (model && model.crisisScore >= crisisThreshold)) return { screen: 'crisis' };
  if (answers.q3 === 'something-else') return { screen: 'browse', dimension: answers.q2.focus };

  const rule = (r) =>
    (r.subtopics.includes(answers.q3) ? 3 : 0) +
    (answers.q4 !== 'not-sure' && r.supportType.includes(answers.q4) ? 2 : 0) +
    (r.speed.includes(answers.q5) ? 1 : 0);
  // Emotion only breaks ties between equal rule scores; it never lifts a resource above a higher-scored one.
  const emotion = (r) => (model ? Math.min(1, r.emotions.filter((e) => e !== 'neutral').reduce((t, e) => t + (model.emotions[e] || 0), 0)) : 0);

  const options = resources
    .filter((r) =>
      (OPEN.includes(answers.audience) || r.audience.includes(answers.audience)) &&
      r.campus.includes(answers.campus) &&
      answers.q2.dimensions.includes(r.dimension))
    .map((r) => ({ r, s: rule(r), e: emotion(r) }))
    .sort((x, y) => y.s - x.s || y.e - x.e || (x.r.id < y.r.id ? -1 : x.r.id > y.r.id ? 1 : 0))
    .slice(0, 3)
    .map(({ r }) => ({ id: r.id, name: r.name, url: r.url, howItDiffers: r.howItDiffers }));
  return { screen: 'results', options };
}
