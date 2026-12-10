# Current MVP

Open `index.html` directly in a browser. No installation, login, backend, or build step is required.

Published version: https://wolverine-wellbeing-guide.qyou777.chatgpt.site/

The experience uses Arjun's `michigan-quiz` visual system, Model of Well-being flower, questionnaire wording, transitions, responsive behavior, and reviewer drawer.

The product is framed as a private resource navigator and outreach guide. It does not perform a clinical assessment, provide a diagnosis or treatment, monitor a person, or replace a mental health professional. The current runtime uses no AI model and does not impersonate a social worker; all student-facing wording and recommendations are fixed and reviewable.

The recommendation engine uses a reviewed hybrid rule system:

- audience is a hard eligibility gate;
- Q1 is optional, unscored, memory-only, and checked locally for fixed safety language;
- Q2 routes the adaptive Q3 and can create cross-dimensional bridge options;
- Q3 uses explicit answer-to-resource tables: 6 points for an exact rule and 3 for an approved broad rule;
- an explicitly approved cross-dimensional resource can receive a 1-point bridge bonus;
- Q4 contributes 2 support-style points, or a neutral 1 point for `Not sure`;
- Q5 contributes 0–1 pace point;
- only resources with positive Q3 points can appear, and results within 1 point of the top score are shown, up to 3.

`js/content.js` keeps resource metadata separate from `EXACT_RULES`, `BROAD_RULES`, and `BRIDGE_RULES`, matching the intended future database boundary. `js/app.js` contains rendering, scoring, reviewer explanations, and transitions. `css/styles.css` contains the public and reviewer presentation.

Reviewer Mode is intentionally retained for committee review. It shows the fixed formula, point values, sample cases, and a row-by-row score table. It does not send or save answers.

Q1 now explains that the anonymous guide processes the message only on the page and cannot respond directly. Q2 uses non-numeric social-norm language to reinforce that overlapping concerns and using support are common. Numeric norms must not be published until U-M approves the source, population, wording, owner, and review date. The proposed content-governance model assigns a staff ambassador or subject-matter reviewer to each well-being dimension.

The landing page and results both provide access to the complete labeled resource directory.
