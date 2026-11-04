# Well-Being Resource Finder

A short, anonymous quiz that helps a University of Michigan student or employee find the right *existing* campus well-being resource. It does not replace any office or page. It is the single front door to them, organized around Michigan's eight-dimension Model of Well-being.

> **Status: pitch stage.** This repo holds the pitch deck, research, design spec and the build brief. The quiz app itself is the next thing to build. It will be a static web app (see [Build plan](#build-plan)).

## The idea

Well-being resources at U-M are excellent but scattered. Today they are listed by office name (students) or by topic (employees), so finding help takes insider knowledge. The Finder asks a few plain-language questions and links the person to the right existing resources. It never tells anyone what they *should* do. It offers options and alternatives.

- **Audience (MVP):** Ann Arbor undergraduate, graduate and professional students, faculty, staff and Michigan Medicine employees.
- **Dimensions:** Physical, Mental and emotional, Environmental, Financial, Work and career (Occupational), Social, Intellectual, Spiritual.
- **Product name:** none yet.

## Design principles

1. **No AI in the MVP.** No language model anywhere. Every result is a lookup against tagged resources using a published scoring table, so the same answers always give the same results and every result can be audited.
2. **Nothing is generated.** Every word a person sees is pre-written and reviewed. The tool cannot affirm self-harm or say anything unexpected.
3. **Nothing is stored.** No accounts, cookies, local storage, analytics or server logs of answers. Nothing typed leaves the device.
4. **Agency, not prescription.** "Here are some options," never "you should." No diagnosis, no severity labels, alternatives always visible.
5. **Link out, never copy.** Results link to each unit's own page so details cannot go stale.
6. **Crisis help never depends on the quiz.** A crisis link (988, CAPS, emergency) is on every screen.

## How the quiz works

| Step | What it asks | Role |
|---|---|---|
| Screener | Which describes you? (7 options) | Filters resources by audience only. Not stored. |
| Q1 | "How are you today?" Optional free text. | Not scored. Checked on-device for crisis language only. |
| Q2 | What is taking up the most room? Pick up to 3 of 8 dimensions and mark one as the biggest focus. | Routing only. Picks the Q3 question bank and bridge options. Does **not** change the score. |
| Q3 | A short follow-up for the biggest-focus dimension, always with a "Something else" button. | Scored, highest weight. |
| Q4 | What kind of support sounds good? (talk, on my own, connect, practical help, not sure) | Scored. |
| Q5 | How soon would you like to get started? | Scored (pace). |

**Scoring.** For each eligible resource: `score = W3*q3 + W4*q4 + W5*q5`, where Q3 > Q4 > Q5 in weight. Results show the top match plus any near-ties, capped at 3, each with a one-line "how it differs." If Q3 is "Something else," results fall back to browse-by-dimension. All weights, the pace table, the bridge bonus and the tie margin are **placeholders kept in config** and are tuned later with reviewers.

**Blended dimensions.** Rather than writing a question for every combination, the Q3 follow-up is built from three layers: who you are, the biggest focus (one of eight core question banks), and up to two bridge options from the side dimensions. Dimensions are grouped into four families (Body and surroundings, Inner life, Connection, Livelihood and growth) to keep the bridge writing small.

**Crisis handling.** Q1 is the only free-text field. A rule-based phrase list runs in the browser. On a match, a fixed, pre-written screen shows 988, CAPS and emergency resources, and the person can keep going. The tool never replies to what was typed. The list is biased toward over-triggering and is authored with CAPS or similar professionals. Detection is a backstop, which is why the permanent crisis link and a note under the Q1 box exist.

## Build plan

The MVP is a **static, accessible, single-page-flow web app** that runs the quiz above with fixed rules.

**Non-goals for the MVP:** no language-model calls, no accounts or login, no stored answers, no free text over the network, no chat interface, no generated text, no diagnosis or severity labels.

**Content lives in JSON** so the team can update it without touching code:

- `resources`: id, name, unit, url, audience, campus, dimensions, subtopics, support types, speed, "how it differs," login-required flag, source and last-reviewed date.
- `q3_options`: per-dimension follow-up options and bridge options.
- `crisis_resources`: stored directly (the one exception to link-out) and reviewed often.
- `config`: scoring weights, pace table, bridge bonus, tie margin, crisis phrase list.

**Results must be deterministic:** same inputs, same output, same order (ties broken by name).

**Acceptance checks**

- Running the quiz twice with the same answers gives identical results.
- Changing only the Q2 selection does not change the ranking.
- At most 3 suggestions in the main results, with alternatives always visible.
- "Something else" still asks Q4 and Q5, then shows browse-by-dimension with its explanation.
- No network request carries any answer or Q1 text, and nothing is written to storage.
- A crisis phrase in Q1 shows the fixed screen and the quiz can continue.
- A crisis link is on every screen.
- Every result links to the unit's own page and says if a U-M login is required.
- WCAG 2.1 AA: full keyboard use, visible focus, screen-reader labels, contrast, no color-only meaning.

### Roadmap

| Stage | Scope | Gate before moving on |
|---|---|---|
| 1. MVP | Quiz and suggestions for Ann Arbor students and employees, added to the Tools & Resources page. Fixed rules, no AI, nothing stored. | Clinical review of questions and logic; privacy and legal review; action team approval |
| 2. Michigan App | Same tool as an add-on to the app's Well-Being tab. Anonymous usage data and feedback form only if privacy review allows. | App team agreement; privacy sign-off |
| 3. Deeper | Bigger question bank, all-of-campus resources, more audiences, safer uses of the Q1 reflection, AI for anonymous trends only, possibly a small local crisis-detection model. | Usage evidence; clinician-validated test data |
| 4. Beyond Ann Arbor | Flint and Dearborn, then peer institutions with less funding. | Local resource lists; partner buy-in |

### Inputs still needed before building

- The resource inventory with dimension, sub-topic, support type and speed tags.
- Final Q3 wording for all eight dimensions and bridges. Four are drafted (Financial, Physical, Environmental, Mental and emotional). Social, Spiritual, Work and career and Intellectual remain.
- The crisis phrase list and verified crisis numbers, prepared with CAPS.
- Official dimension labels and descriptors from the Well-being Collective.
- A decision on anonymous data collection (current decision: none in the first release).
- Confirmation that on-device crisis matching is buildable as described.

## Repository layout

| Path | What it is |
|---|---|
| `pitch-deck/` | The pitch deck (React 19, Vite, Tailwind). Includes the exported `pitch-deck.pdf`. |
| `Well-Being_Pitch_Companion_and_Build_Brief.pdf` | Source of truth: decisions, slide-by-slide guide, build spec, open items and sources. |
| `design/wellbeing-umich-design-spec.txt` | Colors, type and contrast checks taken from wellbeing.umich.edu, for the quiz UI. |
| `reports/` | One-page safety and risk brief. |
| `research_notes/` | Supporting research: AI precedents and regulation, crisis detection and safe messaging, legal and privacy review, U-M resources and crisis lines. |

### Running the pitch deck

```bash
cd pitch-deck
npm install
npm run dev       # local dev server
npm run build     # production build
npm run export    # export the deck to PDF (Playwright)
```

## Open questions

- Meeting date and length with the Well-being Collective action team are unconfirmed.
- Whether 2026-27 is the first of *two* well-being theme years is unverified.
- Positioning against the Michigan App Well-Being tab and Experience Rx needs confirming with the Collective.
- Crisis numbers (CAPS, SAPAC, 988) must be checked against official pages before any public use.
- The questions, scoring and crisis phrases have **not** been professionally reviewed yet. Getting that review is a stated ask, not a claim.

## Reviews required before launch

Office of the General Counsel (FERPA, health-data rules), ITS Information Assurance, the privacy office, accessibility (ECRT), HRPP/IRB if results may be published, and UHC CAPS clinical leadership for crisis wording and numbers. These are questions for those offices, not approvals we hold.

## Maintenance

Student-run, with a documented handoff and recruiting of new maintainers. Units own their own pages. Resources are reviewed whenever new ones are added and every few months, dead links are flagged automatically, and units can submit corrections through an update-request form.
