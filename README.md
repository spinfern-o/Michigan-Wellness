# U-M Well-being Resource Finder

Student-built MVP for helping University of Michigan students and employees find an appropriate place to start among existing well-being resources.

The current product is a static, browser-only prototype. It does not require a login, send questionnaire answers to a server, or use a production AI model.

## Open the MVP

No installation or build step is required.

1. Open [`app/frontend/mvp/index.html`](app/frontend/mvp/index.html) in a modern browser.
2. Alternatively, open the root [`MVP/index.html`](MVP/index.html) compatibility path.

The published prototype URL is documented in [`app/frontend/mvp/README.md`](app/frontend/mvp/README.md).

## What is implemented

- audience filtering for undergraduate, graduate/professional, faculty, staff, Michigan Medicine, and combined student/employee users;
- an optional Q1 free-text check performed locally in the browser using fixed, pre-written safety phrases;
- the pitch-deck questionnaire flow: audience screener followed by Q1 through Q5;
- deterministic, fixed-rule resource matching;
- up to three suggested resources, with ties handled consistently;
- a full resource directory available without completing the questionnaire;
- a fixed urgent-help screen and persistent urgent-help access;
- no login, database, analytics pipeline, server-side answer collection, or runtime AI model;
- in-memory answers that disappear when the page is refreshed or closed.

The current matching weights and safety-language list are prototype values and require the professional review described in the technical documents.

## Repository structure

```text
app/
├── frontend/
│   ├── mvp/                 Current runnable static MVP
│   ├── pitch-deck/          Existing React/Vite pitch deck
│   ├── wellness-diagnostic/ Existing legacy diagnostic prototype
│   └── legacy-root/         Original root HTML prototype
├── backend/                 Proposed backend boundary; no backend is implemented
└── docs/
    ├── technical/           Frontend and backend technical designs
    ├── design/              Design specifications
    ├── reports/             Project reports and safety brief
    ├── research_notes/      Supporting research notes
    └── source-materials/    Original project source materials
```

Root-level compatibility links preserve the earlier paths, including `index.html`, `pitch-deck/`, `wellness-diagnostic/`, `design/`, `reports/`, `research_notes/`, and the companion brief PDF. Root links are also provided for the MVP and both technical documents.

## Technical documents

- [`app/docs/technical/Frontend_Technical_Design.pdf`](app/docs/technical/Frontend_Technical_Design.pdf) and its editable DOCX describe the implemented browser experience, questionnaire flow, matching rules, privacy behavior, accessibility, and frontend test plan.
- [`app/docs/technical/Backend_Technical_Design.pdf`](app/docs/technical/Backend_Technical_Design.pdf) and its editable DOCX describe a proposed future backend, data model, API boundary, access controls, review workflow, rollback, link checks, testing, and questions for U-M reviewers.

The backend design is a proposal, not an implemented service. Before backend development begins, U-M should confirm the authoritative resource source, integration target, hosting, identity provider, data restrictions, content ownership, approval process, logging, retention, and incident requirements.

## Other runnable project areas

### Pitch deck

The existing pitch deck is a Vite project:

```bash
cd app/frontend/pitch-deck
npm install
npm run dev
```

Use `npm run build` for a production build or `npm run export` for its existing export workflow. Installing dependencies requires network access and creates local generated files; it is not required to open the MVP.

### Legacy prototypes

- Open [`app/frontend/wellness-diagnostic/index.html`](app/frontend/wellness-diagnostic/index.html) for the earlier diagnostic prototype.
- Open [`app/frontend/legacy-root/index.html`](app/frontend/legacy-root/index.html) for the original root prototype.

These are retained for history and comparison. The current MVP is `app/frontend/mvp/`.

## Backend status and privacy boundary

`app/backend/` currently contains planning documentation only. The proposed backend would maintain a versioned resource catalog, controlled updates, review history, rollback, and link checks. By default it must not receive Q1 text, Q2-Q5 answers, complete answer paths, U-M identifiers, or model-training data.

Any future CNN or other classifier research should remain separate from production and use only specifically authorized research data and environments.

## Repository integrity after reorganization

Before this README was updated, all 25 files tracked in the original Git `HEAD` were checked by comparing each original Git blob hash with the content hash resolved through its current path. The result was:

- 25 original tracked files checked;
- 0 content-hash mismatches;
- 0 missing original paths;
- 0 broken compatibility links.

This README is the only original tracked file intentionally edited after that verification. Existing files were reorganized by moving them into `app/`; their internal contents were not rewritten. Compatibility links keep prior paths resolvable.

## Validation performed

- original tracked-file content/hash comparison against Git `HEAD`;
- compatibility-link and old-path resolution check;
- JavaScript syntax check for `app/frontend/mvp/app.js`;
- PDF render and visual review of the frontend and backend technical documents.

## Project status

This is a prototype for review and discussion. Resource metadata, crisis wording, matching weights, privacy choices, accessibility, integration, and governance require appropriate U-M approval before public production use.
