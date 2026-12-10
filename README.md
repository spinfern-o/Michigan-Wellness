# U-M Well-being Resource Finder

Student-built MVP for helping University of Michigan students and employees find an appropriate place to start among existing well-being resources.

The current product is a static, browser-only resource-navigation and outreach prototype. It does not perform a clinical assessment, provide treatment, require a login, send questionnaire answers to a server, or use a production AI model.

## Open the MVP

No installation or build step is required.

1. Open [`app/frontend/mvp/index.html`](app/frontend/mvp/index.html) in a modern browser.

The published prototype URL is documented in [`app/frontend/mvp/README.md`](app/frontend/mvp/README.md).

## What is implemented

- audience filtering for undergraduate, graduate/professional, faculty, staff, Michigan Medicine, and combined student/employee users;
- an optional Q1 free-text check performed locally in the browser using fixed, pre-written safety phrases;
- the pitch-deck questionnaire flow: audience screener followed by Q1 through Q5, framed as resource navigation rather than diagnosis;
- deterministic, reviewable answer-to-resource matching with explicit cross-dimensional bridge rules;
- up to three suggested resources that have a positive Q3 mapping and finish within one point of the strongest match;
- a full resource directory available without completing the questionnaire;
- a fixed urgent-help screen and persistent urgent-help access;
- no login, database, analytics pipeline, server-side answer collection, or runtime AI model;
- in-memory answers that disappear when the page is refreshed or closed.

Reviewer Mode presents the fixed scoring contract, bridge behavior, sample cases, and a row-by-row score table for committee review. The current mappings, point values, resource inventory, and safety-language list remain prototype values requiring professional approval.

The public copy uses qualitative social-norm language only. Any numeric campus norm requires an approved U-M source, defined population, content owner, and review date. A proposed governance model asks one staff ambassador or subject-matter reviewer for each well-being dimension to review its questions, mappings, resources, and norms language.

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

Project files live under `app/` so the repository root stays small and unambiguous. The repository does not use root-level symbolic links; use the paths shown above.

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

Before the reorganization was committed, all 25 files tracked in the original Git `HEAD` were checked by comparing each original Git blob hash with the content at its reorganized destination. There were 0 content-hash mismatches. Existing project files were moved into `app/` without rewriting their internal contents; this README was intentionally updated to document the new layout.

Temporary root-level compatibility links used during the reorganization have now been removed so GitHub displays only the real directory structure. Historical files remain available at their corresponding locations under `app/`.

## Validation performed

- original tracked-file content/hash comparison against Git `HEAD`;
- reorganized-file destination and content verification;
- JavaScript syntax check for `app/frontend/mvp/app.js`;
- PDF render and visual review of the frontend and backend technical documents.

## Project status

This is a prototype for review and discussion. Resource metadata, crisis wording, matching weights, privacy choices, accessibility, integration, and governance require appropriate U-M approval before public production use.
