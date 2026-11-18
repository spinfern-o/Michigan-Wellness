# Proposed backend

The current MVP is fully static and has no backend, database, authentication, analytics pipeline, or runtime model service.

The proposed backend is intentionally limited to:

- a versioned public resource catalog;
- authenticated resource-owner update requests and review;
- approval history and rollback;
- scheduled link checks and review reminders;
- optional, separately approved aggregate pilot measurement.

Questionnaire answers and Q1 text should not be accepted by the backend. Any future classifier research should run in a separate approved research environment and should not learn from live responses.

Before implementation, U-M should confirm the integration target, authoritative resource source, hosting platform, identity provider, data restrictions, logging and retention rules, content ownership, approval workflow, and incident process.

The full proposed architecture is in `../docs/technical/Backend_Technical_Design.docx` and `../docs/technical/Backend_Technical_Design.pdf`.
