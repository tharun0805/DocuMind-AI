# DocuMind product roadmap

## Current implementation

The existing document workspace supports PDF, DOCX, PPTX, spreadsheet, CSV, and TXT ingestion; hybrid BM25 and vector retrieval; cited document Q&A; multi-document comparison; charts, quizzes, summaries, exports, and voice input. The new general workspace adds durable local conversations and search, a managed upload library, explicit notes, Groq/Gemini selection, optional keyless web evidence, a prompt library, and response controls. It uses a local SQLite database in `data/`. Both chat surfaces can select instruction-only Skills; local mode can create and import `SKILL.md` files.

This release is **single-tenant local software**. The database and files are shared by everyone who can reach the server. Keep the service on loopback or behind an authenticated access layer. Do not call it a multi-user enterprise deployment until the next phase is complete.

## P0: shared deployment foundation

1. Replace the single-tenant Streamlit state boundary with a backend API and authenticated UI. Support OIDC or SAML SSO, organization/workspace membership, and role-based access control. Enforce scope in every database query and retrieval operation.
2. Move durable records to PostgreSQL with migrations, backups, retention, and restore drills. Store uploaded originals in encrypted object storage. Add per-workspace quotas and deletion workflows.
3. Add ingestion jobs with a queue, retries, progress, cancellation, file scanning, MIME verification, OCR, and dead-letter handling. Record source version, page/slide/sheet coordinates, and content hash.
4. Make citation IDs server generated and validate that each cited passage belongs to the active workspace and source version. Show exact evidence, not just a document name.
5. Add request deadlines, rate limits, token/cost budgets, audit logs, structured logs, traces, health/readiness endpoints, and alerting. Run dependency and secret scanning in CI.
6. Evaluate answers on a curated document set: retrieval recall, citation accuracy, abstention, latency, and cost. Gate releases on these measurements.

## P1: useful product integrations

| Area | Features and integrations | Guardrail |
| --- | --- | --- |
| Knowledge | Google Drive, SharePoint/OneDrive, Confluence, Notion, S3, and a watched folder | Permission-aware sync, freshness, revocation, deletion |
| Web | Hardened search backend, page extraction, date filters, source comparison | Opt-in per turn, URL safety, show publication date |
| Models | Groq, Gemini, and an admin model registry | Secrets server-side, budgets, provider health and fallback |
| Documents | OCR for scans, JSON and Markdown, table extraction, source version diffs | File type and size validation, malware scanning |
| Workspace | Shared collections, folders, saved searches, annotations, feedback, export | ACLs on every item and export |
| Tools | Safe calculator, SQL read-only analytics, charting, citation checker, structured extraction | Allowlisted operations, no arbitrary code execution |
| Memory | User-approved preferences, project notes, scoped retrieval, expiry, forget controls | No silent learning from conversations |
| Delivery | REST API, webhooks, Slack/Teams bot, scheduled briefs | Scoped service accounts and action approval |

## P2: differentiation

- Evidence graph across documents: track claims, contradictions, and changes over time.
- Review workflow for policies, contracts, and procedures with human sign-off and provenance.
- Extraction templates for invoices, contracts, reports, and SOPs with schema validation.
- Multilingual retrieval and answers with explicit translation provenance.
- Offline workspace mode with local models and local embeddings.
- Admin dashboard for quality, source freshness, costs, usage, and access reviews.
- Plugin/capability registry with declared permissions, test fixtures, versioning, and operator approval for external actions.

## Implementation sequence

Start with the P0 identity and data boundary before adding third-party connectors or shared memory. Then implement one connector end to end, including ACL sync, revocation, citations, and tests. Add further connectors through the same interface. Keep external writes disabled until the action approval and audit path exists.

## Reference comparison

The [reference repository](https://github.com/Premchand916/Document_Qa_with-Agentic) describes a FastAPI UI, durable turns, versioned citations, OCR, governed SOP/SOW connector, bounded memory, capability registry, and cancellation/replay. Its README also labels some items as future work, so verify a feature in code and tests before treating it as complete. DocuMind already has hybrid retrieval and data/chart/quiz features that the reference README lists as limitations or future work. The practical next step is to combine those strengths under a proper shared access boundary.
