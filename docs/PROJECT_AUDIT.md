# DocuMind AI: architecture and improvement backlog

Reviewed on 2026-12-13 against commit `f39117b` (`main` and `feature-quiz`).

2026-12-17 follow-up on `fix/safe-spreadsheet-grounded-quiz`: the spreadsheet
evaluation finding below is addressed by a validated operation plan. Model
output is parsed as JSON and cannot execute Python code. Document quizzes now
require an exact source passage for each answer and reject invented table
references and broken word fragments. The fix passed 60 automated tests and
a live Brave check with synthetic CSV data.

## How the application works

1. `app/main.py` renders the Streamlit interface and stores active document, chat, and memory in `st.session_state`.
2. Upload handlers write each file to a temporary path, validate its extension, extract text, and split it into chunks.
3. A keyword index is ready when upload completes. FAISS embeddings build in the background for text documents.
4. `graph/workflow.py` routes spreadsheet questions to the DataFrame agent and other questions to retrieval followed by an LLM answer. `app/main.py` handles quizzes, exports, charts, prompts, and several fast paths directly.
5. Groq is the preferred model; Gemini is the fallback in parts of the app. Session memory is in process only.

## Prioritized findings

| Priority | Finding | Evidence and impact | Next action |
| --- | --- | --- | --- |
| P0 | Retrieval indexes were process globals. | `vector_store/bm25_store.py` and `vector_store/faiss_store.py` kept one cache for every Streamlit session. A later upload could replace another user's retrieval context. | Fixed on `fix/session-scoped-indexes`: pass a per-document index through the workflow. |
| P0 | Uploaded names were inserted into raw HTML. | `app/main.py` rendered `f.name` and `doc_name` with `unsafe_allow_html=True`. A crafted filename could inject markup into the page. | Escaped the active upload, document, and quiz text paths in the follow-up revision; continue reviewing other dynamic HTML. |
| P1 | Generated spreadsheet calculations do not reach the intended evaluation path. | `agents/dataframe_agent.py` imports `assert_no_domain_leakage` from `utils.validator`, but that function does not exist. The exception falls through to a generic answer. `app/main.py` also imports it for `_smart_transform`. | Define the intended validation contract and replace unrestricted expression evaluation with a constrained computation layer. |
| P1 | Upload validation and supported formats disagree. | `utils/validator.py` accepts `.doc`, `.ppt`, `.xls`, and `.md`; `ingestion/document_loader.py` cannot load them. The sidebar also lists `.ppt` although the loader only handles `.pptx`. | Align accepted extensions and provide one shared format list. |
| P1 | Document size and resource use are unbounded. | `.streamlit/config.toml` allows 2,000 MB uploads; `process_doc` reads full bytes and text, and `ingestion/csv_loader.py` materializes the full CSV and text rows. Chunking drops content after 200 sampled chunks. | Set realistic limits and stream or page large data. Show users when content is omitted. |
| P1 | Upload files can remain in the system temporary directory. | `process_doc` and `process_multi_parallel` use `NamedTemporaryFile(delete=False)`. The follow-up revision cleans files on removal, replacement, and processing failure; abandoned sessions still need lifecycle cleanup. | Introduce session-owned temporary storage with automatic expiry. |
| P1 | The startup source guard was inactive. | `app/main.py` imported a nonexistent `scan_source_files` function. | It now calls the existing `scan_for_secrets` function. |
| P1 | Logging failed for unbound loggers. | `utils/logger.py` formatted `{extra[module]}`, while many modules imported Loguru's unbound `logger`. | It now uses the built-in `module` field; regression tests run without logging format errors. |
| P2 | Answer grounding is limited. | `agents/qa_agent.py` sends at most 7,000 characters of retrieved content, and `chunking/text_chunker.py` samples at most 200 chunks. Evidence is a few raw chunks, without page or cell provenance. | Preserve source metadata, retrieve by source, and evaluate answer accuracy on a document set. |
| P2 | The automated quality gate was minimal. | The repository originally had only `tests/__init__.py`. | The follow-up revision adds focused regression tests and a GitHub Actions workflow. Application dependencies still need a lock strategy and duplicate cleanup. |
| P2 | Documentation and packaging drift. | README refers to `LICENSE`, which is absent; it also describes `.ppt` and features inconsistently with code. Docker disables CORS and XSRF protection. | Reconcile docs with behavior and review deployment defaults. |

## Development order

1. Complete session isolation and test two concurrent document owners.
2. Fix raw HTML injection, upload size limits, temporary file lifecycle, and accepted formats.
3. Replace generated `eval` with a constrained spreadsheet query design; add calculation cases.
4. Split `app/main.py` into upload, chat, export, and presentation modules without changing user behavior.
5. Add document provenance, retrieval evaluations, and observable error handling.
6. Add CI, dependency pinning, deployment checks, and documentation updates.

## Repository workflow

- `main` is the release branch; `feature-quiz` is an existing local branch at the same commit as `main` and currently has no unique commits.
- Create short lived branches from the latest `main`, such as `fix/session-scoped-indexes` or `feat/source-citations`.
- Make one focused change per branch with relevant tests, then open a pull request to `main`. Require a passing CI check and review the diff before merge.
- Delete branches after merge. Keep `feature-quiz` until its intended role is clarified; avoid treating it as a second release branch by default.
- At initial inspection, GitHub had only `main`. PR #1 was subsequently opened from `fix/session-scoped-indexes`.

## Follow-up from the first manual test

The user tested the open pull request on 2026-12-13 and reported identical suggested prompts, prompts remaining after upload removal, slow first processing, failed quiz generation, an AI busy message, and poor layout. They clarified that the **suggested prompts** matched across windows; the active document filenames were different. The earlier apparent cross-window file reuse was not established by that test.

Confirmed cause: the Groq key returned HTTP 404 for the hardcoded `llama-3.3-70b-versatile` model. The same account listed `openai/gpt-oss-20b`, which answered a live health request. Gemini also answered a live health request. The first revision generated prompts through the failing AI call and fell back to the same six generic questions in every session.

The follow-up revision uses fast document-specific prompt suggestions without an AI request, clears state when an upload is removed, fixes quiz parsing and provider fallback, and improves the active workspace layout. See `docs/RETEST_PLAN.md` for the manual checks before merging the pull request.
