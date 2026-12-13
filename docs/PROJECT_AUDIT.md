# DocuMind AI: architecture and improvement backlog

Reviewed on 2026-12-13 against commit `f39117b` (`main` and `feature-quiz`).

## How the application works

1. `app/main.py` renders the Streamlit interface and stores active document, chat, and memory in `st.session_state`.
2. Upload handlers write each file to a temporary path, validate its extension, extract text, and split it into chunks.
3. A keyword index is ready when upload completes. FAISS embeddings build in the background for text documents.
4. `graph/workflow.py` routes spreadsheet questions to the DataFrame agent and other questions to retrieval followed by an LLM answer. `app/main.py` handles quizzes, exports, charts, prompts, and several fast paths directly.
5. Groq is the preferred model; Gemini is the fallback in parts of the app. Session memory is in process only.

## Prioritized findings

| Priority | Finding | Evidence and impact | Next action |
| --- | --- | --- | --- |
| P0 | Retrieval indexes were process globals. | `vector_store/bm25_store.py` and `vector_store/faiss_store.py` kept one cache for every Streamlit session. A later upload could replace another user's retrieval context. | In progress on `fix/session-scoped-indexes`: pass a per-document index through the workflow. |
| P0 | Uploaded names are inserted into raw HTML. | `app/main.py` renders `f.name` and `doc_name` with `unsafe_allow_html=True`. A crafted filename can inject markup into the page. | Escape dynamic values or render them with native Streamlit widgets. |
| P1 | Generated spreadsheet calculations do not reach the intended evaluation path. | `agents/dataframe_agent.py` imports `assert_no_domain_leakage` from `utils.validator`, but that function does not exist. The exception falls through to a generic answer. `app/main.py` also imports it for `_smart_transform`. | Define the intended validation contract and replace unrestricted expression evaluation with a constrained computation layer. |
| P1 | Upload validation and supported formats disagree. | `utils/validator.py` accepts `.doc`, `.ppt`, `.xls`, and `.md`; `ingestion/document_loader.py` cannot load them. The sidebar also lists `.ppt` although the loader only handles `.pptx`. | Align accepted extensions and provide one shared format list. |
| P1 | Document size and resource use are unbounded. | `.streamlit/config.toml` allows 2,000 MB uploads; `process_doc` reads full bytes and text, and `ingestion/csv_loader.py` materializes the full CSV and text rows. Chunking drops content after 200 sampled chunks. | Set realistic limits and stream or page large data. Show users when content is omitted. |
| P1 | Upload files remain in the system temporary directory. | `process_doc` and `process_multi_parallel` use `NamedTemporaryFile(delete=False)` without a corresponding cleanup path. | Introduce session-owned temporary storage and cleanup on replacement or session end. |
| P1 | The startup source guard is inactive. | `app/main.py` imports `scan_source_files` from `utils.validator`, where it is absent; the exception is caught and logged as skipped. | Use the existing security audit module or remove the misleading guard. |
| P1 | Logging fails for unbound loggers. | `utils/logger.py` formats `{extra[module]}`, while many modules import Loguru's unbound `logger`. The workflow test produced repeated `KeyError: 'module'` logging errors. | Set a default module value or use the record's built-in `module` field. |
| P2 | Answer grounding is limited. | `agents/qa_agent.py` sends at most 7,000 characters of retrieved content, and `chunking/text_chunker.py` samples at most 200 chunks. Evidence is a few raw chunks, without page or cell provenance. | Preserve source metadata, retrieve by source, and evaluate answer accuracy on a document set. |
| P2 | The automated quality gate is minimal. | The repository had only `tests/__init__.py`; there is no tracked GitHub Actions workflow. Dependencies have broad or absent version bounds and duplicate entries. | Add focused tests, a CI workflow, and a locked dependency strategy. |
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
- GitHub remote inspection on 2026-12-13 showed only `main`. No remote branch or pull request has been created for this audit.
