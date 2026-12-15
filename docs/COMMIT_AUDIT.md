# Commit history audit

Audited `origin/main` at `17af6651f9cb441eefd37f6f1e3e34b337fc10b2` (`HEAD` matched the remote after fetch). This report covers all 109 commits.

Method: compare every commit with its parent and count lines attributed by `git blame HEAD` across current tracked files. A zero blame count does **not** prove that a commit is removable: deletions, refactors, configuration history, and release provenance can still matter.

## Findings

- Empty commits: 1 (`141c066`).
- Commits with no surviving line attribution: 19, including the empty commit. The other 18 changed code or files at the time and were later rewritten, deleted, or refactored. They are not proven safe to drop individually.
- Merge commits: 0.
- Release tags: `v0.7.0`, `v0.8.0`, `v0.9.0`, `v1.0.0`. Rewriting ancestors would move or strand these tags.
- The latest commit changes 26 files and adds the current session-isolation tests and document workspace. It is not a cleanup candidate.
- The current working tree has uncommitted application work. Do not rewrite `main` before preserving it.

## Per-commit evidence

| Commit | Subject | Files changed | Current lines attributed |
| --- | --- | ---: | ---: |
| `7bb7b43` | Initial commit | 2 | 0 |
| `92cc986` | Revise .gitignore for environment and tool exclusions | 1 | 5 |
| `d6081c3` | Update .gitignore to modify ignored files | 1 | 6 |
| `e166e04` | phase: complete Phase 0 - requirements, logging, config, security setup | 17 | 22 |
| `5e09665` | phase: complete Phase 1 - document ingestion pipeline for PDF, DOCX, PPTX, XLSX, CSV, TXT | 8 | 102 |
| `b09f6fb` | fix: update langchain text splitter import to langchain-text-splitters | 3 | 11 |
| `48fd1a6` | phase: complete Phase 2 - embeddings, FAISS vector store, BM25 index, hybrid retrieval with RRF | 3 | 52 |
| `ec867d8` | fix: update langchain prompts import to langchain-core | 8 | 44 |
| `b84d6e6` | fix: switch to models/gemini-2.5-flash and update chaining logic | 2 | 2 |
| `141c066` | phase: complete Phase 3 - agents, LangGraph workflow, and final integration | 0 | 0 |
| `c771df0` | fix: update HuggingFaceEmbeddings import to langchain-huggingface | 1 | 0 |
| `c34f26e` | phase: complete Phase 4 - session memory with multi-turn conversation | 4 | 38 |
| `cf135c9` | feat: add DataFrame agent for Excel and CSV computation | 1 | 16 |
| `b03b080` | feat: update workflow to route computational questions to DataFrame agent | 1 | 5 |
| `9241981` | phase: complete Phase 5 - DataFrame tool, DataFrame agent, updated workflow with computation routing | 3 | 29 |
| `5848b11` | phase: complete Phase 6 - premium dark theme Streamlit UI | 2 | 206 |
| `d6ec9ff` | feat: add centralized error handler with custom exceptions | 1 | 12 |
| `9472ee5` | feat: add file and question validator | 1 | 5 |
| `3d14122` | feat: add performance tracker with timing decorator | 1 | 9 |
| `3e77f97` | phase: complete Phase 7 - security, validation, error handling, performance tracking | 1 | 0 |
| `35cafa2` | chore: add new libraries for 20 extraordinary features | 2 | 5 |
| `56d900b` | chore: add output files to gitignore | 1 | 2 |
| `812a5b6` | feat: Feature 1 - AI explains and summarizes instead of copying document text | 1 | 6 |
| `85bff20` | feat: Feature 2 - workflow returns evidence with every answer | 1 | 5 |
| `885d1eb` | feat: Feature 3 - answer mode selector and evidence panel UI | 1 | 0 |
| `37c90f8` | feat: Feature 4 - adaptive clarification engine | 1 | 54 |
| `3172e77` | feat: Feature 5 - auto prompt suggestions after every answer | 1 | 43 |
| `47e34f0` | feat: Feature 6 - next best actions panel | 1 | 47 |
| `8a5b76a` | feat: Feature 7 - fast preview responses | 1 | 32 |
| `46e5063` | feat: Feature 8 - entity extraction dashboard agent | 1 | 53 |
| `0f575d9` | feat: Feature 9 - living insight layer agent | 1 | 63 |
| `b97679b` | feat: Feature 10 - document map and smart navigation agent | 1 | 50 |
| `00b2dda` | feat: Feature 11 - ask by selection agent | 1 | 36 |
| `407d08f` | feat: Feature 12 - conversation memory per file | 1 | 25 |
| `f2db5d2` | feat: Feature 13 - document to action agent | 1 | 50 |
| `9ed7212` | feat: Feature 14 - file export tool for TXT DOCX and CSV download | 1 | 27 |
| `6d62b80` | feat: Feature 15 - multi document workspace agent | 1 | 33 |
| `00cb4db` | feat: Features 16 17 18 - knowledge expansion YouTube and similar resources | 1 | 62 |
| `5ceab71` | feat: Feature 19 - voice and audio querying agent | 1 | 16 |
| `067444d` | feat: Feature 20 - complete UI with all features integrated | 1 | 86 |
| `6766e43` | feat: Feature 20 - complete main app wiring all 20 features together | 1 | 2 |
| `b6704de` | perf: optimize app speed - lazy loading, caching, parallel execution, smart clarification | 1 | 0 |
| `381c512` | fix: improve voice agent with proper error handling | 1 | 28 |
| `d6619ed` | fix: voice input now works on HTTPS deployment, shows helpful message on localhost | 1 | 0 |
| `f462941` | perf: lazy imports and cache resource for 5x faster startup | 1 | 9 |
| `cd9760f` | feat: add app config utility | 1 | 10 |
| `139a76d` | chore: add streamlit config for faster startup and dark theme | 1 | 10 |
| `0823c18` | fix: add fallback broad retrieval when hybrid search returns weak results | 1 | 0 |
| `68f5f7d` | fix: QA agent now answers general questions using document context | 1 | 0 |
| `0d63ec7` | fix: remove file size limit - increase to 2GB | 1 | 1 |
| `ae065d0` | fix: remove file size restriction from validator | 1 | 2 |
| `e405a3e` | perf: increase chunk size and overlap for better context coverage | 1 | 8 |
| `cd4679a` | perf: increase retrieval count and add resilient error handling | 1 | 12 |
| `28b1c50` | perf: enable fast reruns in streamlit config | 1 | 3 |
| `6161b58` | perf: cache embedding model permanently with st.cache_resource | 1 | 0 |
| `1c70af4` | perf: cache BM25 index permanently | 1 | 6 |
| `179bb5f` | perf: cache FAISS index permanently - no disk reload on every search | 1 | 8 |
| `ddea9af` | perf: single shared Gemini LLM connection for entire app | 1 | 0 |
| `2e595b4` | fix: update all agents to use shared LLM provider - removes undefined variable errors | 14 | 91 |
| `97c8171` | perf: replace Gemini intent classification with instant rule-based detection | 1 | 9 |
| `47c1a2c` | feat: extraordinary UI redesign + real YouTube and web resource links + speed optimization | 1 | 2 |
| `b30853f` | perf: switch to Groq LLM - 10x faster than Gemini free tier | 1 | 2 |
| `a56550a` | feat: add Groq API key support | 1 | 3 |
| `e791b7c` | chore: add langchain-groq dependency | 1 | 1 |
| `d9d9ea9` | feat: complete 10/10 UI with quiz, TTS, smart prompts, real resource links | 1 | 1 |
| `f888548` | chore: add GROQ_API_KEY to env example | 1 | 1 |
| `4c1404b` | perf: load embedding model from local cache - eliminates download delay | 1 | 3 |
| `d6bbcb2` | perf: switch to Groq llama-3.3-70b - fastest and smartest free model | 1 | 1 |
| `8fef0e4` | feat: complete 10/10 app - charts, quiz with scoring, TTS, export PDF/DOCX/CSV, smart prompts, premium UI | 1 | 10 |
| `c8e5bc5` | chore: add plotly for chart generation | 1 | 1 |
| `e29a8ea` | chore: add models/ folder to gitignore | 1 | 1 |
| `8d638b5` | perf: load embedding model from local path for instant startup | 1 | 0 |
| `54b387c` | feat: complete redesign - auto charts, auto resources, auto quiz, no separate tabs, premium Sora font UI | 1 | 33 |
| `d30cf95` | perf: local model cache for instant loading | 1 | 0 |
| `b78e1d0` | perf: Groq llama-3.3-70b as primary LLM | 1 | 1 |
| `d5314d6` | feat: complete rebuild - real Plotly charts, auto resources at bottom, quiz, TTS, export, premium UI | 1 | 22 |
| `e49957a` | chore: add plotly, kaleido, pillow, langchain-groq | 1 | 3 |
| `8631ec9` | fix: hero HTML rendering as raw text - split into smaller markdown blocks | 1 | 3 |
| `d7adae5` | fix: complete hero section rewrite - proper CSS animations, stats grid, feature cards all rendering correctly | 1 | 0 |
| `a7a7e3e` | fix: render hero inside iframe using components.html - bypasses all Streamlit CSS conflicts | 1 | 4 |
| `ebc7097` | fix: uploadupload glitch, evidence expander icon, parallel indexing for faster upload | 1 | 0 |
| `de6a262` | perf: reduce chunk size for faster document processing | 1 | 0 |
| `b444d79` | fix: uploadupload glitch CSS fix, parallel indexing, faster loading | 1 | 4 |
| `992146c` | perf: streamlit config for faster startup and better performance | 1 | 3 |
| `df74172` | fix: QA agent always provides answer - never says cannot find info | 1 | 1 |
| `769b33f` | fix: retriever fallback to broad search when no chunks found | 1 | 0 |
| `633b212` | feat: multi-document query and comparison with proper document attribution | 1 | 71 |
| `3029db8` | feat: multi-document support - upload multiple docs, switch between them, query all simultaneously | 1 | 2 |
| `b50f92c` | perf: disable file watcher to stop torchvision scan and speed up startup | 1 | 2 |
| `353283e` | perf: add env vars to suppress transformer warnings and telemetry | 1 | 2 |
| `1236d91` | perf: batch FAISS indexing for faster document processing | 1 | 1 |
| `2842f47` | perf: load embedding from local path - eliminates 30sec download on every start | 1 | 1 |
| `d924714` | perf: preload embedding model, parallel indexing, env vars suppress warnings | 1 | 0 |
| `5de375a` | perf: disable file watcher, fast reruns enabled | 1 | 1 |
| `e1cde00` | fix: add pptx and ppt to supported file types | 1 | 1 |
| `7f6f3c1` | feat: add PPTX export, Excel generation from document data | 1 | 82 |
| `0e9ef16` | fix: document generation actually creates downloadable files, parallel processing, chart detection improved | 1 | 5 |
| `faa11d0` | fix: document generation actually creates downloadable files, parallel processing, chart detection improved | 1 | 0 |
| `e259411` | fix: quiz randomization, stop button, chart detection, multi-doc, answer alignment, premium logo | 1 | 469 |
| `d81febd` | phase: complete Phase 7 - all agents, UI, memory, vector store, ingestion finalized | 21 | 2413 |
| `c1b88c4` | phase: complete Phase 8 - Security and Observability | 10 | 795 |
| `469305e` | Update utils initialization | 1 | 6 |
| `add60ec` | phase: complete Phase 9 - Docker and deployment configuration | 3 | 104 |
| `2991aef` | perf: use background FAISS build - app ready in 5s instead of 60s | 1 | 1 |
| `a58524e` | fix: smart prompts now sample whole document - beginning, middle and end | 1 | 7 |
| `82b7388` | fix: gen_prompts and gen_quiz now sample full document and require specific meaningful questions | 1 | 90 |
| `4d4f613` | fix: remove LLM call from upload flow - 5x faster upload, prompts now generate correctly in main thread | 1 | 9 |
| `f39117b` | phase: complete Phase 10 - final release | 1 | 342 |
| `17af665` | fix: improve document chats and isolate data between sessions | 26 | 1698 |

## Recommendation

Keep published history intact. The sole provably empty commit is `141c066`; deleting it would rewrite every descendant commit and invalidate published commit IDs and release-tag ancestry without changing the application. If a shorter public history is required, prepare a new release branch with a single baseline snapshot, preserve the existing branch and tags as an archive, and migrate only after reviewing links, forks, CI, and deployment references.
