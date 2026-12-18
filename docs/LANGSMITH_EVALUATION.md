# Evaluate DocuMind in LangSmith Cloud

DocuMind's evaluation screen is the LangSmith Cloud **Datasets / Experiments**
view. The local app does not show an Evaluation page. This integration runs
only when you explicitly execute the evaluation command; normal Chat and
Documents activity is not automatically traced.

The reviewed cases in `evaluation/langsmith_cases.py` are invented. They do
not read uploaded files, chats, notes, Skills, or session storage. LangSmith
Cloud stores the synthetic dataset, experiment inputs, model outputs, and
scores so experiments can be compared across runs. That cloud retention is
separate from DocuMind's session-only user data.

## One-time setup

1. Create a LangSmith account and a personal or service API key in LangSmith.
2. Put `LANGSMITH_API_KEY=...` in the project's untracked `.env` file. Never
   paste a key into chat or commit it to Git. Organization-scoped keys may
   also require `LANGSMITH_WORKSPACE_ID`.
3. Keep `LANGSMITH_TRACING=false` in `.env`. The evaluation SDK still uploads
   explicitly requested experiments; this prevents broad tracing of normal
   application sessions.
   If your LangSmith organization is in the EU region, set
   `LANGSMITH_ENDPOINT=https://eu.api.smith.langchain.com` too.
4. Install the project's Python dependencies, including `langsmith==0.18.0`.
   The app's existing virtual environments may need repair if their Python
   executable points to a removed installation.

## Run experiments

From the project root, with a working Python environment:

```powershell
python -m evaluation.langsmith_eval --mode retrieval
```

This uploads the fixed synthetic dataset if needed, runs the app's real intent
classifier, route planner, and lexical `DocumentIndex`, then uploads intent
accuracy, route accuracy, retrieval hit@3, recall@3, and reciprocal rank@3
scores. It makes no Groq or Gemini calls.

For generated document answers, configure a Groq or Google API key locally and
run:

```powershell
python -m evaluation.langsmith_eval --mode rag
```

RAG mode also runs the application's `generate_answer` path and uploads a
deterministic answer-facts score. It makes provider calls and may use quota.
Both commands run cases sequentially. They print an experiment URL; open it
in LangSmith to inspect each case and compare experiments. The dataset is
named `documind-synthetic-rag-v2`. The earlier v1 dataset remains available
for comparison; its overly literal answer score should not be used as a
quality baseline.

If that dataset already exists, the script checks its questions, excerpts,
and reference outputs against the reviewed fixtures. It stops if they differ;
it never replaces unknown cloud examples or evaluates them by accident.

## Add a LangSmith judge

The script's code evaluators are objective checks for route, retrieved gold
passages, and required facts. For nuanced answer quality, open the RAG
experiment in LangSmith and configure an **LLM-as-a-judge** evaluator against
the experiment's `answer` output, dataset `answer` reference, and retrieved
excerpts. Ask it to grade correctness and whether claims are supported by
retrieved text. Review a sample of judge decisions manually: a judge can be
wrong, especially when it shares a provider with the answer model.

Keep any future production tracing separate. Turning on global LangSmith
tracing would send real user prompts and document content to the cloud, which
does not match DocuMind's current session-only privacy design.
