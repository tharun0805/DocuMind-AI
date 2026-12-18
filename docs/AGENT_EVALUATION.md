# Agent and RAG evaluation

## Use it in DocuMind

Run the local Streamlit app and choose **Evaluation** in the sidebar, next to
Chat and Documents. Select **Run evaluation** for the offline benchmark. The
page shows headline scores, all other metrics, and expandable results for
each synthetic question. Use **Use this run as session baseline** to compare
later runs, or **Clear session results** to remove the report and baseline.

To score generated answers, check **Include generated answers**, optionally
check **Also ask an AI judge**, then select **Run evaluation**. This is an
explicit provider call using only the invented test cases. The page is
available in local mode and is hidden in public mode. Reports and baselines
exist only in the current Streamlit session; this page writes no files.

The command-line runner below remains for automated CI checks. You do not
need it to use the Evaluation page.

The evaluation suite uses the versioned, invented cases in
`evaluation/rag_cases.json`. The dataset includes answerable questions,
unanswerable questions, distractor passages, a two-fact summary, and a
spreadsheet routing case. Review the annotations when adding cases; an
incorrect gold passage makes the metric misleading. Never add user uploads,
chat history, credentials, or private Skills to this dataset.

## Offline CI gate

```powershell
python -m evaluation.agent_eval
```

This calls the application's real intent classifier, planner, and in-memory
BM25 document index. It does not use an API key or call an LLM. CI fails if
intent, route, hit@3, or recall@3 fall below 1. Reciprocal rank and precision
are reported; compare them with a saved baseline to detect deterioration.
The JSON output includes aggregate metrics and numeric case scores only.

Metrics:

- `hit_at_3`: at least one expected passage is in the first three results.
- `recall_at_3`: fraction of expected passages retrieved in those results.
- `mrr_at_3`: reciprocal rank of the first expected passage.
- `precision_at_3`: fraction of retrieved passages marked relevant. It is
  reported, not hard-gated, because the index returns supporting and
  distractor passages from these tiny fixtures.
- `intent` and `route`: match the dataset's expected agent decisions.

## Optional generated-answer evaluation

```powershell
python -m evaluation.agent_eval --live
python -m evaluation.agent_eval --live --judge
```

`--live` calls the application's document QA agent through the configured
Groq or Google provider, using only synthetic questions and excerpts. It
checks required answer phrases, forbidden distractor facts, abstention for a
missing fact, and the precision and recall of the evidence excerpts returned
by the agent. These checks are useful regression signals but are not a proof
of full factual correctness.

`--judge` adds a second LLM call per answer. The judge returns separate
0-or-1 correctness and groundedness scores. Invalid judge output scores zero.
The same configured provider may answer and judge, so the scores are
subjective and can share model bias. Manually inspect failures before editing
prompts or retrieval. Live evaluation is opt-in because it incurs provider
calls and cost; CI runs only offline checks.

The current QA agent returns evidence excerpts rather than claim-linked
citations. `evidence_precision` and `evidence_recall` therefore measure
whether the returned excerpts match the gold passages; they do not prove
that each answer sentence has a valid citation. Claim-level citation scoring
requires a citation contract in the answer path and an annotated claim set.

## Compare runs

Reports are printed by default and are not stored. To save a content-free
baseline intentionally:

```powershell
python -m evaluation.agent_eval --report offline-baseline.json
python -m evaluation.agent_eval --baseline offline-baseline.json
```

The report command refuses to overwrite an existing file. A comparison
requires the same dataset version and same metrics; any metric drop greater
than 0.05 fails the command. Keep report files out of Git unless reviewed.
Changing the dataset version requires making a new baseline.

## Limits

The fixtures are deliberately small and synthetic. The offline test uses the
lexical index, not the optional embedding build; it does not measure document
parsing, long-context behavior, streaming answers, or real-world answer
quality. Expand the dataset with reviewed synthetic cases for those paths
before treating the scores as a release-quality benchmark.
