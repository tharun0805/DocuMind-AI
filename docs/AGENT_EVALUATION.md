# Agent evaluation

Run the synthetic, offline evaluation locally:

```powershell
python -m evaluation.agent_eval
```

This checks intent classification, routing, and in-memory document retrieval. It
uses invented documents in `evaluation/agent_eval.py`, makes no provider calls,
prints only case IDs and pass/fail checks, and exits nonzero if a check fails.
CI runs this offline suite through `unittest`.

To include generated-answer checks, explicitly run:

```powershell
python -m evaluation.agent_eval --live
```

Live mode sends only the included synthetic questions and excerpts to the
configured Groq or Google provider. It checks required answer phrases and
abstention wording, not every factual claim or citation. Review failed answers
manually before changing RAG prompts or retrieval. Never put user documents,
chat history, API keys, or private Skills in the fixtures.
