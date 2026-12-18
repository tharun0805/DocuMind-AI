"""Opt-in LangSmith Cloud experiments using synthetic DocuMind RAG cases."""

import argparse
import os
import re
import sys
import unicodedata

from dotenv import load_dotenv

from evaluation.langsmith_cases import DATASET_NAME, DATASET_VERSION, examples

ALLOWED_ENDPOINTS = {"https://api.smith.langchain.com", "https://eu.api.smith.langchain.com"}


def _has_provider_key():
    return any(key and not key.startswith("your_") for key in
               (os.getenv("GROQ_API_KEY", ""), os.getenv("GOOGLE_API_KEY", "")))


def _verify_existing_dataset(client):
    """Refuse modified cloud datasets rather than processing unknown examples."""
    expected = {row["inputs"]["case_id"]: row for row in examples()}
    actual = list(client.list_examples(dataset_name=DATASET_NAME))
    if len(actual) != len(expected):
        raise ValueError("The existing LangSmith dataset differs from the reviewed synthetic cases")
    seen = set()
    for row in actual:
        case_id = row.inputs.get("case_id")
        reference = getattr(row, "outputs", None)
        if (case_id not in expected or case_id in seen
                or row.inputs != expected[case_id]["inputs"]
                or reference != expected[case_id]["reference_outputs"]):
            raise ValueError("The existing LangSmith dataset differs from the reviewed synthetic cases")
        seen.add(case_id)


def ensure_dataset(client):
    """Create the reviewed dataset once; never overwrite user-managed examples."""
    if client.has_dataset(dataset_name=DATASET_NAME):
        _verify_existing_dataset(client)
        return
    client.create_dataset(DATASET_NAME, description=(
        "DocuMind RAG evaluation fixtures. Fictional text only; no user uploads or chats."))
    client.create_examples(dataset_name=DATASET_NAME, examples=examples())


def predict(inputs, *, mode):
    """Call the application's routing, retrieval, and optional document QA path."""
    from agents.intent_agent import classify_intent
    from agents.planner_agent import plan_route
    from retrieval.document_index import DocumentIndex

    question = inputs["question"]
    intent = classify_intent(question)
    route = plan_route(intent, inputs["file_name"])
    chunks = (DocumentIndex(inputs["chunks"], enable_vector=False).search(question, k=3)
              if route == "retrieval" else [])
    answer = ""
    if mode == "rag" and route == "retrieval":
        from agents.qa_agent import generate_answer
        answer = generate_answer(question, "\n\n---\n\n".join(chunks))["answer"]
    return {"intent": intent, "route": route, "retrieved_chunks": chunks, "answer": answer}


def route_accuracy(inputs, outputs, reference_outputs):
    return {"key": "route_accuracy", "score": int(
        outputs.get("route") == reference_outputs["expected_route"])}


def intent_accuracy(inputs, outputs, reference_outputs):
    return {"key": "intent_accuracy", "score": int(
        outputs.get("intent") == reference_outputs["expected_intent"])}


def retrieval_recall_at_3(inputs, outputs, reference_outputs):
    gold = set(reference_outputs["relevant_chunks"])
    if not gold:
        return {"key": "retrieval_recall_at_3", "score": None}
    found = set(outputs.get("retrieved_chunks", [])[:3])
    return {"key": "retrieval_recall_at_3", "score": len(gold & found) / len(gold)}


def retrieval_hit_at_3(inputs, outputs, reference_outputs):
    gold = set(reference_outputs["relevant_chunks"])
    if not gold:
        return {"key": "retrieval_hit_at_3", "score": None}
    return {"key": "retrieval_hit_at_3", "score": int(
        any(chunk in gold for chunk in outputs.get("retrieved_chunks", [])[:3]))}


def retrieval_mrr_at_3(inputs, outputs, reference_outputs):
    gold = set(reference_outputs["relevant_chunks"])
    if not gold:
        return {"key": "retrieval_mrr_at_3", "score": None}
    score = next((1 / rank for rank, chunk in enumerate(
        outputs.get("retrieved_chunks", [])[:3], start=1) if chunk in gold), 0.0)
    return {"key": "retrieval_mrr_at_3", "score": score}


def _normalize_fact_text(value):
    """Ignore formatting differences without changing the asserted facts."""
    normalized = unicodedata.normalize("NFKC", str(value)).casefold()
    normalized = re.sub(r"(?<=\d)[,\s](?=\d{3}\b)", "", normalized)
    normalized = re.sub(r"[*_`]", "", normalized)
    return re.sub(r"\s+", " ", normalized)


def answer_facts(inputs, outputs, reference_outputs):
    answer = _normalize_fact_text(outputs.get("answer", ""))
    required = reference_outputs["required_phrases"]
    forbidden = reference_outputs["forbidden_phrases"]
    if reference_outputs["should_abstain"]:
        passed = bool(re.search(
            r"\b(?:not (?:specified|stated|provided|mentioned)|"
            r"no (?:launch date|date|information)|cannot determine|"
            r"do not know|don't know|insufficient (?:evidence|information))\b", answer))
    else:
        passed = all(_normalize_fact_text(phrase) in answer for phrase in required)
    passed = passed and not any(_normalize_fact_text(phrase) in answer for phrase in forbidden)
    return {"key": "answer_facts", "score": int(passed)}


def run_experiment(mode="retrieval", *, client=None, evaluator=None):
    """Create a cloud experiment only when explicitly invoked by the user."""
    if mode not in {"retrieval", "rag"}:
        raise ValueError("Unsupported evaluation mode")
    load_dotenv()
    key = os.getenv("LANGSMITH_API_KEY", "").strip()
    if not key or key.startswith("your_"):
        raise ValueError("Set LANGSMITH_API_KEY in the local .env file first")
    endpoint = os.getenv("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com").rstrip("/")
    if endpoint not in ALLOWED_ENDPOINTS:
        raise ValueError("LANGSMITH_ENDPOINT must be an official LangSmith Cloud endpoint")
    if mode == "rag" and not _has_provider_key():
        raise ValueError("RAG evaluation also needs a configured Groq or Google API key")

    if client is None or evaluator is None:
        from langsmith import Client, evaluate
        client = client or Client(api_key=key, api_url=endpoint)
        evaluator = evaluator or evaluate
    ensure_dataset(client)
    checks = [intent_accuracy, route_accuracy, retrieval_hit_at_3,
              retrieval_recall_at_3, retrieval_mrr_at_3]
    if mode == "rag":
        checks.append(answer_facts)
    result = evaluator(
        lambda inputs: predict(inputs, mode=mode),
        data=DATASET_NAME,
        evaluators=checks,
        experiment_prefix=f"documind-{mode}-{DATASET_VERSION}",
        metadata={"dataset_version": DATASET_VERSION, "mode": mode,
                  "data_class": "synthetic"},
        max_concurrency=0,
        blocking=True,
        client=client,
    )
    result.wait()
    return result.url


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run a synthetic DocuMind experiment in LangSmith Cloud")
    parser.add_argument("--mode", choices=("retrieval", "rag"), default="retrieval")
    args = parser.parse_args(argv)
    try:
        url = run_experiment(args.mode)
    except Exception as exc:
        # Provider and API exceptions can contain private configuration.
        print(f"LangSmith experiment could not complete ({type(exc).__name__}).", file=sys.stderr)
        return 1
    print(url or "Experiment complete. Open the LangSmith Datasets page to view results.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
