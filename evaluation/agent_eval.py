"""Deterministic agent and RAG checks using synthetic documents only.

The default command makes no provider calls. --live sends only the synthetic
fixtures below to the configured provider to score generated answers as well.
"""

import argparse
import json
import re
from dataclasses import dataclass

from agents.intent_agent import classify_intent
from agents.planner_agent import plan_route
from retrieval.document_index import DocumentIndex


@dataclass(frozen=True)
class Case:
    id: str
    question: str
    chunks: tuple[str, ...]
    file_name: str
    expected_intent: str
    expected_route: str
    evidence_phrase: str = ""
    answer_phrase: str = ""
    should_abstain: bool = False


# Invented facts only. Never add real uploads, conversations, or secrets here.
CASES = (
    Case("budget", "What is the Atlas project budget?",
         ("The fictional Atlas project budget is 42000 credits.",
          "The fictional Atlas project owner is Mira."),
         "atlas.txt", "factual", "retrieval", "budget is 42000 credits", "42000"),
    Case("owner", "Who owns the Atlas project?",
         ("The fictional Atlas project budget is 42000 credits.",
          "The fictional Atlas project owner is Mira."),
         "atlas.txt", "factual", "retrieval", "owner is Mira", "Mira"),
    Case("spreadsheet-route", "Calculate the total units in this table.",
         ("item,units\nA,2\nB,3",), "units.csv", "computational", "dataframe"),
    Case("missing-fact", "What is the Atlas launch date?",
         ("The fictional Atlas project budget is 42000 credits.",),
         "atlas.txt", "factual", "retrieval", should_abstain=True),
)


def _normalized(value: str) -> str:
    return re.sub(r"\s+", " ", value.casefold()).strip()


def _answer_passes(case: Case, answer: str) -> bool:
    if case.should_abstain:
        return bool(re.search(
            r"\b(?:not (?:specified|stated|provided|available|mentioned)|"
            r"no (?:launch date|date|information)|cannot determine|don't know|do not know)\b",
            answer, re.IGNORECASE,
        ))
    return _normalized(case.answer_phrase) in _normalized(answer)


def evaluate(cases=CASES, answerer=None):
    """Return content-free per-case scores; answerer is opt-in for live QA."""
    results = []
    for case in cases:
        intent = classify_intent(case.question)
        route = plan_route(intent, case.file_name)
        checks = {"intent": intent == case.expected_intent,
                  "route": route == case.expected_route}
        context = ""
        if case.expected_route == "retrieval":
            index = DocumentIndex(list(case.chunks), enable_vector=False)
            chunks = index.search(case.question, k=3)
            context = "\n\n---\n\n".join(chunks)
            if case.evidence_phrase:
                checks["retrieval"] = any(
                    _normalized(case.evidence_phrase) in _normalized(chunk) for chunk in chunks
                )
        if answerer is not None and case.expected_route == "retrieval":
            try:
                answer = answerer(case.question, context)
                checks["answer"] = _answer_passes(case, str(answer))
            except Exception:
                checks["answer"] = False
        results.append({"case": case.id, "checks": checks, "passed": all(checks.values())})
    total = sum(len(row["checks"]) for row in results)
    passed = sum(sum(row["checks"].values()) for row in results)
    return {"passed": passed, "total": total, "rate": round(passed / total, 3) if total else 0,
            "cases": results}


def _live_answer(question, context):
    from agents.qa_agent import generate_answer

    return generate_answer(question, context)["answer"]


def main():
    parser = argparse.ArgumentParser(description="Evaluate DocuMind agents with synthetic fixtures")
    parser.add_argument("--live", action="store_true",
                        help="Also call the configured LLM with synthetic fixtures")
    args = parser.parse_args()
    report = evaluate(answerer=_live_answer if args.live else None)
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] == report["total"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
