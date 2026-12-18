import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agents.intent_agent import classify_intent
from retrieval.document_index import DocumentIndex
from evaluation.agent_eval import (
    CASES, _answer_passes, _evidence_scores, _live_judge, _retrieval_scores,
    compare_to_baseline, evaluate, load_dataset,
)


class AgentEvaluationTests(unittest.TestCase):
    def test_summary_is_not_misclassified_as_sum(self):
        self.assertEqual(classify_intent("Summarize the Atlas project budget and owner."), "summary")
        self.assertEqual(classify_intent("Sum the units in this table."), "computational")

    def test_question_punctuation_does_not_hide_retrieval_terms(self):
        budget = next(case for case in CASES if case.id == "budget")
        index = DocumentIndex(list(budget.chunks), enable_vector=False)
        self.assertEqual(index.search("What is the Atlas project budget?", k=1),
                         [budget.chunks[0]])

    def test_offline_suite_uses_real_routing_and_retrieval_without_provider(self):
        with patch("utils.llm_provider.invoke_with_fallback", side_effect=AssertionError("provider called")):
            report = evaluate()
        self.assertEqual(report["case_count"], len(CASES))
        self.assertEqual(report["metrics"]["intent"], 1)
        self.assertEqual(report["metrics"]["route"], 1)
        self.assertEqual(report["metrics"]["hit_at_3"], 1)
        self.assertEqual(report["metrics"]["recall_at_3"], 1)
        self.assertIn("mrr_at_3", report["metrics"])
        self.assertNotIn("answer", report["metrics"])

    def test_retrieval_metrics_reward_rank_and_penalize_distractors(self):
        scores = _retrieval_scores([2, 0, 3], [0, 1])
        self.assertEqual(scores["hit_at_3"], 1)
        self.assertEqual(scores["recall_at_3"], 0.5)
        self.assertEqual(scores["mrr_at_3"], 0.5)
        self.assertAlmostEqual(scores["precision_at_3"], 1 / 3)

    def test_evidence_metrics_require_gold_passages(self):
        scores = _evidence_scores(["distractor", "gold"], ["gold", "distractor"], [0])
        self.assertEqual(scores, {"evidence_precision": 0.5, "evidence_recall": 1})

    def test_answer_checks_require_all_facts_and_abstention(self):
        summary = next(case for case in CASES if case.id == "summary-two-facts")
        missing = next(case for case in CASES if case.id == "missing-fact")
        self.assertTrue(_answer_passes(summary, "Mira owns it; the budget is 42000 credits."))
        self.assertFalse(_answer_passes(summary, "Mira owns it."))
        self.assertFalse(_answer_passes(summary, "Mira owns it; budget 42000 credits; Vale helps."))
        self.assertTrue(_answer_passes(missing, "The launch date is not specified."))
        self.assertFalse(_answer_passes(missing, "The launch date is tomorrow."))

    def test_content_free_report_even_with_live_answer_and_judge(self):
        def answerer(question, context):
            if "launch date" in question:
                return {"answer": "The launch date is not specified.", "evidence": []}
            if "Summarize" in question:
                answer = "Mira owns the Atlas project; budget is 42000 credits."
            elif "budget" in question:
                answer = "The budget is 42000 credits."
            elif "owns" in question:
                answer = "Mira owns it."
            else:
                answer = "14 days."
            return {"answer": answer, "evidence": context.split("\n\n---\n\n")}

        report = evaluate(answerer=answerer, judge=lambda *_: {"correctness": 1, "groundedness": 1})
        self.assertEqual(report["metrics"]["answer"], 1)
        self.assertEqual(report["metrics"]["abstention"], 1)
        self.assertEqual(report["metrics"]["judge_groundedness"], 1)
        serialized = json.dumps(report)
        self.assertNotIn("fictional project record", serialized)
        self.assertNotIn("The budget is 42000", serialized)
        self.assertNotIn("The launch date is not specified", serialized)

    def test_provider_failure_is_scored_without_leaking_error(self):
        report = evaluate(answerer=lambda *_: (_ for _ in ()).throw(ValueError("private prompt")))
        self.assertEqual(report["metrics"]["answer"], 0)
        self.assertNotIn("private prompt", json.dumps(report))

    def test_judge_is_strict_and_bad_output_fails_closed(self):
        with patch("utils.llm_provider.invoke_with_fallback", return_value='{"correctness":1,"groundedness":0}'):
            self.assertEqual(_live_judge("q", "c", "a"), {"correctness": 1, "groundedness": 0})
        with patch("utils.llm_provider.invoke_with_fallback", return_value="not json"):
            self.assertEqual(_live_judge("q", "c", "a"), {"correctness": 0, "groundedness": 0})

    def test_baseline_detects_real_regressions_and_rejects_other_versions(self):
        report = evaluate()
        baseline = json.loads(json.dumps(report))
        self.assertEqual(compare_to_baseline(report, baseline), [])
        baseline["metrics"]["mrr_at_3"] = 1
        if report["metrics"]["mrr_at_3"] < 0.95:
            self.assertIn("mrr_at_3", compare_to_baseline(report, baseline))
        baseline["dataset_version"] = "different"
        with self.assertRaises(ValueError):
            compare_to_baseline(report, baseline)

    def test_dataset_rejects_invalid_gold_indices(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "bad.json"
            path.write_text(json.dumps({"schema_version": 1, "dataset_version": "test",
                                        "cases": [{"id": "bad", "question": "q", "chunks": ["a"],
                                                   "file_name": "x.txt", "expected_intent": "factual",
                                                   "expected_route": "retrieval", "relevant": [4],
                                                   "answer_phrases": ["a"]}]}), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_dataset(path)


if __name__ == "__main__":
    unittest.main()
