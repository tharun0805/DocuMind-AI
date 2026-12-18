import unittest
from unittest.mock import patch

from evaluation.agent_eval import CASES, _answer_passes, evaluate


class AgentEvaluationTests(unittest.TestCase):
    def test_offline_suite_checks_real_routing_and_in_memory_retrieval(self):
        with patch("utils.llm_provider.invoke_with_fallback", side_effect=AssertionError("provider called")):
            report = evaluate()
        self.assertEqual(report["passed"], report["total"], report)
        self.assertTrue(any("retrieval" in row["checks"] for row in report["cases"]))
        self.assertTrue(any(row["case"] == "spreadsheet-route" for row in report["cases"]))

    def test_answer_scoring_detects_supported_fact_and_abstention(self):
        budget = next(case for case in CASES if case.id == "budget")
        missing = next(case for case in CASES if case.id == "missing-fact")
        self.assertTrue(_answer_passes(budget, "The budget is 42000 credits."))
        self.assertFalse(_answer_passes(budget, "The budget is unknown."))
        self.assertTrue(_answer_passes(missing, "The launch date is not specified."))
        self.assertFalse(_answer_passes(missing, "The launch date is tomorrow."))

    def test_report_never_contains_synthetic_document_or_answer_text(self):
        def answerer(question, context):
            return "42000" if "budget" in question else "Mira" if "owns" in question else "Not specified."

        report = evaluate(answerer=answerer)
        self.assertEqual(report["passed"], report["total"], report)
        self.assertNotIn("fictional Atlas", str(report))
        self.assertNotIn("Not specified.", str(report))

    def test_failed_agent_check_exits_as_failure_in_report(self):
        report = evaluate(answerer=lambda question, context: "42")
        self.assertLess(report["passed"], report["total"])
        self.assertTrue(any(not row["passed"] for row in report["cases"]))


if __name__ == "__main__":
    unittest.main()
