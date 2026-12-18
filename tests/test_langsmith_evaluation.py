"""Cloud boundary tests: no real API calls or personal data."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from evaluation.langsmith_cases import CASES, DATASET_NAME, examples
from evaluation.langsmith_eval import (
    _verify_existing_dataset, answer_facts, ensure_dataset, intent_accuracy, predict,
    retrieval_hit_at_3, retrieval_mrr_at_3, retrieval_recall_at_3,
    route_accuracy, run_experiment,
)


class LangSmithEvaluationTests(unittest.TestCase):
    def test_dataset_contains_only_reviewed_synthetic_cases(self):
        rows = examples()
        self.assertEqual(len(rows), len(CASES))
        self.assertEqual(len({row["inputs"]["case_id"] for row in rows}), len(rows))
        self.assertTrue(all(row["metadata"]["data_class"] == "synthetic" for row in rows))
        self.assertNotIn("chat_history", str(rows))
        self.assertNotIn("file_bytes", str(rows))

    def test_existing_cloud_dataset_must_match_before_evaluation(self):
        rows = examples()
        client = Mock()
        client.has_dataset.return_value = True
        client.list_examples.return_value = [SimpleNamespace(
            inputs=row["inputs"], outputs=row["reference_outputs"]) for row in rows]
        _verify_existing_dataset(client)
        altered = [SimpleNamespace(inputs=row["inputs"], outputs=row["reference_outputs"])
                   for row in rows]
        altered[0] = SimpleNamespace(inputs={"case_id": rows[0]["inputs"]["case_id"],
                                             "question": "Private user question"},
                                     outputs=rows[0]["reference_outputs"])
        client.list_examples.return_value = altered
        with self.assertRaises(ValueError):
            ensure_dataset(client)
        client.create_examples.assert_not_called()

    def test_retrieval_experiment_uploads_only_fixed_dataset(self):
        client = Mock()
        client.has_dataset.return_value = False
        result = SimpleNamespace(url="https://smith.langchain.com/experiment/example",
                                 wait=Mock())
        evaluator = Mock(return_value=result)
        with patch.dict(os.environ, {"LANGSMITH_API_KEY": "test-key", "GROQ_API_KEY": "",
                                     "GOOGLE_API_KEY": "",
                                     "LANGSMITH_ENDPOINT": "https://api.smith.langchain.com"}):
            url = run_experiment("retrieval", client=client, evaluator=evaluator)
        self.assertEqual(url, result.url)
        client.create_dataset.assert_called_once()
        self.assertEqual(client.create_examples.call_args.kwargs["dataset_name"], DATASET_NAME)
        self.assertEqual(client.create_examples.call_args.kwargs["examples"], examples())
        self.assertEqual(evaluator.call_args.kwargs["data"], DATASET_NAME)
        self.assertEqual(evaluator.call_args.kwargs["max_concurrency"], 0)
        self.assertEqual(len(evaluator.call_args.kwargs["evaluators"]), 5)
        result.wait.assert_called_once()

    def test_rag_mode_needs_provider_but_retrieval_mode_does_not(self):
        with patch.dict(os.environ, {"LANGSMITH_API_KEY": "test-key", "GROQ_API_KEY": "",
                                     "GOOGLE_API_KEY": "",
                                     "LANGSMITH_ENDPOINT": "https://api.smith.langchain.com"}):
            with self.assertRaisesRegex(ValueError, "Groq or Google"):
                run_experiment("rag", client=Mock(), evaluator=Mock())
        with patch.dict(os.environ, {"LANGSMITH_API_KEY": "", "GROQ_API_KEY": ""}):
            with self.assertRaisesRegex(ValueError, "LANGSMITH_API_KEY"):
                run_experiment("retrieval", client=Mock(), evaluator=Mock())
        with patch.dict(os.environ, {"LANGSMITH_API_KEY": "test-key",
                                     "LANGSMITH_ENDPOINT": "https://example.invalid"}):
            with self.assertRaisesRegex(ValueError, "official LangSmith Cloud endpoint"):
                run_experiment("retrieval", client=Mock(), evaluator=Mock())

    def test_target_and_code_evaluators_use_real_rag_components(self):
        row = examples()[0]
        outputs = predict(row["inputs"], mode="retrieval")
        self.assertEqual(outputs["route"], "retrieval")
        self.assertEqual(intent_accuracy(row["inputs"], outputs,
                                         row["reference_outputs"])["score"], 1)
        self.assertEqual(route_accuracy(row["inputs"], outputs,
                                        row["reference_outputs"])["score"], 1)
        self.assertEqual(retrieval_recall_at_3(row["inputs"], outputs,
                                                row["reference_outputs"])["score"], 1)
        self.assertEqual(retrieval_hit_at_3(row["inputs"], outputs,
                                             row["reference_outputs"])["score"], 1)
        self.assertGreater(retrieval_mrr_at_3(row["inputs"], outputs,
                                               row["reference_outputs"])["score"], 0)
        with patch("agents.qa_agent.generate_answer", return_value={"answer": "42000 credits"}) as qa:
            answer = predict(row["inputs"], mode="rag")
            qa.assert_called_once()
        self.assertEqual(answer_facts(row["inputs"], answer,
                                      row["reference_outputs"])["score"], 1)
        answer["answer"] = "9000 credits"
        self.assertEqual(answer_facts(row["inputs"], answer,
                                      row["reference_outputs"])["score"], 0)

    def test_synthetic_intents_do_not_confuse_summarize_with_sum(self):
        from agents.intent_agent import classify_intent

        for row in examples():
            with self.subTest(case_id=row["inputs"]["case_id"]):
                self.assertEqual(classify_intent(row["inputs"]["question"]),
                                 row["reference_outputs"]["expected_intent"])
        self.assertEqual(classify_intent("What is the sum of the two budgets?"),
                         "computational")

    def test_answer_facts_accepts_number_formatting_and_scoped_contrasts(self):
        rows = {row["inputs"]["case_id"]: row for row in examples()}
        budget = rows["atlas-budget"]
        for amount in ("42,000", "42 000", "42\u202f000"):
            with self.subTest(amount=amount):
                self.assertEqual(answer_facts(budget["inputs"],
                                              {"answer": f"Atlas budget: **{amount}** credits."},
                                              budget["reference_outputs"])["score"], 1)

        vega = rows["vega-retention"]
        answer = ("Vega logs are retained for **14 days**. "
                  "Orion logs are retained for 30 days; that rule does not apply to Vega.")
        self.assertEqual(answer_facts(vega["inputs"], {"answer": answer},
                                      vega["reference_outputs"])["score"], 1)
        self.assertEqual(answer_facts(vega["inputs"],
                                      {"answer": "Vega logs are retained for **30 days**."},
                                      vega["reference_outputs"])["score"], 0)


if __name__ == "__main__":
    unittest.main()
