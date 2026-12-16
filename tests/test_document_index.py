import unittest
from unittest.mock import patch

from agents.retriever_agent import retrieve_context
from retrieval.document_index import DocumentIndex


class DocumentIndexIsolationTests(unittest.TestCase):
    def test_search_only_returns_chunks_owned_by_the_index(self):
        first = DocumentIndex(["alpha confidential budget details " * 3], enable_vector=False)
        second = DocumentIndex(["beta confidential roadmap details " * 3], enable_vector=False)

        self.assertIn("alpha", retrieve_context("confidential", document_index=first))
        self.assertNotIn("beta", retrieve_context("confidential", document_index=first))
        self.assertIn("beta", retrieve_context("confidential", document_index=second))
        self.assertNotIn("alpha", retrieve_context("confidential", document_index=second))

    def test_no_index_returns_no_other_sessions_content(self):
        DocumentIndex(["private information " * 4], enable_vector=False)
        self.assertEqual(retrieve_context("private", document_index=None), "")

    def test_workflow_passes_the_active_index_to_retrieval(self):
        from graph.workflow import run_workflow

        first = DocumentIndex(["alpha confidential budget details " * 3], enable_vector=False)
        second = DocumentIndex(["beta confidential roadmap details " * 3], enable_vector=False)

        def echo_context(question, context, **kwargs):
            return {"answer": context, "evidence": []}

        with patch("agents.qa_agent.generate_answer", side_effect=echo_context):
            first_answer = run_workflow("confidential", document_index=first)["answer"]
            second_answer = run_workflow("confidential", document_index=second)["answer"]

        self.assertIn("alpha", first_answer)
        self.assertNotIn("beta", first_answer)
        self.assertIn("beta", second_answer)
        self.assertNotIn("alpha", second_answer)

    def test_workflow_passes_selected_skill_to_document_answer(self):
        from graph.workflow import run_workflow

        skill = {"id": "evidence-summary", "instructions": "State the key findings."}
        index = DocumentIndex(["The report identifies three findings."], enable_vector=False)
        with patch("agents.qa_agent.generate_answer", return_value={"answer": "Three findings.", "evidence": []}) as answer:
            run_workflow("What does the report say?", document_index=index, skill=skill)
        self.assertEqual(answer.call_args.kwargs["skill"], skill)


if __name__ == "__main__":
    unittest.main()
