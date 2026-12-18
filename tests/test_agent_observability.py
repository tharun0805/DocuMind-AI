import unittest
from unittest.mock import Mock, patch

from app.agent_observability import MAX_EVENTS, MAX_TRACES, TraceStore, store_for
from app.general_service import answer
from retrieval.document_index import DocumentIndex


class AgentObservabilityTests(unittest.TestCase):
    def test_traces_are_bounded_and_session_owned(self):
        first, second = {}, {}
        store = store_for(first)
        for _ in range(MAX_TRACES + 5):
            trace = store.begin("documents")
            for _ in range(MAX_EVENTS + 5):
                trace.record("retrieval", 1.25, count=2)
            trace.finish()
        self.assertEqual(len(store.recent()), MAX_TRACES)
        self.assertEqual(len(store.recent()[-1]["events"]), MAX_EVENTS)
        self.assertEqual(store_for(second).recent(), [])

    def test_trace_accepts_only_content_free_fields(self):
        trace = TraceStore().begin("chat")
        with self.assertRaises(ValueError):
            trace.record("My private question", 2)
        with self.assertRaises(ValueError):
            trace.record("provider", 2, provider="secret key")
        with self.assertRaises(ValueError):
            trace.record("provider", float("nan"))
        trace.record("retrieval", 2, count=1)
        trace.finish("ok")
        self.assertEqual(set(trace.summary()), {"id", "mode", "status", "duration_ms", "events"})
        self.assertNotIn("private", str(trace.summary()))

    def test_general_chat_records_retrieval_and_provider_without_content(self):
        trace = TraceStore().begin("chat")
        source = {"id": "synthetic", "name": "Synthetic", "content": "Invented Atlas budget is 42000 credits."}
        with patch("app.general_service._call_provider", return_value="The budget is 42000 [K1]."):
            response, citations = answer("What is the Atlas budget?", [], [source], [],
                                         provider="Groq", trace=trace)
        trace.finish()
        self.assertIn("42000", response)
        self.assertEqual(len(citations["knowledge"]), 1)
        self.assertEqual([event["stage"] for event in trace.summary()["events"]],
                         ["retrieval", "provider"])
        self.assertNotIn("42000", str(trace.summary()))

    def test_workflow_records_success_and_failure(self):
        from graph.workflow import run_workflow

        index = DocumentIndex(["Invented Atlas budget is 42000 credits."], enable_vector=False)
        success = TraceStore().begin("documents")
        with patch("agents.qa_agent.generate_answer", return_value={"answer": "42000", "evidence": []}):
            run_workflow("What is the Atlas budget?", document_index=index, trace=success)
        self.assertEqual(success.summary()["events"][-1]["outcome"], "ok")
        failure = TraceStore().begin("documents")
        with patch("graph.workflow._get_app", return_value=Mock(invoke=Mock(side_effect=RuntimeError("private details")))):
            run_workflow("What is the Atlas budget?", document_index=index, trace=failure)
        self.assertEqual(failure.summary()["events"][-1]["outcome"], "error")
        self.assertNotIn("private details", str(failure.summary()))

    def test_error_handler_does_not_log_exception_contents(self):
        from utils.error_handler import handle_error

        with patch("utils.error_handler.logger") as logger:
            handle_error(RuntimeError("private document contents"), context="retrieval")
        self.assertNotIn("private document contents", str(logger.mock_calls))


if __name__ == "__main__":
    unittest.main()
