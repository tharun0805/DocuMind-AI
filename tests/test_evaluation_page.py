"""Behavioral checks for the local evaluation screen."""

import os
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest


def run_workspace():
    from app import main
    main.main()


REPORT = {
    "schema_version": 1,
    "dataset_version": "synthetic-rag-v1",
    "case_count": 1,
    "metrics": {"intent": 1.0, "route": 1.0, "recall_at_3": 1.0,
                "mrr_at_3": 0.5, "precision_at_3": 0.5},
    "cases": [{"case": "budget", "scores": {"intent": 1.0, "route": 1.0,
                                            "recall_at_3": 1.0, "mrr_at_3": 0.5}}],
}


class EvaluationPageTests(unittest.TestCase):
    def test_local_navigation_runs_and_retains_session_results(self):
        app = AppTest.from_function(run_workspace, default_timeout=30)
        app.session_state.workspace = "general"
        app.session_state.doc_text = "Existing session document"
        with patch.dict(os.environ, {"DOCUMIND_ENABLE_GENERAL_WORKSPACE": "true",
                                     "DOCUMIND_PUBLIC_WORKSPACE": "false",
                                     "DOCUMIND_PUBLIC_GENERAL_CHAT": "false"}):
            app.run()
            app.button(key="workspace_evaluation_general").click().run()
            self.assertEqual(app.session_state.workspace, "evaluation")
            self.assertTrue(any(item.label == "Run evaluation" for item in app.button))
            with patch("app.evaluation_page.evaluate", return_value=REPORT) as evaluator:
                next(item for item in app.button if item.label == "Run evaluation").click().run()
                evaluator.assert_called_once_with(answerer=None, judge=None)
            self.assertEqual(app.session_state.evaluation_report, REPORT)
            next(item for item in app.button
                 if item.label == "Use this run as session baseline").click().run()
            self.assertEqual(app.session_state.evaluation_baseline, REPORT)
            app.button(key="workspace_chat_evaluation").click().run()
        self.assertEqual(app.session_state.workspace, "general")
        self.assertEqual(app.session_state.doc_text, "Existing session document")
        self.assertEqual(app.session_state.evaluation_report, REPORT)
        self.assertEqual(len(app.exception), 0)

    def test_public_mode_hides_page_and_blocks_direct_session_state(self):
        app = AppTest.from_function(run_workspace, default_timeout=30)
        with patch.dict(os.environ, {"DOCUMIND_PUBLIC_WORKSPACE": "true",
                                     "DOCUMIND_PUBLIC_GENERAL_CHAT": "false"}):
            app.run()
            self.assertFalse(any(item.label == "Evaluation" for item in app.button))
            app.session_state.workspace = "evaluation"
            app.run()
        self.assertEqual(app.session_state.workspace, "document")
        self.assertEqual(len(app.exception), 0)

    def test_live_run_needs_configured_provider(self):
        app = AppTest.from_function(run_workspace, default_timeout=30)
        with patch.dict(os.environ, {"DOCUMIND_ENABLE_GENERAL_WORKSPACE": "true",
                                     "DOCUMIND_PUBLIC_WORKSPACE": "false",
                                     "DOCUMIND_PUBLIC_GENERAL_CHAT": "false"}):
            app.run()
            app.button(key="workspace_evaluation_general").click().run()
            app.checkbox(key="evaluation_live").set_value(True).run()
            with patch("app.evaluation_page._provider_available", return_value=False), \
                 patch("app.evaluation_page.evaluate", side_effect=AssertionError("called")) as evaluator:
                next(item for item in app.button if item.label == "Run evaluation").click().run()
                evaluator.assert_not_called()
        self.assertEqual(len(app.exception), 0)


if __name__ == "__main__":
    unittest.main()
