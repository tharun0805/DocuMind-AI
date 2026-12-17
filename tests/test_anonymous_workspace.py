"""Anonymous access and isolation for session-only workspaces."""

import os
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest


def run_workspace():
    from app.main import main

    main()


class AnonymousWorkspaceTests(unittest.TestCase):
    def test_public_chat_and_documents_open_without_sign_in(self):
        with patch.dict(os.environ, {"DOCUMIND_PUBLIC_WORKSPACE": "true",
                                         "DOCUMIND_ENABLE_GENERAL_WORKSPACE": "false"}):
            chat = AppTest.from_function(run_workspace, default_timeout=30).run()
            documents = AppTest.from_function(run_workspace, default_timeout=30)
            documents.session_state.workspace = "document"
            documents.run()
        self.assertEqual(len(chat.exception), 0)
        self.assertEqual(chat.chat_input[0].key, "general_chat_input")
        self.assertEqual(len(documents.exception), 0)
        self.assertGreater(len(documents.file_uploader), 0)
        self.assertFalse(any(button.label == "Sign in" for button in chat.button))

    def test_public_chats_are_isolated_between_browser_sessions(self):
        with patch.dict(os.environ, {"DOCUMIND_PUBLIC_WORKSPACE": "true",
                                         "DOCUMIND_ENABLE_GENERAL_WORKSPACE": "false"}), \
             patch("app.general_service.answer", return_value=(
                 "Private answer", {"knowledge": [], "web": [], "provider": "Groq"})):
            first = AppTest.from_function(run_workspace, default_timeout=30).run()
            first.chat_input[0].set_value("Private question").run()
            second = AppTest.from_function(run_workspace, default_timeout=30).run()
        self.assertEqual(len(first.exception), 0)
        self.assertEqual(len(second.exception), 0)
        self.assertEqual(len(first.session_state._workspace_data["conversations"]), 1)
        self.assertEqual(second.session_state._workspace_data["conversations"], {})


if __name__ == "__main__":
    unittest.main()
