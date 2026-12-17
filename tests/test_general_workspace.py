import tempfile
import unittest
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from app import general_service
from app.session_workspace import SessionWorkspace
from streamlit.testing.v1 import AppTest


class GeneralWorkspaceTests(unittest.TestCase):
    def test_general_chat_screen_opens_without_document(self):
        def run_app():
            from app import main as app_main
            app_main.main()

        with patch.dict("os.environ", {"DOCUMIND_ENABLE_GENERAL_WORKSPACE": "true"}):
            app = AppTest.from_function(run_app, default_timeout=30).run()
            self.assertEqual(len(app.exception), 0)
            self.assertEqual(app.chat_input[0].key, "general_chat_input")
            self.assertTrue(any("How can I help?" in item.value for item in app.markdown))

    def test_skills_screen_is_available_from_general_chat(self):
        def run_app():
            from app import main as app_main
            app_main.main()

        with tempfile.TemporaryDirectory() as temp, patch.dict("os.environ", {"DOCUMIND_ENABLE_GENERAL_WORKSPACE": "true", "DOCUMIND_DATA_DIR": temp}):
            app = AppTest.from_function(run_app, default_timeout=30).run()
            next(item for item in app.button if item.label == "Skills").click().run()
            self.assertEqual(len(app.exception), 0)
            self.assertEqual(app.session_state.general_page, "skills")
            self.assertTrue(any(item.label == "Import a SKILL.md file" for item in app.get("file_uploader")))

    def test_conversation_persistence_and_search(self):
        state = {}
        store = SessionWorkspace(state)
        chat_id = store.create_conversation()
        store.add_message(chat_id, "user", "How does encryption work?")
        store.add_message(chat_id, "assistant", "It protects data.")
        self.assertEqual(len(SessionWorkspace(state).get_messages(chat_id)), 2)
        self.assertEqual(store.list_conversations("encryption")[0]["id"], chat_id)
        store.delete_conversation(chat_id)
        self.assertEqual(store.get_messages(chat_id), [])

    def test_clear_and_retention_leave_sources_and_notes(self):
        store = SessionWorkspace({})
        store.create_conversation()
        store.add_source("source.txt", "Useful source")
        store.add_note("Keep this note")
        self.assertEqual(store.clear_conversations(), 1)
        self.assertEqual(store.list_conversations(), [])
        self.assertEqual(len(store.list_items("sources")), 1)
        self.assertEqual(len(store.list_items("notes")), 1)

    def test_session_text_budget_is_shared_and_released_on_delete(self):
        store = SessionWorkspace({})
        first = store.create_conversation()
        second = store.create_conversation()
        with patch("app.session_workspace.MAX_SESSION_MESSAGE_CHARS", 12):
            store.add_message(first, "user", "first")
            with self.assertRaisesRegex(ValueError, "Session chat size limit"):
                store.add_message(second, "user", "second")
            store.delete_conversation(first)
            store.add_message(second, "user", "second")
            store.clear_conversations()
            self.assertEqual(store.data["message_chars"], 0)
        with patch("app.session_workspace.MAX_SESSION_SOURCE_CHARS", 10):
            first_source = store.add_source("first.txt", "123456")
            with self.assertRaisesRegex(ValueError, "Session knowledge size limit"):
                store.add_source("second.txt", "78901")
            store.delete_item("sources", first_source)
            store.add_source("second.txt", "78901")
            self.assertEqual(store.data["source_chars"], 5)

    def test_session_only_chat_does_not_write_messages(self):
        def run_app():
            from app import main as app_main
            app_main.main()

        with tempfile.TemporaryDirectory() as temp, patch.dict("os.environ", {"DOCUMIND_ENABLE_GENERAL_WORKSPACE": "true", "DOCUMIND_DATA_DIR": temp}), patch("app.general_service.answer", return_value=("Hello", {"knowledge": [], "web": [], "provider": "Groq"})):
            app = AppTest.from_function(run_app, default_timeout=30).run()
            app.chat_input[0].set_value("Hi").run()
            self.assertEqual(len(app.exception), 0)
            conversations = app.session_state._workspace_data["conversations"]
            self.assertEqual(len(conversations), 1)
            identifier = next(iter(conversations))
            self.assertEqual(len(app.session_state._workspace_data["messages"][identifier]), 2)
            self.assertFalse((Path(temp) / "workspace.sqlite3").exists())

    def test_general_workspace_is_disabled_without_local_opt_in(self):
        def run_app():
            from app import main as app_main
            app_main.main()

        with patch.dict("os.environ", {"DOCUMIND_ENABLE_GENERAL_WORKSPACE": "false"}):
            app = AppTest.from_function(run_app, default_timeout=30).run()
            self.assertEqual(len(app.exception), 0)
            self.assertFalse(any(widget.key == "general_chat_input" for widget in app.chat_input))

    def test_retrieval_preserves_source_identity(self):
        passages = general_service.retrieve("encryption keys", [
            {"id": "source-a", "name": "security.txt", "content": "Encryption keys protect private records."},
            {"id": "source-b", "name": "other.txt", "content": "Office lunch is at noon."},
        ])
        self.assertEqual(len(passages), 1)
        self.assertEqual(passages[0]["id"], "source-a")

    def test_web_search_needs_no_key_and_returns_https_results(self):
        class FakeDDGS:
            def __init__(self, **_kwargs):
                pass

            def text(self, query, max_results):
                return [{"title": "Example", "href": "https://example.com", "body": "A result"},
                        {"title": "Unsafe", "href": "http://example.com", "body": "Not secure"}]

        with patch.dict(sys.modules, {"ddgs": SimpleNamespace(DDGS=FakeDDGS)}):
            self.assertEqual(general_service.web_search("example"), [
                {"title": "Example", "url": "https://example.com", "snippet": "A result"}
            ])

    def test_general_prompt_uses_user_provided_facts_without_claiming_verification(self):
        question = "Summarize this: Project Atlas launches in June 2030."
        with patch("app.general_service._call_provider", return_value="Project Atlas launches in June 2030.") as provider:
            answer, _ = general_service.answer(question, [], [], [], provider="Groq")
        self.assertEqual(answer, "Project Atlas launches in June 2030.")
        prompt = provider.call_args.args[0]
        self.assertIn("use them directly", prompt)
        self.assertIn("Never imply you independently verified user-provided facts", prompt)
        self.assertIn(question, prompt)

    def test_auto_provider_retries_refusal_with_user_provided_facts(self):
        question = "Describe Atlas in two bullets. It is a synthetic project with a June 2030 launch."
        responses = ["I don't have any reliable information about Atlas.",
                     "- Atlas is a synthetic project.\n- Its launch is in June 2030."]
        with patch("app.general_service._call_provider", side_effect=responses) as provider:
            answer, metadata = general_service.answer(question, [], [], [], provider="Auto")
        self.assertIn("June 2030", answer)
        self.assertEqual(metadata["provider"], "Gemini")
        self.assertEqual([call.args[1] for call in provider.call_args_list], ["Groq", "Gemini"])

    def test_unknown_fact_refusal_is_not_retried(self):
        with patch("app.general_service._call_provider", return_value="I don't have any reliable information.") as provider:
            answer, _ = general_service.answer("What is the Atlas launch date?", [], [], [], provider="Auto")
        self.assertIn("don't have", answer)
        provider.assert_called_once()


if __name__ == "__main__":
    unittest.main()
