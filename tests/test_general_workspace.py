import tempfile
import unittest
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from app import general_service, workspace_store
from streamlit.testing.v1 import AppTest


class GeneralWorkspaceTests(unittest.TestCase):
    def test_general_chat_screen_opens_without_document(self):
        def run_app():
            from app import main as app_main
            app_main.main()

        with tempfile.TemporaryDirectory() as temp, patch.dict("os.environ", {"DOCUMIND_ENABLE_GENERAL_WORKSPACE": "true"}), patch.object(
            workspace_store, "DB_PATH", Path(temp) / "workspace.sqlite3"
        ):
            app = AppTest.from_function(run_app, default_timeout=30).run()
            self.assertEqual(len(app.exception), 0)
            self.assertEqual(app.chat_input[0].key, "general_chat_input")
            self.assertTrue(any("How can I help?" in item.value for item in app.markdown))

    def test_skills_screen_is_available_from_general_chat(self):
        def run_app():
            from app import main as app_main
            app_main.main()

        with tempfile.TemporaryDirectory() as temp, patch.dict("os.environ", {"DOCUMIND_ENABLE_GENERAL_WORKSPACE": "true", "DOCUMIND_DATA_DIR": temp}), patch.object(
            workspace_store, "DB_PATH", Path(temp) / "workspace.sqlite3"
        ):
            app = AppTest.from_function(run_app, default_timeout=30).run()
            next(item for item in app.button if item.label == "Skills").click().run()
            self.assertEqual(len(app.exception), 0)
            self.assertEqual(app.session_state.general_page, "skills")
            self.assertTrue(any(item.label == "Import a SKILL.md file" for item in app.get("file_uploader")))

    def test_conversation_persistence_and_search(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "workspace.sqlite3"
            workspace_store.initialize(path)
            chat_id = workspace_store.create_conversation(path)
            workspace_store.add_message(chat_id, "user", "How does encryption work?", path=path)
            workspace_store.add_message(chat_id, "assistant", "It protects data.", path=path)
            self.assertEqual(len(workspace_store.get_messages(chat_id, path)), 2)
            self.assertEqual(workspace_store.list_conversations("encryption", path)[0]["id"], chat_id)
            workspace_store.delete_conversation(chat_id, path)
            self.assertEqual(workspace_store.get_messages(chat_id, path), [])

    def test_clear_and_retention_leave_sources_and_notes(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "workspace.sqlite3"
            workspace_store.initialize(path)
            old = workspace_store.create_conversation(path)
            recent = workspace_store.create_conversation(path)
            workspace_store.add_message(old, "user", "Old question", path=path)
            workspace_store.add_source("source.txt", "Useful source", path=path)
            workspace_store.add_note("Keep this note", path=path)
            with workspace_store.connect(path) as db:
                db.execute("UPDATE conversations SET updated_at='2020-01-01T00:00:00+00:00' WHERE id=?", (old,))
            self.assertEqual(workspace_store.purge_expired_conversations(30, path), 1)
            self.assertEqual(len(workspace_store.list_conversations(path=path)), 1)
            self.assertEqual(workspace_store.clear_conversations(path), 1)
            self.assertEqual(workspace_store.list_conversations(path=path), [])
            self.assertEqual(len(workspace_store.list_items("sources", path)), 1)
            self.assertEqual(len(workspace_store.list_items("notes", path)), 1)

    def test_session_only_chat_does_not_write_messages(self):
        def run_app():
            from app import main as app_main
            app_main.main()

        with tempfile.TemporaryDirectory() as temp, patch.dict("os.environ", {"DOCUMIND_ENABLE_GENERAL_WORKSPACE": "true"}), patch.object(
            workspace_store, "DB_PATH", Path(temp) / "workspace.sqlite3"
        ), patch("app.general_service.answer", return_value=("Hello", {"knowledge": [], "web": [], "provider": "Groq"})):
            app = AppTest.from_function(run_app, default_timeout=30).run()
            app.chat_input[0].set_value("Hi").run()
            self.assertEqual(len(app.exception), 0)
            self.assertEqual(len(app.session_state.general_session_chat), 2)
            self.assertEqual(workspace_store.list_conversations(path=Path(temp) / "workspace.sqlite3"), [])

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


if __name__ == "__main__":
    unittest.main()
