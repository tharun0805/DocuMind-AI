import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest


def run_workspace():
    from app import main as app_main
    app_main.main()


class WorkspaceSmokeTests(unittest.TestCase):
    def test_document_workspace_renders_chat_input_and_history(self):
        from app import main as app_main
        from memory.file_memory_manager import FileMemoryManager
        from memory.session_memory import SessionMemory

        chat = [
            {"role": "human", "content": "What is the method?"},
            {"role": "assistant", "content": "A document-grounded answer.",
             "question": "What is the method?", "sources": ["A source passage supporting the answer."]},
        ]
        document = {"name": "sample.pdf", "path": "sample.pdf", "text": "A source passage supporting the answer.",
                    "index": object(), "chat": chat, "quiz_store": {}, "prompts": ["What method is used in the sample?"]}
        app = AppTest.from_function(run_workspace, default_timeout=30)
        app.session_state.doc_ready = True
        app.session_state.doc_name = document["name"]
        app.session_state.doc_text = document["text"]
        app.session_state.file_path = document["path"]
        app.session_state.document_index = document["index"]
        app.session_state.multi_docs = [document]
        app.session_state.chat = chat
        app.session_state.quiz_store = document["quiz_store"]
        app.session_state.prompts = document["prompts"]
        app.session_state.memory = SessionMemory()
        app.session_state.fmm = FileMemoryManager()
        with patch.object(app_main, "_reconcile_uploaded_documents", return_value=None):
            app.run()
        self.assertEqual(len(app.exception), 0)
        self.assertTrue(app.chat_input)
        self.assertEqual(app.selectbox[0].label, "Answer style")
        self.assertFalse(any("Preview document text" in item.value for item in app.markdown))
        self.assertTrue(any("jump-latest" in item.value for item in app.markdown))
        self.assertTrue(any("A document-grounded answer." in item.value for item in app.markdown))
        with patch.object(app_main, "_reconcile_uploaded_documents", return_value=None), \
             patch("agents.retriever_agent.retrieve_context", return_value="A source passage supporting the answer."), \
             patch("agents.qa_agent.stream_answer", side_effect=lambda *args, **kwargs: iter(["A new", " streamed answer."])):
            app.chat_input[0].set_value("What does this mean?").run()
            app.button(key="expand_answer_3").click().run()
        self.assertEqual(len(app.exception), 0)
        self.assertTrue(any("A new streamed answer." in msg.get("content", "") for msg in app.session_state.chat))
        self.assertEqual(app.session_state.chat[-2]["content"], "Expand this answer")

        class LegacyMemory:
            def get_history_as_text(self):
                return "Human: An earlier question"

            def get_history(self):
                return []

            def add_human_message(self, _message):
                pass

            def add_ai_message(self, _message):
                pass

        app.session_state.memory = LegacyMemory()
        with patch.object(app_main, "_reconcile_uploaded_documents", return_value=None), \
             patch("agents.retriever_agent.retrieve_context", return_value="A source passage supporting the answer."), \
             patch("agents.qa_agent.stream_answer", side_effect=lambda *args, **kwargs: iter(["Prompt", " answer."])):
            app.button(key="sp_0").click().run()
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(app.session_state.chat[-2]["content"], "What method is used in the sample?")
        self.assertEqual(app.session_state.chat[-1]["content"], "Prompt answer.")


if __name__ == "__main__":
    unittest.main()
