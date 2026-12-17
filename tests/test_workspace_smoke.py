import unittest
import os
from types import SimpleNamespace
from contextlib import nullcontext
from unittest.mock import patch

from streamlit.testing.v1 import AppTest


def run_workspace():
    from app import main as app_main
    app_main.main()


class WorkspaceSmokeTests(unittest.TestCase):
    def test_switching_chat_modes_keeps_document_and_conversation(self):
        from memory.file_memory_manager import FileMemoryManager
        from memory.session_memory import SessionMemory

        chat = [{"role": "human", "content": "Keep this question"},
                {"role": "assistant", "content": "Keep this answer"}]
        document = {"name": "sample.pdf", "path": "sample.pdf", "text": "Document evidence",
                    "index": object(), "chat": chat, "quiz_store": {}, "prompts": []}
        app = AppTest.from_function(run_workspace, default_timeout=30)
        app.session_state.workspace = "document"
        app.session_state.doc_ready = True
        app.session_state.doc_name = document["name"]
        app.session_state.doc_text = document["text"]
        app.session_state.file_path = document["path"]
        app.session_state.document_index = document["index"]
        app.session_state.multi_docs = [document]
        app.session_state.chat = chat
        app.session_state.memory = SessionMemory()
        app.session_state.fmm = FileMemoryManager()
        with patch.dict(os.environ, {"DOCUMIND_ENABLE_GENERAL_WORKSPACE": "true",
                                          "DOCUMIND_PUBLIC_WORKSPACE": "false",
                                          "DOCUMIND_PUBLIC_GENERAL_CHAT": "false"}):
            app.run()
            app.button(key="workspace_chat_document").click().run()
            self.assertEqual(app.session_state.workspace, "general")
            with patch("app.general_service.answer", return_value=("General answer", {"knowledge": [], "web": []})):
                app.chat_input[0].set_value("General question").run()
            app.button(key="workspace_documents_general").click().run()
        self.assertEqual(len(app.exception), 0)
        self.assertTrue(app.session_state.doc_ready)
        self.assertEqual(app.session_state.doc_name, "sample.pdf")
        self.assertEqual(app.session_state.chat, chat)
        general_chats = app.session_state._workspace_data["messages"]
        self.assertEqual(len(next(iter(general_chats.values()))), 2)
        self.assertTrue(any("Keep this answer" in item.value for item in app.markdown))
        with patch.dict(os.environ, {"DOCUMIND_ENABLE_GENERAL_WORKSPACE": "true",
                                          "DOCUMIND_PUBLIC_WORKSPACE": "false",
                                          "DOCUMIND_PUBLIC_GENERAL_CHAT": "false"}):
            app.button(key="remove_active_document").click().run()
        self.assertEqual(len(app.exception), 0)
        self.assertFalse(app.session_state.doc_ready)
        self.assertEqual(app.session_state.multi_docs, [])

    def test_document_chat_can_open_shared_skills_library_locally(self):
        from app import main as app_main
        from memory.file_memory_manager import FileMemoryManager
        from memory.session_memory import SessionMemory

        document = {"name": "sample.pdf", "path": "sample.pdf", "text": "The report has findings.",
                    "index": object(), "chat": [], "quiz_store": {}, "prompts": []}
        app = AppTest.from_function(run_workspace, default_timeout=30)
        app.session_state.doc_ready = True
        app.session_state.doc_name = document["name"]
        app.session_state.doc_text = document["text"]
        app.session_state.file_path = document["path"]
        app.session_state.document_index = document["index"]
        app.session_state.multi_docs = [document]
        app.session_state.memory = SessionMemory()
        app.session_state.fmm = FileMemoryManager()
        with patch.dict(os.environ, {"DOCUMIND_ENABLE_GENERAL_WORKSPACE": "true"}):
            app.run()
            self.assertEqual(app.selectbox[1].label, "Skill")
            app.button(key="document_manage_skills").click().run()
        self.assertEqual(len(app.exception), 0)
        self.assertTrue(app.session_state.document_skills_open)
        self.assertTrue(any(item.label == "Import a SKILL.md file" for item in app.get("file_uploader")))

    def test_sidebar_opens_separate_multi_document_chat(self):
        from app import main as app_main
        from memory.file_memory_manager import FileMemoryManager
        from memory.session_memory import SessionMemory

        first_chat = [{"role": "human", "content": "A question about the first file"}]
        documents = [
            {"name": "first.pdf", "path": "first.pdf", "text": "First document text.",
             "index": object(), "chat": first_chat, "quiz_store": {}, "prompts": []},
            {"name": "second.pdf", "path": "second.pdf", "text": "Second document text.",
             "index": object(), "chat": [], "quiz_store": {}, "prompts": []},
        ]
        app = AppTest.from_function(run_workspace, default_timeout=30)
        app.session_state.doc_ready = True
        app.session_state.doc_name = "first.pdf"
        app.session_state.doc_text = documents[0]["text"]
        app.session_state.file_path = "first.pdf"
        app.session_state.document_index = documents[0]["index"]
        app.session_state.multi_docs = documents
        app.session_state.chat = first_chat
        app.session_state.quiz_store = documents[0]["quiz_store"]
        app.session_state.memory = SessionMemory()
        app.session_state.fmm = FileMemoryManager()
        app.run()
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(app.chat_input[0].key, "document_chat_input")
        self.assertTrue(any("A question about the first file" in item.value for item in app.markdown))
        app.button(key="open_multi_chat").click().run()
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(app.chat_input[0].key, "multi_document_chat_input")
        self.assertTrue(any("Explore your documents together" in item.value for item in app.markdown))
        self.assertFalse(any("A question about the first file" in item.value for item in app.markdown))
        with patch("agents.multi_document_agent.query_multiple_documents", return_value="Both documents discuss encryption."):
            app.chat_input[0].set_value("What do both documents discuss?").run()
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(app.session_state.multi_chat[-1]["content"], "Both documents discuss encryption.")
        self.assertEqual(app.session_state.chat, first_chat)
        self.assertTrue(any("Both documents discuss encryption." in item.value for item in app.markdown))
        with patch("agents.multi_document_agent.compare_documents", return_value="The documents use different methods."):
            app.button(key="multi_compare").click().run()
        self.assertEqual(app.session_state.multi_chat[-1]["content"], "The documents use different methods.")
        self.assertEqual(app.session_state.chat, first_chat)
        app.button(key="close_multi_chat").click().run()
        self.assertEqual(app.chat_input[0].key, "document_chat_input")
        self.assertTrue(any("A question about the first file" in item.value for item in app.markdown))

    def test_recorded_question_uses_shared_transcription_for_both_workspaces(self):
        from app import main as app_main

        audio = SimpleNamespace(getvalue=lambda: b"recorded audio")
        submission = SimpleNamespace(text="", audio=audio)
        with patch.object(app_main.st, "spinner", return_value=nullcontext()), \
             patch.object(app_main, "lazy", return_value=lambda data: {"success": True, "text": "spoken question"}) as get_transcriber:
            self.assertEqual(app_main.submitted_chat_question(submission), "spoken question")
        get_transcriber.assert_called_once_with("agents.voice_agent", "transcribe_audio_file")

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
        app.run()
        self.assertEqual(len(app.exception), 0)
        self.assertTrue(app.chat_input)
        self.assertEqual(app.selectbox[0].label, "Answer style")
        self.assertFalse(any("Preview document text" in item.value for item in app.markdown))
        self.assertTrue(any("jump-latest" in item.value for item in app.markdown))
        self.assertTrue(any("A document-grounded answer." in item.value for item in app.markdown))
        with patch("agents.retriever_agent.retrieve_context", return_value="A source passage supporting the answer."), \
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
        with patch("agents.retriever_agent.retrieve_context", return_value="A source passage supporting the answer."), \
             patch("agents.qa_agent.stream_answer", side_effect=lambda *args, **kwargs: iter(["Prompt", " answer."])):
            app.button(key="sp_0").click().run()
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(app.session_state.chat[-2]["content"], "What method is used in the sample?")
        self.assertEqual(app.session_state.chat[-1]["content"], "Prompt answer.")


if __name__ == "__main__":
    unittest.main()
