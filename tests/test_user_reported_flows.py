import unittest
import tempfile
import os
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from langchain_core.runnables import RunnableLambda

from app.document_state import reset_document_state, retained_documents
from app.prompt_suggestions import _parse_questions, suggested_questions, tailored_questions
from agents.retriever_agent import contextualize_query
from memory.session_memory import SessionMemory
from app.quiz_parser import parse_quiz
from utils.llm_provider import LLMServiceError, invoke_with_fallback, stream_with_fallback


class DocumentStateTests(unittest.TestCase):
    def test_reset_document_state_never_deletes_a_disk_path(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "tmp-example.txt"
            path.write_text("unrelated file", encoding="utf-8")
            state = {"file_path": str(path), "multi_docs": [{"path": str(path)}]}
            reset_document_state(state, list)
            self.assertEqual(path.read_text(encoding="utf-8"), "unrelated file")
            self.assertEqual(state["file_path"], "")

    def test_removing_the_only_upload_clears_document_and_prompts(self):
        state = {
            "doc_ready": True, "doc_name": "first.pdf", "doc_text": "private text",
            "document_index": object(), "prompts": ["old prompt"],
            "multi_docs": [{"name": "first.pdf"}], "multi_chat": [{"role": "human", "content": "old"}],
            "quiz_score_old": {1: True},
            "fmm": Mock(),
        }
        self.assertEqual(retained_documents(state["multi_docs"], []), [])
        reset_document_state(state, list)
        self.assertFalse(state["doc_ready"])
        self.assertEqual(state["prompts"], [])
        self.assertIsNone(state["document_index"])
        self.assertNotIn("quiz_score_old", state)
        self.assertEqual(state["multi_chat"], [])
        self.assertEqual(state["view_mode"], "document")
        state["fmm"].clear_all.assert_called_once()

    def test_removing_one_upload_retains_only_the_other_document(self):
        docs = [{"name": "first.pdf"}, {"name": "second.pdf"}]
        self.assertEqual(retained_documents(docs, [SimpleNamespace(name="second.pdf")]), [docs[1]])

    def test_suggestions_use_each_documents_content(self):
        first = suggested_questions("Photosynthesis chlorophyll photosynthesis chlorophyll", "plants.pdf")
        second = suggested_questions("Inflation prices inflation prices", "economy.pdf")
        self.assertNotEqual(first, second)
        self.assertIn("photosynthesis", first[0])
        self.assertIn("inflation", second[0])


class QuizParserTests(unittest.TestCase):
    def test_parses_json_with_code_fence(self):
        raw = '```json\n[{"question":"Which result was reported?","correct":"42","wrong":["12","21","84"]}]\n```'
        quiz = parse_quiz(raw)
        self.assertEqual(len(quiz), 1)
        self.assertEqual(next(text for label, text in quiz[0]["options"] if label == quiz[0]["answer"]), "42")

    def test_parses_line_format_without_blank_lines(self):
        raw = "Q: Which result was reported?\nCORRECT: 42\nWRONG1: 12\nWRONG2: 21\nWRONG3: 84\nQ: Which city was cited?\nCORRECT: Delhi\nWRONG1: Pune\nWRONG2: Mumbai\nWRONG3: Kochi"
        self.assertEqual(len(parse_quiz(raw)), 2)


class ConversationTests(unittest.TestCase):
    def test_voice_recording_uses_configured_transcription_provider(self):
        from agents.voice_agent import transcribe_audio_file

        with patch.dict(os.environ, {"GROQ_API_KEY": "test-key"}), patch("groq.Groq") as client:
            client.return_value.audio.transcriptions.create.return_value = SimpleNamespace(text="What does ECC mean?")
            result = transcribe_audio_file(b"wav-audio")
        self.assertEqual(result["text"], "What does ECC mean?")

    def test_cryptography_question_does_not_generate_a_chart(self):
        from app.main import detect_intent, is_quiz_followup

        self.assertFalse(detect_intent("How is this related to cryptography?")["chart"])
        self.assertTrue(detect_intent("Create a chart of the reported results")["chart"])
        self.assertFalse(detect_intent("What did the paper say about presentation quality?")["pptx"])
        self.assertFalse(detect_intent("What were the exam results?")["quiz"])
        self.assertFalse(detect_intent("Tell me more information about ECC")["resources"])
        self.assertTrue(is_quiz_followup("more difficult", [{"role": "assistant", "content": "__QUIZ__123"}]))
        self.assertFalse(is_quiz_followup("more difficult", [{"role": "assistant", "content": "An explanation"}]))

    def test_followup_retrieval_uses_previous_question(self):
        history = [{"role": "human", "content": "How does the encryption method protect images?"},
                   {"role": "assistant", "content": "It uses chaotic mapping."}]
        self.assertIn("encryption method", contextualize_query("What are its limitations?", history))

    def test_memory_retains_multiple_turns(self):
        memory = SessionMemory()
        memory.add_human_message("What is the method?")
        memory.add_ai_message("Chaotic mapping.")
        memory.add_human_message("How is it evaluated?")
        self.assertIn("Chaotic mapping", memory.get_history_as_text())

    def test_relevant_older_turn_is_kept_with_recent_context(self):
        memory = SessionMemory()
        memory.add_human_message("How does ECC protect the key exchange?")
        memory.add_ai_message("The paper uses error correction to recover the shared key.")
        for i in range(6):
            memory.add_human_message(f"Unrelated question {i}")
            memory.add_ai_message("Another answer")
        self.assertIn("ECC protect", memory.get_history_as_text("What ECC method was used?"))
        self.assertIn("error correction to recover", memory.get_history_as_text("What ECC method was used?"))

    def test_switching_documents_restores_each_chat(self):
        from app import main as app_main
        from memory.file_memory_manager import FileMemoryManager

        class State(dict):
            __getattr__ = dict.__getitem__
            __setattr__ = dict.__setitem__

        first = {"name": "one.pdf", "path": "one.pdf", "text": "one", "index": Mock(),
                 "chat": [{"role": "human", "content": "First document question"}], "quiz_store": {}}
        second = {"name": "two.pdf", "path": "two.pdf", "text": "two", "index": Mock(),
                  "chat": [], "quiz_store": {}}
        state = State(doc_name="one.pdf", chat=first["chat"], quiz_store={},
                      multi_docs=[first, second], fmm=FileMemoryManager())
        with patch.object(app_main.st, "session_state", state):
            app_main.switch_document(second, {})
            state.chat.append({"role": "human", "content": "Second document question"})
            app_main.switch_document(first, {})
        self.assertEqual(state.chat[0]["content"], "First document question")
        self.assertEqual(second["chat"][0]["content"], "Second document question")

    def test_streamed_answer_is_saved_with_its_source_and_memory(self):
        from app import main as app_main

        class State(dict):
            __getattr__ = dict.__getitem__
            __setattr__ = dict.__setitem__

        memory = SessionMemory()
        state = State(memory=memory, chat=[], document_index=object(), doc_text="source text",
                      answer_mode="quick", is_processing=False)
        with patch.object(app_main.st, "session_state", state), \
             patch.object(app_main.st, "chat_message", return_value=nullcontext()), \
             patch.object(app_main.st, "markdown"), \
             patch.object(app_main.st, "write_stream", side_effect=lambda stream, **_: "".join(stream)), \
             patch("agents.qa_agent.stream_answer", return_value=iter(["A clear", " answer."])), \
             patch("agents.retriever_agent.retrieve_context", return_value="Relevant source passage " * 20), \
             patch.object(app_main, "render_tts"), patch.object(app_main, "render_sources"):
            app_main._answer_streaming("What is the method?", {"chart": False})
        self.assertEqual(state.chat[-1]["content"], "A clear answer.")
        self.assertIn("Relevant source passage", state.chat[-1]["sources"][0])
        self.assertIn("A clear answer", memory.get_history_as_text())

    def test_quiz_score_is_available_to_followup_answer(self):
        from app import main as app_main

        class State(dict):
            __getattr__ = dict.__getitem__
            __setattr__ = dict.__setitem__

        quiz = [
            {"question": "Which method is used?", "answer": "A",
             "options": [("A", "Chaotic mapping"), ("B", "Random guessing")]},
            {"question": "What is evaluated?", "answer": "B",
             "options": [("A", "Latency"), ("B", "Security")]},
        ]
        memory = SessionMemory()
        state = State(memory=memory, chat=[{"role": "assistant", "content": "__QUIZ__q1"}],
                      quiz_store={"q1": quiz}, quiz_score_q1={1: False, 2: True},
                      document_index=object(), doc_text="source text", answer_mode="quick",
                      is_processing=False)
        observed = {}

        def stream(_question, _context, history, _mode):
            observed["history"] = history
            return iter(["Review chaotic mapping first."])

        with patch.object(app_main.st, "session_state", state), \
             patch.object(app_main.st, "chat_message", return_value=nullcontext()), \
             patch.object(app_main.st, "markdown"), \
             patch.object(app_main.st, "write_stream", side_effect=lambda chunks, **_: "".join(chunks)), \
             patch("agents.qa_agent.stream_answer", side_effect=stream), \
             patch("agents.retriever_agent.retrieve_context", return_value="Relevant document passage."), \
             patch.object(app_main, "render_tts"), patch.object(app_main, "render_sources"):
            app_main._answer_streaming("What should I study based on my quiz score?", {})
        self.assertIn("1 correct", observed["history"])
        self.assertTrue(observed["history"].startswith("CURRENT INTERACTIVE QUIZ STATE:"))
        self.assertIn("Which method is used?", observed["history"])
        self.assertIn("Chaotic mapping", observed["history"])

    def test_tailored_questions_are_distinct_and_specific(self):
        raw = '["How does chaotic mapping encrypt the image?", "What throughput did the IoT test report?", "Which threat model was used in the security evaluation?", "How do the authors compare latency with the baseline?"]'
        self.assertEqual(len(_parse_questions(raw)), 4)
        with patch("utils.llm_provider.invoke_with_fallback", return_value=raw):
            result = tailored_questions("chaotic mapping and IoT throughput", "security.pdf")
        self.assertIn("chaotic mapping", result[0])
        self.assertEqual(len(set(result)), 4)


class ProviderFallbackTests(unittest.TestCase):
    def test_streaming_yields_chunks_and_uses_backup_before_first_token(self):
        class FakeModel:
            def __init__(self, chunks):
                self.chunks = chunks

            def stream(self, _prompt):
                for chunk in self.chunks:
                    yield SimpleNamespace(content=chunk)

        with patch("utils.llm_provider._groq_llm", return_value=FakeModel([])), patch("utils.llm_provider._gemini_llm", return_value=FakeModel(["Hello", " world"])):
            self.assertEqual(list(stream_with_fallback("question")), ["Hello", " world"])

    def test_groq_failure_switches_to_gemini(self):
        def fail(_prompt):
            raise RuntimeError("429 rate limit")

        groq = RunnableLambda(fail)
        gemini = RunnableLambda(lambda _: SimpleNamespace(content="Gemini answer"))
        with patch("utils.llm_provider._groq_llm", return_value=groq), patch("utils.llm_provider._gemini_llm", return_value=gemini):
            self.assertEqual(invoke_with_fallback("Question: {question}", {"question": "test"}), "Gemini answer")

    def test_rate_limit_has_specific_user_message(self):
        def fail(_prompt):
            raise RuntimeError("429 rate limit")

        with patch("utils.llm_provider._groq_llm", return_value=RunnableLambda(fail)), patch("utils.llm_provider._gemini_llm", return_value=None):
            with self.assertRaisesRegex(LLMServiceError, "rate limited"):
                invoke_with_fallback("Question: {question}", {"question": "test"})


if __name__ == "__main__":
    unittest.main()
