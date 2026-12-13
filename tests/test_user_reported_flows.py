import unittest
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from langchain_core.runnables import RunnableLambda

from app.document_state import discard_temp_file, reset_document_state, retained_documents
from app.prompt_suggestions import suggested_questions
from app.quiz_parser import parse_quiz
from utils.llm_provider import LLMServiceError, invoke_with_fallback


class DocumentStateTests(unittest.TestCase):
    def test_discard_temp_file_removes_only_upload_temp_paths(self):
        with tempfile.NamedTemporaryFile(delete=False, suffix=".txt") as handle:
            temp_path = Path(handle.name)
        discard_temp_file(str(temp_path))
        self.assertFalse(temp_path.exists())
        self.assertTrue(Path("README.md").exists())
        discard_temp_file("README.md")
        self.assertTrue(Path("README.md").exists())

    def test_removing_the_only_upload_clears_document_and_prompts(self):
        state = {
            "doc_ready": True, "doc_name": "first.pdf", "doc_text": "private text",
            "document_index": object(), "prompts": ["old prompt"],
            "multi_docs": [{"name": "first.pdf"}], "quiz_score_old": {1: True},
            "fmm": Mock(),
        }
        self.assertEqual(retained_documents(state["multi_docs"], []), [])
        reset_document_state(state, list)
        self.assertFalse(state["doc_ready"])
        self.assertEqual(state["prompts"], [])
        self.assertIsNone(state["document_index"])
        self.assertNotIn("quiz_score_old", state)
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


class ProviderFallbackTests(unittest.TestCase):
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
