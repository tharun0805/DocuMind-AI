"""Regression tests for source-grounded document quizzes."""

import unittest
from unittest.mock import patch

from app.quiz_parser import parse_quiz


SOURCE = "item,category,units\nAlpha,Operations,10\nBeta,Operations,20\nGamma,Research,30\n"


def _question(question, wrong="10"):
    return (
        f"Q: {question}\n"
        "EVIDENCE: Beta,Operations,20\n"
        "CORRECT: 20\n"
        f"WRONG1: {wrong}\n"
        "WRONG2: 30\n"
        "WRONG3: 40\n"
    )


class QuizGroundingTests(unittest.TestCase):
    def test_grounded_question_is_accepted(self):
        quiz = parse_quiz(_question("How many units does Beta have?"), source_text=SOURCE)
        self.assertEqual(len(quiz), 1)

    def test_invented_structure_and_broken_word_are_rejected(self):
        self.assertEqual(parse_quiz(_question("How many units does Beta have in the second table?"), source_text=SOURCE), [])
        self.assertEqual(parse_quiz(_question("Which item has 20 units in every table?"), source_text=SOURCE), [])
        self.assertEqual(parse_quiz(_question("How many units does 'Delta' have?"), source_text=SOURCE), [])
        self.assertEqual(parse_quiz(_question("How many units does Beta have?", wrong="ions"), source_text=SOURCE), [])
        self.assertEqual(parse_quiz(_question("How many units does Beta have?").replace("Beta,Operations,20", "invented evidence"), source_text=SOURCE), [])

    def test_short_document_is_sent_once_to_quiz_generator(self):
        from app import main

        captured = {}

        def fake_llm_call(_prompt, inputs, temp):
            captured["text"] = inputs["text"]
            captured["temp"] = temp
            return _question("How many units does Beta have?")

        with patch.object(main, "llm_call", side_effect=fake_llm_call):
            quiz = main.gen_quiz(SOURCE)
        self.assertEqual(len(quiz), 1)
        self.assertEqual(captured["text"], SOURCE)
        self.assertEqual(captured["temp"], 0)


if __name__ == "__main__":
    unittest.main()
