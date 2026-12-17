"""Regression tests for safe spreadsheet calculations."""

import unittest
from unittest.mock import patch

import pandas as pd

from agents.dataframe_agent import run_dataframe_agent
from agents.dataframe_plan import InvalidDataframePlan, execute_plan, parse_plan


class _PromptStub:
    def __init__(self, output):
        self.output = output

    def __or__(self, _model):
        return self

    def invoke(self, _input):
        return type("Response", (), {"content": self.output})()


class DataframePlanTests(unittest.TestCase):
    def setUp(self):
        self.table = pd.DataFrame({
            "item": ["Alpha", "Beta", "Gamma"],
            "category": ["Operations", "Operations", "Research"],
            "units": [10, 20, 30],
        })

    def test_sum_filter_and_lookup_use_actual_table_values(self):
        self.assertIn("**60**", execute_plan(self.table, {"operation": "sum", "column": "units"}))
        self.assertIn("**30**", execute_plan(self.table, {
            "operation": "sum", "column": "units",
            "filter_column": "category", "filter_value": "Operations",
        }))
        self.assertIn("Beta", execute_plan(self.table, {
            "operation": "lookup", "column": "item",
            "filter_column": "units", "filter_value": 20,
        }))

    def test_generated_code_and_unlisted_operations_are_rejected(self):
        for raw in (
            "__import__('os').system('echo unsafe')",
            '{"operation":"eval","column":"units"}',
            '{"operation":"sum","column":"units","code":"import os"}',
        ):
            with self.subTest(raw=raw), self.assertRaises(InvalidDataframePlan):
                parse_plan(raw)
        with self.assertRaises(InvalidDataframePlan):
            execute_plan(self.table, {"operation": "sum", "column": "missing"})

    def test_agent_returns_calculation_instead_of_record_count(self):
        csv = b"item,category,units\nAlpha,Operations,10\nBeta,Operations,20\nGamma,Research,30\n"
        with (
            patch("agents.dataframe_agent._PROMPT", _PromptStub('{"operation":"sum","column":"units"}')),
            patch("agents.dataframe_agent.get_shared_llm", return_value=object()),
        ):
            answer = run_dataframe_agent("What is the total units?", "synthetic.csv", csv)
        self.assertIn("**60**", answer)
        self.assertNotIn("3 records", answer)

    def test_agent_rejects_generated_python_without_running_it(self):
        csv = b"item,units\nAlpha,10\nBeta,20\n"
        with (
            patch("agents.dataframe_agent._PROMPT", _PromptStub("__import__('os').system('echo unsafe')")),
            patch("agents.dataframe_agent.get_shared_llm", return_value=object()),
        ):
            answer = run_dataframe_agent("What is the total units?", "synthetic.csv", csv)
        self.assertIn("couldn't calculate", answer)
        self.assertNotIn("2 records", answer)


if __name__ == "__main__":
    unittest.main()
