"""Validation and session synchronization for browser-saved Skills."""

import unittest
from unittest.mock import patch

from app import browser_skills, skill_registry


class State(dict):
    __getattr__ = dict.__getitem__
    __setattr__ = dict.__setitem__


class BrowserSkillsTests(unittest.TestCase):
    def setUp(self):
        self.state = State()
        self.skill = skill_registry.build_skill(
            "short-summary", "Summarize briefly", "Give three short points."
        )

    def test_hydrates_only_valid_skills_from_browser(self):
        response = {"skills": {self.skill["id"]: self.skill["raw"],
                               "bad": "not a skill"}, "ack": None, "error": None}
        with patch.object(browser_skills.workspace_identity, "public_enabled", return_value=True), \
             patch.object(browser_skills.st, "session_state", self.state), \
             patch.object(browser_skills, "_component", return_value=response):
            browser_skills.load()
        self.assertEqual(list(self.state.skill_session_catalog), ["short-summary"])
        self.assertTrue(self.state._browser_skills_loaded)

    def test_save_acknowledgement_reconciles_browser_catalog(self):
        self.state._browser_skills_loaded = True
        self.state.skill_session_catalog = {}
        self.state._browser_skill_command = {"id": "save-1", "op": "save",
                                             "slug": self.skill["id"], "raw": self.skill["raw"]}
        response = {"skills": {self.skill["id"]: self.skill["raw"]},
                    "ack": "save-1", "error": None}
        with patch.object(browser_skills.workspace_identity, "public_enabled", return_value=True), \
             patch.object(browser_skills.st, "session_state", self.state), \
             patch.object(browser_skills, "_component", return_value=response):
            browser_skills.load()
        self.assertEqual(list(self.state.skill_session_catalog), ["short-summary"])
        self.assertNotIn("_browser_skill_command", self.state)

    def test_private_workspace_does_not_mount_browser_store(self):
        with patch.object(browser_skills.workspace_identity, "public_enabled", return_value=False), \
             patch.object(browser_skills, "_component") as component:
            browser_skills.load()
        component.assert_not_called()


if __name__ == "__main__":
    unittest.main()
