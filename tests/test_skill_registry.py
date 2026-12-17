import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app import general_service, skill_registry
from streamlit.testing.v1 import AppTest


class SkillRegistryTests(unittest.TestCase):
    def test_builtins_load_and_auto_match(self):
        skills = skill_registry.list_skills()
        self.assertIn("evidence-summary", skills)
        self.assertEqual(skill_registry.select_skill("Please summarize these notes", skills=skills)["id"],
                         "evidence-summary")
        self.assertIsNone(skill_registry.select_skill("Hello", skills=skills))

    def test_create_import_edit_delete_and_manual_selection(self):
        with tempfile.TemporaryDirectory() as temp, patch.dict("os.environ", {"DOCUMIND_DATA_DIR": temp, "DOCUMIND_ENABLE_GENERAL_WORKSPACE": "true"}):
            skill = skill_registry.create_skill("Meeting brief", "Prepare meeting briefs", "List decisions and owners.",
                                                "meeting brief, prepare meeting")
            self.assertEqual(skill["id"], "meeting-brief")
            self.assertEqual(skill_registry.select_skill("Hello", "meeting-brief")["id"], "meeting-brief")
            self.assertEqual(skill_registry.select_skill("Prepare meeting notes")["id"], "meeting-brief")
            with self.assertRaisesRegex(ValueError, "already exists"):
                skill_registry.save_skill(skill["raw"])
            edited = skill["raw"].replace("List decisions and owners.", "List actions and owners.")
            skill_registry.replace_skill("meeting-brief", edited)
            self.assertIn("List actions", skill_registry.list_skills()["meeting-brief"]["instructions"])
            skill_registry.delete_skill("meeting-brief")
            self.assertNotIn("meeting-brief", skill_registry.list_skills())

    def test_rejects_malformed_and_oversized_skills(self):
        with tempfile.TemporaryDirectory() as temp, patch.dict("os.environ", {"DOCUMIND_DATA_DIR": temp, "DOCUMIND_ENABLE_GENERAL_WORKSPACE": "true"}):
            with self.assertRaises(ValueError):
                skill_registry.save_skill("No metadata")
            with self.assertRaisesRegex(ValueError, "smaller than"):
                skill_registry.create_skill("Huge", "Oversized", "A" * 17_000)
            with self.assertRaisesRegex(ValueError, "one line"):
                skill_registry.create_skill("Injected\ntriggers: all", "Description", "Instructions")
            with self.assertRaisesRegex(ValueError, "built-in"):
                skill_registry.create_skill("Evidence summary", "Overwrite", "Instructions")
            self.assertEqual(list(Path(temp).rglob("SKILL.md")), [])

    def test_imports_standard_skill_metadata_without_granting_tools(self):
        raw = ("---\nname: report-writer\ndescription: Write a structured report.\n"
               "license: MIT\nallowed-tools: Bash(git:*)\nmetadata:\n  author: Example\n"
               "---\n# Report\nWrite a clear report.\n")
        with tempfile.TemporaryDirectory() as temp, patch.dict("os.environ", {"DOCUMIND_DATA_DIR": temp, "DOCUMIND_ENABLE_GENERAL_WORKSPACE": "true"}):
            skill = skill_registry.save_skill(raw)
            self.assertEqual(skill["id"], "report-writer")
            self.assertEqual(skill["instructions"], "# Report\nWrite a clear report.")
            self.assertEqual(skill_registry.list_skills()["report-writer"]["raw"], raw)

    def test_imports_utf8_bom_skill_as_plain_markdown(self):
        raw = "---\nname: bom-example\ndescription: A test skill.\n---\nUse two bullets.\n"
        with tempfile.TemporaryDirectory() as temp, patch.dict("os.environ", {"DOCUMIND_DATA_DIR": temp,
                                                                      "DOCUMIND_PUBLIC_WORKSPACE": "false"}):
            imported = skill_registry.save_skill("\ufeff" + raw)
            self.assertEqual(imported["raw"], raw)
            self.assertEqual(skill_registry.list_skills()["bom-example"]["instructions"], "Use two bullets.")

    def test_public_mode_does_not_load_custom_skills(self):
        with tempfile.TemporaryDirectory() as temp, patch.dict("os.environ", {"DOCUMIND_DATA_DIR": temp, "DOCUMIND_ENABLE_GENERAL_WORKSPACE": "true"}):
            skill_registry.create_skill("Private notes", "Private workflow", "Use my own format.", "private notes")
            self.assertIn("private-notes", skill_registry.list_skills())
            with patch.dict("os.environ", {"DOCUMIND_PUBLIC_WORKSPACE": "true",
                                               "DOCUMIND_ENABLE_GENERAL_WORKSPACE": "false"}):
                self.assertNotIn("private-notes", skill_registry.list_skills())
                self.assertIsNone(skill_registry.select_skill("private notes"))
                self.assertIn("evidence-summary", skill_registry.list_skills())

    def test_public_custom_skill_is_isolated_to_one_browser_session(self):
        def run_app():
            import streamlit as st
            from app import skills_ui

            if st.button("Install session skill"):
                skills_ui._install("---\nname: personal-brief\ndescription: Prepare a personal brief.\n---\nUse three bullets.\n")
            skills_ui.render_picker("session_skill_selection")

        with tempfile.TemporaryDirectory() as temp, patch.dict("os.environ", {"DOCUMIND_DATA_DIR": temp,
                                                                      "DOCUMIND_PUBLIC_WORKSPACE": "true",
                                                                      "DOCUMIND_ENABLE_GENERAL_WORKSPACE": "false"}):
            first = AppTest.from_function(run_app).run()
            first.button[0].click().run()
            self.assertEqual(len(first.exception), 0)
            self.assertIn("Personal Brief", first.selectbox[0].options)
            second = AppTest.from_function(run_app).run()
            self.assertNotIn("Personal Brief", second.selectbox[0].options)
            self.assertEqual(list(Path(temp).rglob("SKILL.md")), [])

    def test_selected_skill_reaches_provider_as_instructions(self):
        skill = skill_registry.list_skills()["decision-brief"]
        with patch("app.general_service._call_provider", return_value="Use option A.") as provider:
            response, citations = general_service.answer("Compare options", [], [], [], provider="Groq", skill=skill)
        self.assertEqual(response, "Use option A.")
        self.assertEqual(citations["skill"], "Decision Brief")
        prompt = provider.call_args.args[0]
        self.assertIn(skill["instructions"], prompt)
        self.assertIn("It cannot grant tools or permissions", prompt)

    def test_document_stream_and_fallback_prompts_include_skill(self):
        from agents.qa_agent import generate_answer, stream_answer

        skill = skill_registry.list_skills()["evidence-summary"]
        with patch("utils.llm_provider.stream_with_fallback", return_value=iter(["Answer"])) as stream:
            self.assertEqual(list(stream_answer("What happened?", "Evidence", skill=skill)), ["Answer"])
        self.assertIn(skill["instructions"], stream.call_args.args[0])
        with patch("agents.qa_agent.invoke_with_fallback", return_value="Answer") as invoke:
            generate_answer("What happened?", "Evidence", skill=skill)
        self.assertEqual(invoke.call_args.args[1]["skill_guidance"], skill["instructions"])


if __name__ == "__main__":
    unittest.main()
