import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app import general_service, skill_registry, skills_ui
from streamlit.testing.v1 import AppTest


RAW = "---\nname: personal-brief\ndescription: Prepare a personal brief.\n---\nUse three bullets.\n"


class SkillRegistryTests(unittest.TestCase):
    def test_builtins_load_and_auto_match(self):
        skills = skill_registry.list_skills()
        self.assertIn("evidence-summary", skills)
        self.assertEqual(skill_registry.select_skill("Please summarize these notes", skills=skills)["id"],
                         "evidence-summary")
        self.assertIsNone(skill_registry.select_skill("Hello", skills=skills))

    def test_rejects_malformed_and_oversized_skills(self):
        with self.assertRaises(ValueError):
            skill_registry.parse_skill("No metadata")
        with self.assertRaisesRegex(ValueError, "smaller than"):
            skill_registry.build_skill("Huge", "Oversized", "A" * 17_000)
        with self.assertRaisesRegex(ValueError, "one line"):
            skill_registry.build_skill("Injected\ntriggers: all", "Description", "Instructions")

    def test_imports_standard_skill_metadata_without_granting_tools(self):
        raw = ("---\nname: report-writer\ndescription: Write a structured report.\n"
               "license: MIT\nallowed-tools: Bash(git:*)\nmetadata:\n  author: Example\n"
               "---\n# Report\nWrite a clear report.\n")
        skill = skill_registry.parse_skill(raw)
        self.assertEqual(skill["id"], "report-writer")
        self.assertEqual(skill["instructions"], "# Report\nWrite a clear report.")
        self.assertEqual(skill["raw"], raw)

    def test_imports_utf8_bom_skill_as_plain_markdown(self):
        imported = skill_registry.parse_skill("\ufeff" + RAW)
        self.assertEqual(imported["raw"], RAW)
        self.assertEqual(imported["instructions"], "Use three bullets.")

    def test_custom_skills_are_isolated_to_session_and_never_written(self):
        def run_app():
            import streamlit as st
            from app import skills_ui
            if "test_mode" not in st.session_state:
                st.session_state.test_mode = "Chat"
            if st.button("Switch mode"):
                st.session_state.test_mode = "Documents" if st.session_state.test_mode == "Chat" else "Chat"
            st.write(st.session_state.test_mode)
            if st.button("Install session skill"):
                skills_ui._install("---\nname: personal-brief\ndescription: Prepare a personal brief.\n---\nUse three bullets.\n")
            skills_ui.render_picker("session_skill_selection")

        with tempfile.TemporaryDirectory() as temp, patch.dict("os.environ", {"DOCUMIND_DATA_DIR": temp}):
            first = AppTest.from_function(run_app).run()
            first.button[1].click().run()
            self.assertEqual(len(first.exception), 0)
            self.assertIn("Personal Brief", first.selectbox[0].options)
            first.button[0].click().run()
            self.assertEqual(len(first.exception), 0)
            self.assertEqual(first.session_state.test_mode, "Documents")
            self.assertIn("Personal Brief", first.selectbox[0].options)
            second = AppTest.from_function(run_app).run()
            self.assertNotIn("Personal Brief", second.selectbox[0].options)
            self.assertEqual(list(Path(temp).rglob("SKILL.md")), [])

    def test_create_edit_delete_and_built_in_protection(self):
        class State(dict):
            __getattr__ = dict.__getitem__
            __setattr__ = dict.__setitem__

        state = State()
        with patch.object(skills_ui.st, "session_state", state):
            created = skill_registry.build_skill("Meeting brief", "Prepare meeting briefs",
                                                 "List decisions and owners.", "meeting brief")
            skills_ui._install(created["raw"])
            self.assertEqual(skills_ui.select_skill("meeting brief")["id"], "meeting-brief")
            with self.assertRaisesRegex(ValueError, "already exists"):
                skills_ui._install(created["raw"])
            edited = created["raw"].replace("List decisions", "List actions")
            skills_ui._install(edited, replacing="meeting-brief")
            self.assertIn("List actions", skills_ui.catalog()["meeting-brief"]["instructions"])
            with self.assertRaisesRegex(ValueError, "already exists"):
                skills_ui._install(skill_registry.build_skill("Evidence summary", "Overwrite", "Instructions")["raw"])
            with self.assertRaisesRegex(ValueError, "not found"):
                skills_ui._delete("evidence-summary")
            skills_ui._delete("meeting-brief")
            self.assertNotIn("meeting-brief", skills_ui.catalog())

    def test_legacy_disk_skills_are_not_loaded(self):
        with tempfile.TemporaryDirectory() as temp, patch.dict("os.environ", {"DOCUMIND_DATA_DIR": temp}):
            legacy = Path(temp) / "skills" / "private-notes"
            legacy.mkdir(parents=True)
            (legacy / "SKILL.md").write_text(
                "---\nname: private-notes\ndescription: Private notes.\n---\nKeep my notes private.\n",
                encoding="utf-8")
            self.assertNotIn("private-notes", skill_registry.list_skills())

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
