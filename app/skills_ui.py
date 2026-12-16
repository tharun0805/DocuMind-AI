"""Shared Skills library editor for General Chat and document chat."""

import streamlit as st

from app import skill_registry


def render_library():
    st.title("Skills")
    st.caption("Reusable instructions for chats. Skills guide answers; they cannot run code or add tools.")
    skills = skill_registry.list_skills()
    for skill in skills.values():
        with st.expander(f"{skill['display_name']} · {'Built-in' if skill['builtin'] else 'Custom'}"):
            st.write(skill["description"])
            st.caption("Auto triggers: " + (", ".join(skill["triggers"]) or "None"))
            st.code(skill["instructions"], language="markdown")
            if not skill["builtin"] and skill_registry.custom_skills_enabled():
                with st.form(f"edit_skill_{skill['id']}"):
                    edited = st.text_area("Edit SKILL.md", value=skill["raw"], height=220,
                                          key=f"skill_raw_{skill['id']}")
                    if st.form_submit_button("Save changes"):
                        try:
                            skill_registry.replace_skill(skill["id"], edited)
                            st.rerun()
                        except ValueError as exc:
                            st.error(str(exc))
                if st.button("Delete skill", key=f"remove_skill_{skill['id']}"):
                    try:
                        skill_registry.delete_skill(skill["id"])
                        if st.session_state.get("general_skill_selection") == skill["id"]:
                            st.session_state.general_skill_selection = "Auto"
                        if st.session_state.get("document_skill_selection") == skill["id"]:
                            st.session_state.document_skill_selection = "Auto"
                        st.rerun()
                    except (OSError, ValueError) as exc:
                        st.error(str(exc))
    if not skill_registry.custom_skills_enabled():
        st.info("Creating and importing skills is available in local mode. Public accounts need private skill storage first.")
        return
    st.subheader("Create a skill")
    with st.form("create_skill"):
        name = st.text_input("Name", max_chars=64)
        description = st.text_input("When should this skill be used?", max_chars=300)
        triggers = st.text_input("Auto trigger phrases (comma separated)", max_chars=500)
        instructions = st.text_area("Instructions", height=180, max_chars=12000)
        if st.form_submit_button("Create skill"):
            try:
                skill_registry.create_skill(name, description, instructions, triggers)
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))
    upload = st.file_uploader("Import a SKILL.md file", type=["md"], key="skill_upload")
    if upload and st.button("Import skill"):
        try:
            if upload.name != "SKILL.md" or upload.size > skill_registry.MAX_SKILL_BYTES:
                raise ValueError("Upload a SKILL.md file smaller than 16 KB")
            skill_registry.save_skill(upload.getvalue().decode("utf-8"))
            st.rerun()
        except (UnicodeError, ValueError) as exc:
            st.error(str(exc))


def render_picker(key):
    skills = skill_registry.list_skills()
    choices = ["Auto"] + list(skills)
    if st.session_state.get(key, "Auto") not in choices:
        st.session_state[key] = "Auto"
    st.selectbox("Skill", choices, format_func=lambda item: "Auto" if item == "Auto" else skills[item]["display_name"],
                 key=key, help="Auto matches trigger phrases; choose a skill to use it explicitly.")
