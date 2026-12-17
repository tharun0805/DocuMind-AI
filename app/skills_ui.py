"""Shared Skills library editor for General Chat and document chat."""

import streamlit as st

from app import browser_skills, skill_registry, workspace_identity


def _session_skills():
    if "skill_session_catalog" not in st.session_state:
        st.session_state.skill_session_catalog = {}
    return st.session_state.skill_session_catalog


def catalog():
    skills = skill_registry.list_skills()
    return skills if skill_registry.custom_skills_enabled() else {**_session_skills(), **skills}


def select_skill(question, selected="Auto"):
    return skill_registry.select_skill(question, selected, skills=catalog())


def _install(raw, replacing=None):
    if workspace_identity.public_enabled() and st.session_state.get("_browser_skill_command"):
        raise ValueError("Wait for the previous Skill to finish saving")
    if skill_registry.custom_skills_enabled():
        return (skill_registry.replace_skill(replacing, raw) if replacing else skill_registry.save_skill(raw))
    skill = skill_registry.parse_skill(raw)
    if replacing and skill["id"] != replacing:
        raise ValueError("Keep the skill name unchanged when editing")
    session = _session_skills()
    if replacing and replacing not in session:
        raise ValueError("Session skill not found")
    if not replacing and skill["id"] in catalog():
        raise ValueError("A skill with this name already exists")
    if not replacing and len(session) >= skill_registry.MAX_SKILLS:
        raise ValueError("Skill limit reached")
    session[skill["id"]] = skill
    if workspace_identity.public_enabled():
        browser_skills.queue_save(skill)
    return skill


def _delete(slug):
    if workspace_identity.public_enabled() and st.session_state.get("_browser_skill_command"):
        raise ValueError("Wait for the previous Skill to finish saving")
    if skill_registry.custom_skills_enabled():
        skill_registry.delete_skill(slug)
    else:
        if slug not in _session_skills():
            raise ValueError("Session skill not found")
        del _session_skills()[slug]
        if workspace_identity.public_enabled():
            browser_skills.queue_delete(slug)


def render_library():
    st.title("Skills")
    st.caption("Reusable instructions for chats. Skills guide answers; they cannot run code or add tools.")
    st.caption("Custom Skills are saved on this server for its single-user local workspace." if skill_registry.custom_skills_enabled()
               else "Custom Skills are saved in this browser profile, including after the chat session ends.")
    if st.session_state.get("_browser_skill_error"):
        st.error(st.session_state._browser_skill_error)
    skills = catalog()
    for skill in skills.values():
        with st.expander(f"{skill['display_name']} · {'Built-in' if skill['builtin'] else 'Custom'}"):
            st.write(skill["description"])
            st.caption("Auto triggers: " + (", ".join(skill["triggers"]) or "None"))
            st.code(skill["instructions"], language="markdown")
            if not skill["builtin"]:
                with st.form(f"edit_skill_{skill['id']}"):
                    edited = st.text_area("Edit SKILL.md", value=skill["raw"], height=220,
                                          key=f"skill_raw_{skill['id']}")
                    if st.form_submit_button("Save changes"):
                        try:
                            _install(edited, replacing=skill["id"])
                            st.rerun()
                        except ValueError as exc:
                            st.error(str(exc))
                if st.button("Delete skill", key=f"remove_skill_{skill['id']}"):
                    try:
                        _delete(skill["id"])
                        if st.session_state.get("general_skill_selection") == skill["id"]:
                            st.session_state.general_skill_selection = "Auto"
                        if st.session_state.get("document_skill_selection") == skill["id"]:
                            st.session_state.document_skill_selection = "Auto"
                        st.rerun()
                    except (OSError, ValueError) as exc:
                        st.error(str(exc))
    st.subheader("Create a skill")
    with st.form("create_skill"):
        name = st.text_input("Name", max_chars=64)
        description = st.text_input("When should this skill be used?", max_chars=300)
        triggers = st.text_input("Auto trigger phrases (comma separated)", max_chars=500)
        instructions = st.text_area("Instructions", height=180, max_chars=12000)
        if st.form_submit_button("Create skill"):
            try:
                skill = skill_registry.build_skill(name, description, instructions, triggers)
                _install(skill["raw"])
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))
    upload = st.file_uploader("Import a SKILL.md file", type=["md"], key="skill_upload")
    if upload and st.button("Import skill"):
        try:
            if upload.name != "SKILL.md" or upload.size > skill_registry.MAX_SKILL_BYTES:
                raise ValueError("Upload a SKILL.md file smaller than 16 KB")
            _install(upload.getvalue().decode("utf-8"))
            st.rerun()
        except (UnicodeError, ValueError) as exc:
            st.error(str(exc))


def render_picker(key):
    skills = catalog()
    choices = ["Auto"] + list(skills)
    if st.session_state.get(key, "Auto") not in choices:
        st.session_state[key] = "Auto"
    st.selectbox("Skill", choices, format_func=lambda item: "Auto" if item == "Auto" else skills[item]["display_name"],
                 key=key, help="Auto matches trigger phrases; choose a skill to use it explicitly.")
