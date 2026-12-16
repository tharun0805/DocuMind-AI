"""Shared Skills library editor for General Chat and document chat."""

import streamlit as st

from app import skill_registry, workspace_identity


def _session_skills():
    if "skill_session_catalog" not in st.session_state:
        st.session_state.skill_session_catalog = {}
    return st.session_state.skill_session_catalog


def _account_repo():
    account = workspace_identity.current_account_id()
    dsn = workspace_identity.database_url() if account else None
    if not account or not dsn:
        return None
    from app.workspace_postgres import UserWorkspace
    return UserWorkspace(account, dsn)


def catalog():
    skills = skill_registry.list_skills()
    repo = _account_repo()
    if repo:
        account_skills = {}
        for row in repo.list_skill_files():
            try:
                skill = skill_registry.parse_skill(row["raw"])
                if skill["id"] == row["id"] and skill["id"] not in skills:
                    account_skills[skill["id"]] = skill
            except ValueError:
                continue
        return {**skills, **account_skills}
    return skills if skill_registry.custom_skills_enabled() else {**skills, **_session_skills()}


def select_skill(question, selected="Auto"):
    return skill_registry.select_skill(question, selected, skills=catalog())


def _install(raw, replacing=None):
    repo = _account_repo()
    if repo:
        skill = skill_registry.parse_skill(raw)
        if replacing and skill["id"] != replacing:
            raise ValueError("Keep the skill name unchanged when editing")
        if not replacing and skill["id"] in catalog():
            raise ValueError("A skill with this name already exists")
        repo.save_skill_file(skill["id"], raw, overwrite=bool(replacing))
        return skill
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
    return skill


def _delete(slug):
    repo = _account_repo()
    if repo:
        repo.delete_skill_file(slug)
        return
    if skill_registry.custom_skills_enabled():
        skill_registry.delete_skill(slug)
    else:
        if slug not in _session_skills():
            raise ValueError("Session skill not found")
        del _session_skills()[slug]


def render_library():
    st.title("Skills")
    st.caption("Reusable instructions for chats. Skills guide answers; they cannot run code or add tools.")
    st.caption("Custom skills are saved to your account." if _account_repo()
               else ("Custom skills are saved locally." if skill_registry.custom_skills_enabled()
                     else "Custom skills last only for this browser session."))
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
