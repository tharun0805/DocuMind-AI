"""Per-browser Skill persistence for anonymous public workspaces."""

import uuid
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

from app import skill_registry, workspace_identity


_component = components.declare_component(
    "documind_browser_skills", path=str(Path(__file__).with_name("browser_skill_store"))
)


def _validated_skills(files):
    if not isinstance(files, dict):
        return {}
    catalog = {}
    for slug, raw in list(files.items())[:skill_registry.MAX_SKILLS]:
        if not isinstance(slug, str) or not isinstance(raw, str):
            continue
        try:
            skill = skill_registry.parse_skill(raw)
        except ValueError:
            continue
        if skill["id"] == slug:
            catalog[slug] = skill
    return catalog


def load():
    """Mount once per rerun; sync browser storage into this session when ready."""
    if not workspace_identity.public_enabled():
        return
    pending = st.session_state.get("_browser_skill_command")
    result = _component(command=pending, key="browser_skill_store", default=None)
    if not isinstance(result, dict):
        return
    if result.get("error"):
        st.session_state._browser_skill_error = "Could not save Skills in this browser. Check browser storage settings."
        return
    st.session_state.pop("_browser_skill_error", None)
    files = _validated_skills(result.get("skills"))
    if pending:
        if result.get("ack") == pending["id"]:
            st.session_state.skill_session_catalog = files
            st.session_state.pop("_browser_skill_command", None)
            st.session_state._browser_skills_loaded = True
    elif not st.session_state.get("_browser_skills_loaded"):
        st.session_state.skill_session_catalog = files
        st.session_state._browser_skills_loaded = True


def queue_save(skill):
    st.session_state._browser_skill_command = {
        "id": uuid.uuid4().hex, "op": "save", "slug": skill["id"], "raw": skill["raw"],
    }


def queue_delete(slug):
    st.session_state._browser_skill_command = {
        "id": uuid.uuid4().hex, "op": "delete", "slug": slug,
    }
