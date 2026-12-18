"""Session-only workspace rollout flags and shared navigation."""

import os

import streamlit as st


def public_enabled():
    """Enable anonymous public mode with a per-session request allowance."""
    return (os.getenv("DOCUMIND_PUBLIC_WORKSPACE", "false").lower() == "true"
            or os.getenv("DOCUMIND_PUBLIC_GENERAL_CHAT", "false").lower() == "true")


def general_enabled():
    return (public_enabled()
            or os.getenv("DOCUMIND_ENABLE_GENERAL_WORKSPACE", "false").lower() == "true")


def render_workspace_navigation():
    """Navigate without resetting the active chat or uploaded documents."""
    st.caption("DOCUMIND WORKSPACE")
    active = st.session_state.get("workspace", "document")
    choices = []
    if general_enabled():
        choices.append(("Chat", "general", "chat"))
    choices.append(("Documents", "document", "documents"))
    # Evaluations can call a paid provider. Keep this page out of public mode.
    if not public_enabled():
        choices.append(("Evaluation", "evaluation", "evaluation"))
    for column, (label, target, key) in zip(st.columns(len(choices)), choices):
        if column.button(label, key=f"workspace_{key}_{active}", use_container_width=True,
                         type="primary" if active == target else "secondary"):
            st.session_state.workspace = target
            st.rerun()
