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
    """Keep Chat and Documents in the same browser session."""
    if not general_enabled():
        return
    st.caption("DOCUMIND WORKSPACE")
    active = st.session_state.get("workspace", "general")
    general, documents = st.columns(2)
    if general.button("Chat", key=f"workspace_chat_{active}", use_container_width=True,
                      type="primary" if active == "general" else "secondary"):
        st.session_state.workspace = "general"
        st.rerun()
    if documents.button("Documents", key=f"workspace_documents_{active}", use_container_width=True,
                        type="primary" if active == "document" else "secondary"):
        st.session_state.workspace = "document"
        st.rerun()
