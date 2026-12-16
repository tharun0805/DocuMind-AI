"""Shared identity boundary for the public DocuMind workspace."""

import hashlib
import os
import time
from urllib.parse import urlparse
from urllib.parse import parse_qs

import streamlit as st


def public_enabled():
    return (os.getenv("DOCUMIND_PUBLIC_WORKSPACE", "false").lower() == "true"
            or os.getenv("DOCUMIND_PUBLIC_GENERAL_CHAT", "false").lower() == "true")


def local_enabled():
    return os.getenv("DOCUMIND_ENABLE_GENERAL_WORKSPACE", "false").lower() == "true"


def general_enabled():
    return public_enabled() or local_enabled()


def auth_configured():
    try:
        auth = st.secrets["auth"]
        required = ("redirect_uri", "cookie_secret", "client_id", "client_secret", "server_metadata_url")
        return all(isinstance(auth.get(key), str) and auth[key].strip() for key in required)
    except (KeyError, FileNotFoundError, AttributeError):
        return False


def database_url():
    value = os.getenv("DOCUMIND_DATABASE_URL", "")
    if not value:
        try:
            value = st.secrets.get("DOCUMIND_DATABASE_URL", "")
        except (FileNotFoundError, AttributeError):
            value = ""
    if not isinstance(value, str) or not value.startswith(("postgresql://", "postgres://")):
        return None
    query = parse_qs(urlparse(value).query)
    if query.get("sslmode", [""])[0] not in {"require", "verify-ca", "verify-full"}:
        return None
    return value


def account_id_from_claims(claims):
    """Use the provider's stable subject, never email or a browser-supplied ID."""
    issuer = claims.get("iss") if claims else None
    subject = claims.get("sub") if claims else None
    if not isinstance(issuer, str) or not isinstance(subject, str) or not subject or len(subject) > 255:
        return None
    if issuer == "accounts.google.com":
        issuer = "https://accounts.google.com"
    parsed = urlparse(issuer)
    if parsed.scheme != "https" or not parsed.netloc or parsed.query or parsed.fragment:
        return None
    return hashlib.sha256(f"{issuer}\0{subject}".encode("utf-8")).hexdigest()


def current_account_id():
    if not public_enabled():
        return None
    try:
        if not st.user.is_logged_in:
            return None
        expires = st.user.get("exp")
        if not isinstance(expires, (int, float)) or expires <= time.time():
            return None
        return account_id_from_claims(st.user)
    except (AttributeError, RuntimeError):
        return None


def sync_account_session():
    """Drop browser-session data when the signed-in account changes or signs out."""
    if not public_enabled():
        return
    account_id = current_account_id()
    previous = st.session_state.get("_workspace_account_id", "uninitialized")
    if previous != account_id:
        from app.document_state import discard_temp_file

        paths = [st.session_state.get("file_path", "")]
        paths.extend(doc.get("path", "") for doc in st.session_state.get("multi_docs", []))
        for path in set(paths):
            discard_temp_file(path)
        st.session_state.clear()
        st.session_state["_workspace_account_id"] = account_id


def guard_public_workspace():
    """Render the login gate and return the verified account ID, or None."""
    if not auth_configured() or not database_url():
        st.error("The public workspace is not configured. Set OIDC and PostgreSQL secrets before enabling it.")
        return None
    account_id = current_account_id()
    if account_id:
        if st.session_state.get("_workspace_account_id") != account_id:
            for key in list(st.session_state):
                if key.startswith("general_") or key == "skill_session_catalog":
                    del st.session_state[key]
            st.session_state._workspace_account_id = account_id
        return account_id
    if getattr(st.user, "is_logged_in", False):
        st.warning("Your sign-in has expired or is invalid. Sign out, then sign in again.")
        if st.button("Reset sign-in"):
            st.logout()
        return None
    st.title("Sign in to DocuMind")
    st.write("One account gives you access to chat, documents, knowledge sources, notes, and skills.")
    if st.button("Sign in", type="primary"):
        st.login()
    return None


def render_workspace_navigation():
    """The same mode switch and account control in both chat views."""
    if general_enabled():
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
    if public_enabled():
        if st.button("Sign out", key="workspace_sign_out", use_container_width=True):
            st.logout()
