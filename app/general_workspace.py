"""Chat-first local workspace for Streamlit."""

import json
import os
from html import escape

import streamlit as st

from app import general_service as service
from app import skills_ui
from app import workspace_identity
from app.session_workspace import SessionWorkspace


STYLE = """<style>
.stApp {background:#050c17!important;color:#e8eef7!important}
section[data-testid="stSidebar"] {background:#070e19!important;border-right:1px solid #1d2b3d!important}
div[data-testid="stMainBlockContainer"] {max-width:1100px!important;padding-top:2rem!important}
.dm-general-hero {text-align:center;padding:9vh 0 2rem}
.dm-general-hero h1 {font-size:2.6rem;letter-spacing:-.04em;margin:.5rem 0}
.dm-general-hero p {color:#a9b9cd;font-size:1.05rem}
.dm-eyebrow {color:#26d3f0;font-weight:700;letter-spacing:.15em;font-size:.75rem;text-transform:uppercase}
.dm-toolbar {border-bottom:1px solid #1d2b3d;padding-bottom:1rem;margin-bottom:1.5rem}
div[data-testid="stChatMessage"] {background:#101b2b;border:1px solid #25354a;border-radius:16px;padding:1rem}
div[data-testid="stChatInput"] {border:1px solid #3a526b;border-radius:20px}
.dm-citation {font-size:.85rem;color:#a9b9cd}
</style>"""


def _repo():
    return SessionWorkspace(st.session_state)


def _initialize():
    _repo()
    defaults = {"general_chat_id": None, "general_page": "chat", "general_provider": "Auto",
                "general_web": False, "general_mode": "Auto", "general_audience": "General",
                "general_depth": "Balanced",
                "general_skill_selection": "Auto"}
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _new_chat():
    st.session_state.general_chat_id = None


def _open_saved_chat(identifier):
    st.session_state.general_chat_id = identifier
    st.session_state.general_page = "chat"


def _sidebar():
    with st.sidebar:
        st.markdown("### DocuMind AI")
        workspace_identity.render_workspace_navigation()
        if st.button("＋ New chat", use_container_width=True, type="primary"):
            _new_chat()
            st.session_state.general_page = "chat"
            st.rerun()
        st.caption("Chats, sources, and notes last for this session. Skills are saved separately.")
        query = st.text_input("Search chats", placeholder="Search conversations")
        c1, c2 = st.columns(2)
        if c1.button("Knowledge sources", use_container_width=True):
            st.session_state.general_page = "sources"
            st.rerun()
        if c2.button("Memory & notes", use_container_width=True):
            st.session_state.general_page = "notes"
            st.rerun()
        if st.button("Skills", use_container_width=True):
            st.session_state.general_page = "skills"
            st.rerun()
        st.toggle("Web search", key="general_web", help="Keyless search; availability depends on public search services")
        st.caption("CHATS THIS SESSION")
        for chat in _repo().list_conversations(query)[:50]:
            col, remove = st.columns([5, 1])
            col.button(chat["title"], key=f"chat_{chat['id']}", use_container_width=True,
                       on_click=_open_saved_chat, args=(chat["id"],))
            if remove.button("×", key=f"delete_chat_{chat['id']}", help="Delete chat"):
                _repo().delete_conversation(chat["id"])
                if st.session_state.general_chat_id == chat["id"]:
                    st.session_state.general_chat_id = None
                st.rerun()
        if _repo().list_conversations():
            with st.popover("Delete all session chats", use_container_width=True):
                st.warning("Deletes this session's conversations and messages. Sources and notes remain.")
                if st.button("Confirm: delete all chats", type="primary"):
                    _repo().clear_conversations()
                    _new_chat()
                    st.rerun()
        st.divider()
        st.selectbox("Provider", ["Auto", "Groq", "Gemini"], key="general_provider")
        if workspace_identity.public_enabled():
            with st.popover("Delete saved skills and old account data", use_container_width=True):
                st.warning("Permanently deletes your saved skills and data from earlier versions.")
                if st.button("Confirm: delete saved account data", type="primary"):
                    from app.workspace_postgres import UserWorkspace
                    UserWorkspace(workspace_identity.current_account_id(), workspace_identity.database_url()).delete_all_data()
                    st.rerun()


def _sources_page():
    st.title("Knowledge sources")
    st.caption("Upload files to make their text available to general chat. Each answer shows its supporting passages.")
    uploads = st.file_uploader("Add files", type=["pdf", "docx", "pptx", "xlsx", "csv", "txt"],
                               accept_multiple_files=True, key="knowledge_uploads")
    if uploads and st.button("Connect files", type="primary"):
        for upload in uploads:
            try:
                content = service.extract_upload(upload)
                _repo().add_source(upload.name, content)
                st.success(f"Connected {upload.name}")
            except Exception as exc:
                st.error(f"{upload.name}: {exc}")
    for item in _repo().list_items("sources"):
        col, remove = st.columns([7, 1])
        col.write(f"**{item['name']}** · {len(item['content']):,} characters")
        if remove.button("Remove", key=f"source_{item['id']}"):
            _repo().delete_item("sources", item["id"])
            st.rerun()
    if st.button("← Back to chat"):
        st.session_state.general_page = "chat"
        st.rerun()


def _notes_page():
    st.title("Memory & notes")
    st.caption("Session notes can inform future answers. Add only information you want included in prompts.")
    with st.form("note_form", clear_on_submit=True):
        content = st.text_area("New note", max_chars=1000)
        if st.form_submit_button("Save note") and content.strip():
            _repo().add_note(content)
            st.rerun()
    for note in _repo().list_items("notes"):
        col, remove = st.columns([7, 1])
        col.write(note["content"])
        if remove.button("Remove", key=f"note_{note['id']}"):
            _repo().delete_item("notes", note["id"])
            st.rerun()
    if st.button("← Back to chat"):
        st.session_state.general_page = "chat"
        st.rerun()


def _skills_page():
    skills_ui.render_library()
    if st.button("Back to chat", key="skills_back"):
        st.session_state.general_page = "chat"
        st.rerun()


def _settings():
    with st.popover("＋ Tools & response settings", use_container_width=True):
        st.write(f"Knowledge sources: {len(_repo().list_items('sources'))}")
        if st.button("Manage knowledge sources"):
            st.session_state.general_page = "sources"
            st.rerun()
        st.caption("Web search is controlled from the sidebar.")
        skills_ui.render_picker("general_skill_selection")
        if st.button("Manage skills", key="manage_skills"):
            st.session_state.general_page = "skills"
            st.rerun()
        st.selectbox("Mode", ["Auto", "Explain", "Draft", "Analyze", "Summarize"], key="general_mode")
        st.selectbox("Audience", ["General", "Beginner", "Expert", "Executive"], key="general_audience")
        st.radio("Depth", ["Fast", "Balanced", "Comprehensive"], key="general_depth", horizontal=True)
        st.caption("Prompt library")
        for label, prompt in service.PROMPTS.items():
            if st.button(label, key=f"prompt_{label}"):
                st.session_state.general_prefill = prompt
                st.rerun()


def _chat_page():
    identifier = st.session_state.general_chat_id
    messages = _repo().get_messages(identifier) if identifier else []
    error = st.session_state.pop("general_error", None)
    if error:
        st.error(error)
    top, tools = st.columns([4, 2])
    title = next((c["title"] for c in _repo().list_conversations() if c["id"] == identifier), "New chat")
    location = "This session"
    top.markdown(f"<div class='dm-toolbar'><span class='dm-eyebrow'>{location}</span><br><strong>{escape(title)}</strong></div>", unsafe_allow_html=True)
    with tools:
        _settings()
    if not messages:
        st.markdown("<div class='dm-general-hero'><span class='dm-eyebrow'>◈ DocuMind AI</span><h1>How can I help?</h1><p>Start a conversation, or connect knowledge sources for cited answers.</p></div>", unsafe_allow_html=True)
        columns = st.columns(2)
        for index, (label, prompt) in enumerate(service.PROMPTS.items()):
            with columns[index % 2]:
                if st.button(label, use_container_width=True, key=f"suggest_{index}"):
                    if label == "Connect knowledge":
                        st.session_state.general_page = "sources"
                    elif label == "Research the web":
                        st.session_state.general_web = True
                        st.session_state.general_prefill = prompt
                    else:
                        st.session_state.general_prefill = prompt
                    st.rerun()
    for message in messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant":
                citation = json.loads(message["citations"])
                if citation.get("skill"):
                    st.caption(f"Skill: {citation['skill']}")
                if citation.get("knowledge") or citation.get("web"):
                    with st.expander("Sources"):
                        for item in citation.get("knowledge", []):
                            st.markdown(f"**[{item['label']}] {escape(item['name'])}**")
                            st.caption(item["text"][:500])
                        for item in citation.get("web", []):
                            url = item["url"]
                            if url.startswith("https://"):
                                st.link_button(f"[{item['label']}] {item['title']}", url)
    if st.session_state.get("general_prefill"):
        st.session_state.general_chat_input = st.session_state.general_prefill
        st.session_state.general_prefill = None
    question = st.chat_input("Message DocuMind", key="general_chat_input")
    if question:
        if workspace_identity.public_enabled():
            try:
                limit = int(os.getenv("DOCUMIND_DAILY_CHAT_LIMIT", "50"))
                _repo().reserve_chat_request(limit)
            except ValueError as exc:
                st.error(str(exc))
                return
        skill = skills_ui.select_skill(question, st.session_state.general_skill_selection)
        history = list(messages)
        try:
            if not identifier:
                identifier = _repo().create_conversation()
                st.session_state.general_chat_id = identifier
            _repo().add_message(identifier, "user", question)
        except ValueError as exc:
            st.error(str(exc))
            return
        try:
            with st.spinner("Thinking…"):
                response, citations = service.answer(
                    question, history, _repo().list_items("sources"), _repo().list_items("notes"),
                    provider=st.session_state.general_provider,
                    mode=st.session_state.general_mode,
                    audience=st.session_state.general_audience,
                    depth=st.session_state.general_depth,
                    use_web=st.session_state.general_web,
                    skill=skill,
                )
            citations["skill"] = skill["display_name"] if skill else None
            _repo().add_message(identifier, "assistant", response, json.dumps(citations))
        except Exception as exc:
            st.session_state.general_error = str(exc)
        st.rerun()


def render():
    st.markdown(STYLE, unsafe_allow_html=True)
    if workspace_identity.public_enabled() and not workspace_identity.guard_public_workspace():
        return
    try:
        _initialize()
    except Exception:
        st.error("General Chat storage is unavailable. Please try again later.")
        return
    _sidebar()
    page = st.session_state.general_page
    if page == "sources":
        _sources_page()
    elif page == "notes":
        _notes_page()
    elif page == "skills":
        _skills_page()
    else:
        _chat_page()
