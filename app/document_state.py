"""Session-owned document state and upload reconciliation."""

import tempfile
from pathlib import Path


def discard_temp_file(file_path: str) -> None:
    """Delete only upload files created in the system temporary directory."""
    if not file_path:
        return
    path = Path(file_path).resolve()
    if path.parent != Path(tempfile.gettempdir()).resolve() or not path.name.startswith("tmp"):
        return
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass


def reset_document_state(state, memory_factory):
    """Forget every result tied to a document when the upload is removed."""
    for document in state.get("multi_docs", []):
        future = document.get("prompt_future")
        if future:
            future.cancel()
        discard_temp_file(document.get("path", ""))
    discard_temp_file(state.get("file_path", ""))
    if state.get("fmm") is not None:
        state["fmm"].clear_all()
    state["doc_ready"] = False
    state["file_path"] = ""
    state["file_bytes"] = b""
    state["doc_name"] = ""
    state["doc_text"] = ""
    state["document_index"] = None
    state["chat"] = []
    state["prompts"] = []
    state["prompts_pending"] = False
    state["multi_docs"] = []
    state["multi_chat"] = []
    state["view_mode"] = "document"
    state["pending"] = {}
    state["quiz_store"] = {}
    state["is_processing"] = False
    state["stop_requested"] = False
    state["_doc_hash"] = ""
    state["_pending_files"] = []
    state["_process_clicked"] = False
    state["memory"] = memory_factory()
    for key in list(state):
        if key.startswith(("quiz_score_", "quiz_result_", "quiz_r_")):
            del state[key]


def retained_documents(documents, uploaded_files):
    """Return processed documents still present in the upload widget."""
    names = {file.name for file in uploaded_files or []}
    return [document for document in documents if document["name"] in names]
