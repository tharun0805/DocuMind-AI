from loguru import logger


def contextualize_query(question: str, history: list[dict] | None = None) -> str:
    """Carry the last topic into short or referential follow-up searches."""
    history = history or []
    words = question.lower().split()
    referential = any(word in words for word in ("it", "they", "them", "that", "those", "this", "he", "she"))
    referential = referential or any(phrase in question.lower() for phrase in ("what about", "tell me more", "elaborate", "why is that", "how so"))
    if not (referential or len(words) <= 4):
        return question
    vague = {"more difficult", "go deeper", "tell me more", "explain more", "show evidence", "explain simply"}
    previous = next((m["content"] for m in reversed(history)
                     if m.get("role") == "human" and m.get("content")
                     and m["content"].strip().lower() not in vague), "")
    return f"{previous}\nFollow-up: {question}" if previous else question


def retrieve_context(question: str, k: int = 8, document_index=None) -> str:
    """Increased k from 6→8 for richer context on book-type documents."""
    try:
        chunks  = document_index.search(question, k=k) if document_index is not None else []
        context = "\n\n---\n\n".join(chunks) if chunks else ""
        logger.debug(f"Retrieved {len(chunks)} chunks")
        return context
    except Exception as e:
        logger.error(f"Retrieval error: {type(e).__name__}")
        return ""
