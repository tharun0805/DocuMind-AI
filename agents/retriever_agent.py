from loguru import logger


def retrieve_context(question: str, k: int = 8, document_index=None) -> str:
    """Increased k from 6→8 for richer context on book-type documents."""
    try:
        chunks  = document_index.search(question, k=k) if document_index is not None else []
        context = "\n\n---\n\n".join(chunks) if chunks else ""
        logger.debug(f"Retrieved {len(chunks)} chunks")
        return context
    except Exception as e:
        logger.error(f"Retrieval error: {e}")
        return ""
