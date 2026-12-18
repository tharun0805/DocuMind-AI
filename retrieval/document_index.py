"""Indexes owned by one uploaded document, never shared between user sessions."""

import re
import threading

from loguru import logger
from rank_bm25 import BM25Okapi

from embeddings.embedding_model import get_embedding_model
from retrieval.hybrid_retriever import reciprocal_rank_fusion


def _tokens(text: str) -> list[str]:
    """Use the same word boundaries for indexed text and user questions."""
    return re.findall(r"\b\w+\b", text.casefold())


class DocumentIndex:
    def __init__(self, chunks: list[str], enable_vector: bool = True):
        self.chunks = list(chunks)
        self.enable_vector = enable_vector
        self._tokens = [_tokens(chunk) for chunk in chunks]
        self._bm25 = BM25Okapi(self._tokens) if chunks else None
        self._vector = None
        self._lock = threading.Lock()
        self._build_started = False

    def start_vector_build(self) -> None:
        if not self.enable_vector or not self.chunks:
            return
        with self._lock:
            if self._build_started:
                return
            self._build_started = True

        def build():
            try:
                from langchain_community.vectorstores import FAISS

                vector = FAISS.from_texts(self.chunks, get_embedding_model())
                with self._lock:
                    self._vector = vector
            except Exception as exc:
                logger.warning(f"Document vector build failed: {exc}")

        threading.Thread(target=build, daemon=True).start()

    def search(self, query: str, k: int = 12) -> list[str]:
        with self._lock:
            vector = self._vector
        vector_results = []
        if vector is not None:
            try:
                vector_results = [doc.page_content for doc in vector.similarity_search(query, k=k)]
            except Exception as exc:
                logger.warning(f"Document vector search failed: {exc}")

        bm25_results = []
        if self._bm25 is not None:
            query_tokens = _tokens(query)
            scores = self._bm25.get_scores(query_tokens)
            top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
            bm25_results = [
                self.chunks[i] for i in top_indices
                if any(token in self._tokens[i] for token in query_tokens)
            ][:k]

        return reciprocal_rank_fusion(vector_results, bm25_results)[:k]
