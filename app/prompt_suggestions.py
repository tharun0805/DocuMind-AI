"""Document-grounded questions, refined by the configured AI provider."""

import json
import re
from pathlib import Path


def document_sample(text: str, size: int = 9000) -> str:
    text = text or ""
    if len(text) <= size:
        return text
    n = size // 3
    mid = len(text) // 2
    return text[:n] + "\n[MIDDLE]\n" + text[mid:mid + n] + "\n[END]\n" + text[-n:]


def suggested_questions(text: str, filename: str = "") -> list[str]:
    """Fast fallback based on section headings, never isolated frequent words."""
    headings = []
    for line in (text or "").splitlines()[:350]:
        line = re.sub(r"^\s*\d+(?:\.\d+)*[.)]?\s*", "", line).strip(" .:-\t")
        words = line.split()
        if not 2 <= len(words) <= 9 or len(line) > 85:
            continue
        if line.lower() in {"abstract", "introduction", "conclusion", "references", "background"}:
            continue
        if not re.search(r"[A-Za-z]{3}", line) or line.endswith((".", ",", ";")):
            continue
        if line.lower() not in {h.lower() for h in headings}:
            headings.append(line)
    title = re.sub(r"[_-]+", " ", Path(filename).stem).strip()
    if len(title) > 60:
        title = title[:57].rsplit(" ", 1)[0] + "…"
    first = headings[0] if headings else (title or "this document")
    second = headings[1] if len(headings) > 1 else first
    return [
        f"What does the document say about {first}?",
        f"How does {second} work in this document?",
        f"Which limitations or open questions does {title or 'the document'} identify?",
        f"How can the ideas in {title or 'this document'} be applied?",
    ]


def _parse_questions(raw: str) -> list[str]:
    try:
        data = json.loads(re.search(r"\[[\s\S]*\]", raw).group())
    except (AttributeError, ValueError, TypeError):
        return []
    if not isinstance(data, list):
        return []
    result = []
    for item in data:
        if not isinstance(item, str):
            continue
        q = re.sub(r"\s+", " ", item).strip()
        if 20 <= len(q) <= 150 and q.endswith("?") and q.casefold() not in {v.casefold() for v in result}:
            result.append(q)
    return result[:4] if len(result) >= 4 else []


def tailored_questions(text: str, filename: str = "") -> list[str]:
    """Generate four distinct, specific questions from a document sample."""
    from utils.llm_provider import LLMServiceError, invoke_with_fallback

    prompt = """Read this document sample from {filename}:\n{sample}\n\nReturn ONLY a JSON array of exactly four concise questions. Each question must target a different specific concept, method, result, comparison, or limitation actually stated in the sample. Vary the intent. Avoid generic 'main findings' or keyword-swapped question templates. Do not invent details."""
    try:
        raw = invoke_with_fallback(prompt, {"filename": filename, "sample": document_sample(text)}, temp=0.2)
        return _parse_questions(raw) or suggested_questions(text, filename)
    except LLMServiceError:
        return suggested_questions(text, filename)
