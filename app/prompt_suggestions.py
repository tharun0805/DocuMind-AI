"""Fast, document-specific suggested questions without an AI request."""

import re
from collections import Counter
from pathlib import Path


_STOP_WORDS = {
    "about", "after", "also", "among", "because", "before", "between", "could",
    "document", "first", "following", "from", "have", "into", "more", "other",
    "their", "there", "these", "those", "through", "using", "where", "which",
    "while", "with", "would", "your", "page", "table", "figure", "report",
    "information", "results", "summary", "total", "overall", "section",
}


def suggested_questions(text: str, filename: str = "") -> list[str]:
    words = re.findall(r"[A-Za-z][A-Za-z-]{4,}", (text or "")[:30000].lower())
    counts = Counter(word for word in words if word not in _STOP_WORDS)
    terms = [word for word, count in counts.most_common(12) if count >= 2][:2]
    label = re.sub(r"[_-]+", " ", Path(filename).stem).strip()[:50]
    subject = terms[0] if terms else (label or "this document")
    related = terms[1] if len(terms) > 1 else subject
    relationship = (
        f"How does {subject} relate to {related}?"
        if subject != related else f"How is {subject} discussed across the document?"
    )
    return [
        f"What are the main findings about {subject}?",
        f"Which evidence or figures explain {subject}?",
        relationship,
        f"What limitations or next steps concern {related}?",
    ]
