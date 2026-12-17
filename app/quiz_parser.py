"""Parse model-generated quiz questions without depending on one text layout."""

import json
import random
import re


def _normalized(text: str) -> str:
    return " ".join(text.casefold().split())


def _grounded(record: dict, question: str, correct: str, options: list[str], source_text: str) -> bool:
    source = _normalized(source_text)
    evidence = _normalized(str(record.get("evidence") or "").strip().strip('"“”'))
    if not evidence or len(evidence) < 8 or evidence not in source:
        return False
    if not re.search(rf"(?<!\w){re.escape(_normalized(correct))}(?!\w)", evidence):
        return False
    # A model must not invent document structure from sampled excerpts.
    for reference in re.findall(
        r"\b(?:first|second|third|fourth|fifth|[1-9](?:st|nd|rd|th)?)\s+"
        r"(?:table|section|page|sheet|figure|chart)\b", question.casefold()
    ):
        if reference not in source:
            return False
    if re.search(r"\b(?:every|each|all|multiple|other|another)\s+tables?\b", question.casefold()):
        return False
    for quoted in re.findall(r"['\"“]([^'\"”]{2,})['\"”]", question):
        if _normalized(quoted) not in source:
            return False
    for number in re.findall(r"(?<!\w)\d+(?:\.\d+)?(?!\w)", question):
        if not re.search(rf"(?<!\w){re.escape(number)}(?!\w)", source):
            return False
    source_words = set(re.findall(r"[a-z]+", source))
    for option in options:
        word = option.casefold()
        if (re.fullmatch(r"[a-z]{3,}", word) and word not in source_words
                and any(word in source_word and len(source_word) > len(word)
                        for source_word in source_words)):
            return False
    return True


def parse_quiz(raw: str, limit: int = 5, source_text: str | None = None) -> list[dict]:
    if not raw or not raw.strip():
        return []
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.IGNORECASE)
    records = []
    try:
        start = min((i for i in (text.find("["), text.find("{")) if i >= 0), default=-1)
        if start >= 0:
            data = json.loads(text[start:])
            records = data.get("questions", []) if isinstance(data, dict) else data
    except (ValueError, TypeError):
        pass

    if not records:
        for block in re.split(r"(?=^\s*Q\s*:)", text, flags=re.MULTILINE | re.IGNORECASE):
            fields = dict(re.findall(r"^\s*(Q|CORRECT|WRONG[123]|EVIDENCE)\s*:\s*(.+)$", block, flags=re.MULTILINE | re.IGNORECASE))
            if fields:
                fields = {key.upper(): value.strip() for key, value in fields.items()}
                records.append({
                    "question": fields.get("Q", ""),
                    "correct": fields.get("CORRECT", ""),
                    "wrong": [fields.get(f"WRONG{i}", "") for i in range(1, 4)],
                    "evidence": fields.get("EVIDENCE", ""),
                })

    questions = []
    for record in records if isinstance(records, list) else []:
        if not isinstance(record, dict):
            continue
        question = str(record.get("question") or record.get("q") or "").strip()
        correct = str(record.get("correct") or record.get("answer") or "").strip()
        wrong = record.get("wrong") or record.get("wrong_options") or []
        if isinstance(wrong, str):
            wrong = [wrong]
        if not wrong and isinstance(record.get("options"), list):
            wrong = [option for option in record["options"] if str(option).strip().casefold() != correct.casefold()]
        options = [correct] + [str(option).strip() for option in wrong]
        options = list(dict.fromkeys(option for option in options if option))
        if not question or len(options) != 4 or correct not in options:
            continue
        if any(phrase in question.casefold() for phrase in ("what is the title", "who wrote", "who is the author")):
            continue
        if source_text is not None and not _grounded(record, question, correct, options, source_text):
            continue
        random.shuffle(options)
        labels = "ABCD"
        questions.append({
            "question": question,
            "options": list(zip(labels, options)),
            "answer": labels[options.index(correct)],
        })
        if len(questions) == limit:
            break
    return questions
