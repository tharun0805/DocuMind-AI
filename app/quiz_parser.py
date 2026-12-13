"""Parse model-generated quiz questions without depending on one text layout."""

import json
import random
import re


def parse_quiz(raw: str, limit: int = 5) -> list[dict]:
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
            fields = dict(re.findall(r"^\s*(Q|CORRECT|WRONG[123])\s*:\s*(.+)$", block, flags=re.MULTILINE | re.IGNORECASE))
            if fields:
                fields = {key.upper(): value.strip() for key, value in fields.items()}
                records.append({
                    "question": fields.get("Q", ""),
                    "correct": fields.get("CORRECT", ""),
                    "wrong": [fields.get(f"WRONG{i}", "") for i in range(1, 4)],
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
