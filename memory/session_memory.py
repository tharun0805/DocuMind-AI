from loguru import logger
import re


class SessionMemory:
    def __init__(self):
        self.history = []
        logger.debug("Session memory initialized")

    def add_human_message(self, message: str) -> None:
        self.history.append({"role": "human", "content": message})
        logger.debug(f"Memory: human msg ({len(message)} chars)")

    def add_ai_message(self, message: str) -> None:
        self.history.append({"role": "assistant", "content": message})
        logger.debug(f"Memory: ai msg ({len(message)} chars)")

    def get_history(self) -> list[dict]:
        return self.history

    def get_history_as_text(self, question: str = "") -> str:
        if not self.history:
            return ""
        recent = self.history[-8:]
        older = self.history[:-8]
        terms = {word for word in re.findall(r"[a-z0-9]{3,}", question.lower())
                 if word not in {"what", "how", "why", "that", "this", "does", "about", "more"}}
        older_turns = [older[i:i + 2] for i in range(0, len(older), 2)]
        def overlap(turn):
            words = set(re.findall(r"[a-z0-9]{3,}", " ".join(msg["content"] for msg in turn).lower()))
            return len(terms & words)
        ranked = sorted(enumerate(older_turns), key=lambda item: overlap(item[1]), reverse=True)
        relevant_indexes = sorted(i for i, turn in ranked[:2] if overlap(turn))
        lines = []
        for msg in [msg for i in relevant_indexes for msg in older_turns[i]] + recent:
            role = "Human" if msg["role"] == "human" else "Assistant"
            content = msg["content"][:700]
            lines.append(f"{role}: {content}")
        return "\n".join(lines)[-6500:]

    def clear(self) -> None:
        self.history = []
        logger.info("Session memory cleared")

    def is_empty(self) -> bool:
        return len(self.history) == 0
