"""General Chat data held only in one Streamlit session."""

import uuid
from datetime import datetime, timezone


MAX_SESSION_MESSAGE_CHARS = 2_000_000
MAX_SESSION_SOURCE_CHARS = 2_000_000


class SessionWorkspace:
    def __init__(self, state):
        self.data = state.setdefault("_workspace_data", {
            "conversations": {}, "messages": {}, "sources": {}, "notes": {}, "usage": {},
        })
        if "message_chars" not in self.data:
            self.data["message_chars"] = sum(
                len(message["content"]) + len(message["citations"])
                for messages in self.data["messages"].values() for message in messages
            )
        if "source_chars" not in self.data:
            self.data["source_chars"] = sum(
                len(source["content"]) for source in self.data["sources"].values()
            )

    @staticmethod
    def _now():
        return datetime.now(timezone.utc)

    def create_conversation(self):
        if len(self.data["conversations"]) >= 50:
            raise ValueError("Session chat limit reached (50 chats)")
        identifier = uuid.uuid4().hex
        now = self._now()
        self.data["conversations"][identifier] = {
            "id": identifier, "title": "New chat", "created_at": now, "updated_at": now,
        }
        self.data["messages"][identifier] = []
        return identifier

    def list_conversations(self, query=""):
        chats = list(self.data["conversations"].values())
        if query:
            term = query[:200].casefold()
            chats = [chat for chat in chats if term in chat["title"].casefold() or any(
                term in message["content"].casefold() for message in self.data["messages"].get(chat["id"], []))]
        return sorted(chats, key=lambda chat: chat["updated_at"], reverse=True)[:50]

    def get_messages(self, conversation_id):
        return list(self.data["messages"].get(conversation_id, []))

    def add_message(self, conversation_id, role, content, citations="{}"):
        if role not in {"user", "assistant"} or conversation_id not in self.data["conversations"]:
            raise ValueError("Invalid chat message")
        if (len(self.data["messages"][conversation_id]) >= 200 or len(content) > 50_000
                or len(citations) > 50_000
                or self.data["message_chars"] + len(content) + len(citations) > MAX_SESSION_MESSAGE_CHARS):
            raise ValueError("Session chat size limit reached")
        now = self._now()
        self.data["messages"][conversation_id].append({
            "id": uuid.uuid4().hex, "role": role, "content": content,
            "citations": citations, "created_at": now,
        })
        self.data["message_chars"] += len(content) + len(citations)
        chat = self.data["conversations"][conversation_id]
        if role == "user" and chat["title"] == "New chat":
            chat["title"] = content[:64].replace("\n", " ")
        chat["updated_at"] = now

    def delete_conversation(self, identifier):
        self.data["conversations"].pop(identifier, None)
        for message in self.data["messages"].pop(identifier, []):
            self.data["message_chars"] -= len(message["content"]) + len(message["citations"])

    def clear_conversations(self):
        count = len(self.data["conversations"])
        self.data["conversations"].clear()
        self.data["messages"].clear()
        self.data["message_chars"] = 0
        return count

    def list_items(self, table):
        if table not in {"sources", "notes"}:
            raise ValueError("Invalid item type")
        return sorted(self.data[table].values(), key=lambda item: item["created_at"], reverse=True)[:100]

    def add_source(self, name, content):
        if not content.strip():
            raise ValueError("No extractable text found in the file")
        if len(self.data["sources"]) >= 100:
            raise ValueError("Knowledge source limit reached")
        stored_content = content[:500_000]
        if self.data["source_chars"] + len(stored_content) > MAX_SESSION_SOURCE_CHARS:
            raise ValueError("Session knowledge size limit reached")
        identifier = uuid.uuid4().hex
        self.data["sources"][identifier] = {"id": identifier, "name": name[:255],
                                             "content": stored_content, "created_at": self._now()}
        self.data["source_chars"] += len(stored_content)
        return identifier

    def add_note(self, content):
        if not content.strip():
            raise ValueError("Note cannot be empty")
        if len(self.data["notes"]) >= 100:
            raise ValueError("Note limit reached")
        identifier = uuid.uuid4().hex
        self.data["notes"][identifier] = {"id": identifier, "content": content.strip()[:1000],
                                           "created_at": self._now()}
        return identifier

    def delete_item(self, table, identifier):
        if table not in {"sources", "notes"}:
            raise ValueError("Invalid item type")
        removed = self.data[table].pop(identifier, None)
        if table == "sources" and removed:
            self.data["source_chars"] -= len(removed["content"])

    def reserve_chat_request(self, daily_limit=50):
        if not 1 <= daily_limit <= 10_000:
            raise ValueError("Invalid daily chat limit")
        today = self._now().date().isoformat()
        usage = self.data["usage"]
        count = usage.get(today, 0)
        if count >= daily_limit:
            raise ValueError("Session chat limit reached for today")
        usage.clear()
        usage[today] = count + 1
        return count + 1
