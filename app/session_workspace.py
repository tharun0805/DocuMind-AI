"""General Chat data held only in one Streamlit session."""

import uuid
from datetime import datetime, timezone


class SessionWorkspace:
    def __init__(self, state):
        self.data = state.setdefault("_workspace_data", {
            "conversations": {}, "messages": {}, "sources": {}, "notes": {}, "usage": {},
        })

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
        if len(self.data["messages"][conversation_id]) >= 200 or len(content) > 50_000:
            raise ValueError("Session chat size limit reached")
        now = self._now()
        self.data["messages"][conversation_id].append({
            "id": uuid.uuid4().hex, "role": role, "content": content,
            "citations": citations, "created_at": now,
        })
        chat = self.data["conversations"][conversation_id]
        if role == "user" and chat["title"] == "New chat":
            chat["title"] = content[:64].replace("\n", " ")
        chat["updated_at"] = now

    def delete_conversation(self, identifier):
        self.data["conversations"].pop(identifier, None)
        self.data["messages"].pop(identifier, None)

    def clear_conversations(self):
        count = len(self.data["conversations"])
        self.data["conversations"].clear()
        self.data["messages"].clear()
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
        identifier = uuid.uuid4().hex
        self.data["sources"][identifier] = {"id": identifier, "name": name[:255],
                                             "content": content[:500_000], "created_at": self._now()}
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
        self.data[table].pop(identifier, None)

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
