from collections import deque
from uuid import UUID


class UserMemory:
    def __init__(self, user_id: UUID, max_history: int = 8):
        self.user_id = user_id
        self.max_history = max_history
        self.history: deque = deque(maxlen=max_history)

    def add_turn(self, question: str, answer: str):
        self.history.append({
            "q": question,
            "a": answer[:400],
        })

    def get_context_string(self) -> str:
        if not self.history:
            return ""
        lines = ["### ملخص المحادثة السابقة (للسياق فقط):"]
        for i, turn in enumerate(self.history, 1):
            lines.append(f"[{i}] المريض: {turn['q']}")
            lines.append(f"    ردي: {turn['a'][:200]}...")
        return "\n".join(lines)

    def clear(self):
        self.history.clear()

    @property
    def turn_count(self) -> int:
        return len(self.history)


class MemoryStore:
    def __init__(self):
        self._sessions: dict[UUID, UserMemory] = {}

    def get_or_create(self, user_id: UUID) -> UserMemory:
        if user_id not in self._sessions:
            self._sessions[user_id] = UserMemory(user_id)
        return self._sessions[user_id]

    def delete(self, user_id: UUID):
        self._sessions.pop(user_id, None)


memory_store = MemoryStore()