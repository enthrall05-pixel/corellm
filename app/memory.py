from collections import defaultdict
from typing import Dict, List


class MemoryStore:
    def __init__(self):
        self.sessions: Dict[str, List[dict]] = defaultdict(list)

    def append(self, session_id: str, role: str, content: str) -> None:
        self.sessions[session_id].append({"role": role, "content": content})

    def get(self, session_id: str) -> List[dict]:
        return self.sessions.get(session_id, [])

    def clear(self, session_id: str) -> None:
        self.sessions.pop(session_id, None)

    def trimmed(self, session_id: str, max_history_turns: int) -> List[dict]:
        messages = self.get(session_id)
        if max_history_turns <= 0:
            return messages
        return messages[-(max_history_turns * 2):]

    def list_sessions(self):
        return list(self.sessions.keys())
