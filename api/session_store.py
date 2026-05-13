"""
In-memory session store for Orion GPT.

Abstracts session lifecycle so the backend can later swap to Redis or a database
without touching any route handlers.
"""

from __future__ import annotations

from core.orchestrator import Orchestrator


class SessionStore:
    """In-memory session store. Replace internals with Redis/DB later."""

    def __init__(self) -> None:
        self._sessions: dict[str, Orchestrator] = {}

    def get_or_create(self, session_id: str) -> Orchestrator:
        if session_id not in self._sessions:
            self._sessions[session_id] = Orchestrator()
        return self._sessions[session_id]

    def reset(self, session_id: str) -> None:
        if session_id in self._sessions:
            self._sessions[session_id].session.reset()

    def delete(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)

    def exists(self, session_id: str) -> bool:
        return session_id in self._sessions
