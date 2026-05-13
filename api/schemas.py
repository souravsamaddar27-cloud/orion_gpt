"""
Pydantic request/response models for the Orion GPT API.

These schemas define the API contract. Both Gradio (Phase 1) and React (Phase 2)
frontends consume these same JSON shapes — change nothing when swapping UIs.
"""

from __future__ import annotations

from pydantic import BaseModel


# ---------------------------------------------------------------------------
# Requests
# ---------------------------------------------------------------------------

class ChatRequest(BaseModel):
    session_id: str
    message: str


class SessionRequest(BaseModel):
    session_id: str


# ---------------------------------------------------------------------------
# Responses
# ---------------------------------------------------------------------------

class ChunkInfo(BaseModel):
    rank: int
    score: float
    entity_type: str
    name: str


class ChatResponse(BaseModel):
    answer: str
    intent: str
    topic: str | None
    elapsed_ms: int
    chunks: list[ChunkInfo]


class HealthResponse(BaseModel):
    ollama_ok: bool
    model: str


class StatusResponse(BaseModel):
    status: str


class SessionListItem(BaseModel):
    session_id: str
    title: str
    created_at: float
    updated_at: float


class SessionListResponse(BaseModel):
    sessions: list[SessionListItem]


class MessageItem(BaseModel):
    role: str
    content: str
    timestamp: float


class SessionMessagesResponse(BaseModel):
    session_id: str
    title: str
    messages: list[MessageItem]