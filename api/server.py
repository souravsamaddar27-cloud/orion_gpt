"""
FastAPI application for Orion GPT.

Run with:
    cd orion_gpt
    uvicorn api.server:app --reload --port 8000
"""

from __future__ import annotations

import sys
from pathlib import Path

_PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles

from api.schemas import (
    ChatRequest,
    ChatResponse,
    ChunkInfo,
    HealthResponse,
    MessageItem,
    SessionListItem,
    SessionListResponse,
    SessionMessagesResponse,
    SessionRequest,
    StatusResponse,
)
from api.session_store import SessionStore
from api.history_store import HistoryStore
from config import settings
from generation.llm_client import healthcheck

app = FastAPI(title="Orion GPT", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

store = SessionStore()
history = HistoryStore()


@app.get("/api/health", response_model=HealthResponse)
def health():
    return HealthResponse(ollama_ok=healthcheck(), model=settings.LLM_MODEL)


@app.post("/api/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    orch = store.get_or_create(req.session_id)
    resp = orch.ask(req.message)

    # Persist messages to history
    history.add_message(req.session_id, "user", req.message)
    history.add_message(req.session_id, "assistant", resp.answer)
    # Auto-title from first user message
    history.auto_title(req.session_id)

    return ChatResponse(
        answer=resp.answer,
        intent=resp.intent.value,
        topic=resp.topic,
        elapsed_ms=resp.elapsed_ms,
        chunks=[
            ChunkInfo(
                rank=c.rank,
                score=c.score,
                entity_type=c.metadata.get("entity_type", "?"),
                name=c.metadata.get("name", "?"),
            )
            for c in resp.chunks
        ],
    )


@app.post("/api/reset", response_model=StatusResponse)
def reset(req: SessionRequest):
    store.reset(req.session_id)
    return StatusResponse(status="ok")


@app.post("/api/new-chat", response_model=StatusResponse)
def new_chat(req: SessionRequest):
    store.delete(req.session_id)
    return StatusResponse(status="ok")


# ---- SSE Streaming endpoint ----

@app.post("/api/chat/stream")
def chat_stream(req: ChatRequest):
    """
    Stream chat response as Server-Sent Events.

    Emits events matching MedtronicGPT protocol:
      - {"type":"start","messageId":"..."}
      - {"type":"text-delta","delta":"..."}  (per token)
      - {"type":"finish","finishReason":"stop"}
      - [DONE]
    """
    import json
    import uuid

    def event_generator():
        message_id = str(uuid.uuid4())
        orch = store.get_or_create(req.session_id)

        # Emit start event
        yield f"data: {json.dumps({'type': 'start', 'messageId': message_id})}\n\n"

        # Stream tokens
        full_answer = []
        for token in orch.ask_stream(req.message):
            full_answer.append(token)
            yield f"data: {json.dumps({'type': 'text-delta', 'delta': token})}\n\n"

        # Emit finish
        yield f"data: {json.dumps({'type': 'finish', 'finishReason': 'stop'})}\n\n"
        yield "data: [DONE]\n\n"

        # Persist to history after streaming completes
        answer_text = "".join(full_answer)
        history.add_message(req.session_id, "user", req.message)
        history.add_message(req.session_id, "assistant", answer_text)
        history.auto_title(req.session_id)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ---- History / Sidebar endpoints ----

@app.get("/api/sessions", response_model=SessionListResponse)
def list_sessions():
    """List all chat sessions for the sidebar."""
    sessions = history.list_sessions()
    return SessionListResponse(
        sessions=[
            SessionListItem(
                session_id=s.session_id,
                title=s.title,
                created_at=s.created_at,
                updated_at=s.updated_at,
            )
            for s in sessions
        ]
    )


@app.get("/api/sessions/{session_id}", response_model=SessionMessagesResponse)
def get_session(session_id: str):
    """Load all messages for a session (to restore a previous chat)."""
    messages = history.get_messages(session_id)
    sessions = history.list_sessions()
    title = next((s.title for s in sessions if s.session_id == session_id), "Chat")
    return SessionMessagesResponse(
        session_id=session_id,
        title=title,
        messages=[
            MessageItem(role=m.role, content=m.content, timestamp=m.timestamp)
            for m in messages
        ],
    )


@app.delete("/api/sessions/{session_id}", response_model=StatusResponse)
def delete_session(session_id: str):
    """Delete a session and its messages permanently."""
    history.delete_session(session_id)
    store.delete(session_id)
    return StatusResponse(status="ok")


# ---- Static file serving for React frontend (production build) ----

_FRONTEND_DIST = Path(__file__).resolve().parents[1] / "frontend" / "dist"
if _FRONTEND_DIST.exists():
    app.mount("/", StaticFiles(directory=str(_FRONTEND_DIST), html=True), name="frontend")