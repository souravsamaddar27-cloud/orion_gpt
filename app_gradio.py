"""
Gradio chat UI for Orion GPT with sidebar chat history.

Run:
    1. Start the API:   uvicorn api.server:app --reload --port 8000
    2. Start the UI:    python app_gradio.py
"""

from __future__ import annotations

import uuid

import gradio as gr
import httpx

API_BASE = "http://localhost:8000"


# ---------------------------------------------------------------------------
# State management
# ---------------------------------------------------------------------------

def _new_session_id() -> str:
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# API helpers
# ---------------------------------------------------------------------------

def _api_chat(session_id: str, message: str) -> dict:
    r = httpx.post(
        f"{API_BASE}/api/chat",
        json={"session_id": session_id, "message": message},
        timeout=180,
    )
    r.raise_for_status()
    return r.json()


def _api_list_sessions() -> list[dict]:
    try:
        r = httpx.get(f"{API_BASE}/api/sessions", timeout=10)
        r.raise_for_status()
        return r.json()["sessions"]
    except httpx.HTTPError:
        return []


def _api_get_session(session_id: str) -> dict:
    r = httpx.get(f"{API_BASE}/api/sessions/{session_id}", timeout=10)
    r.raise_for_status()
    return r.json()


def _api_delete_session(session_id: str) -> None:
    try:
        httpx.delete(f"{API_BASE}/api/sessions/{session_id}", timeout=10)
    except httpx.HTTPError:
        pass


def _api_health() -> dict:
    try:
        r = httpx.get(f"{API_BASE}/api/health", timeout=10)
        r.raise_for_status()
        return r.json()
    except httpx.HTTPError:
        return {"ollama_ok": False, "model": "unreachable"}


# ---------------------------------------------------------------------------
# Gradio event handlers
# ---------------------------------------------------------------------------

def respond(message: str, history: list[dict], session_id: str):
    """Send message, get response, update history."""
    if not message.strip():
        return history, "", session_id

    history = history + [{"role": "user", "content": message}]

    try:
        data = _api_chat(session_id, message)
        answer = data["answer"]
        meta_parts = []
        if data.get("topic"):
            meta_parts.append(f"Topic: {data['topic']}")
        if data.get("elapsed_ms"):
            meta_parts.append(f"{data['elapsed_ms']}ms")
        if meta_parts:
            answer += f"\n\n---\n*{' | '.join(meta_parts)}*"
    except httpx.HTTPError as e:
        answer = f"**Error**: Could not reach the API server.\n\n`{e}`"
    except Exception as e:
        answer = f"**Error**: {e}"

    history = history + [{"role": "assistant", "content": answer}]
    return history, "", session_id


def new_chat():
    """Start a fresh chat session."""
    new_id = _new_session_id()
    return [], "", new_id, _build_sidebar_html()


def load_session(session_id: str):
    """Load a previous chat session into the chatbot."""
    if not session_id:
        return [], session_id, _build_sidebar_html()
    try:
        data = _api_get_session(session_id)
        history = [
            {"role": m["role"], "content": m["content"]}
            for m in data["messages"]
        ]
        return history, session_id, _build_sidebar_html()
    except Exception:
        return [], session_id, _build_sidebar_html()


def delete_chat(session_id_to_delete: str, current_session_id: str):
    """Delete a session from history."""
    if session_id_to_delete:
        _api_delete_session(session_id_to_delete)
    # If we deleted the active session, start a new one
    if session_id_to_delete == current_session_id:
        new_id = _new_session_id()
        return [], new_id, _build_sidebar_html()
    return gr.update(), current_session_id, _build_sidebar_html()


def refresh_sidebar():
    """Refresh the sidebar session list."""
    return _build_sidebar_html()


def _build_sidebar_html() -> str:
    """Build HTML for the sidebar session list."""
    sessions = _api_list_sessions()
    if not sessions:
        return "<p style='color: #888; padding: 10px;'>No previous chats</p>"

    html_parts = []
    for s in sessions[:20]:  # Show last 20 chats
        title = s["title"]
        sid = s["session_id"]
        html_parts.append(
            f'<div style="padding: 8px 12px; margin: 2px 0; border-radius: 6px; '
            f'cursor: pointer; overflow: hidden; text-overflow: ellipsis; '
            f'white-space: nowrap; font-size: 14px;" '
            f'title="{title}">'
            f'{title}<br>'
            f'<small style="color: #888;">{sid[:8]}...</small>'
            f'</div>'
        )
    return "\n".join(html_parts)


def check_health() -> str:
    data = _api_health()
    if data["ollama_ok"]:
        return f"✅ Connected — Model: `{data['model']}`"
    return f"❌ LLM unreachable — Model: `{data['model']}`"


# ---------------------------------------------------------------------------
# UI Layout
# ---------------------------------------------------------------------------

with gr.Blocks(title="Orion GPT", css="""
    #sidebar { border-right: 1px solid #ddd; min-height: 600px; }
    #sidebar-list { max-height: 500px; overflow-y: auto; }
""") as demo:

    # Session state
    session_id_state = gr.State(_new_session_id())

    with gr.Row():
        # ---- Sidebar (left) ----
        with gr.Column(scale=1, elem_id="sidebar"):
            gr.Markdown("### 💬 Chats")
            new_chat_btn = gr.Button("+ New Chat", variant="primary", size="sm")
            refresh_btn = gr.Button("🔄 Refresh", size="sm")
            sidebar_html = gr.HTML(value=_build_sidebar_html, elem_id="sidebar-list")

            gr.Markdown("---")
            gr.Markdown("**Load a chat:**")
            load_session_id = gr.Textbox(
                placeholder="Paste session ID...",
                show_label=False,
                scale=1,
            )
            load_btn = gr.Button("Load", size="sm")

            gr.Markdown("**Delete a chat:**")
            delete_session_id = gr.Textbox(
                placeholder="Paste session ID to delete...",
                show_label=False,
            )
            delete_btn = gr.Button("🗑️ Delete", size="sm", variant="stop")

        # ---- Main chat area (right) ----
        with gr.Column(scale=3):
            gr.Markdown("# 🔮 Orion GPT")
            with gr.Row():
                health_btn = gr.Button("Check Status", size="sm")
                health_display = gr.Markdown("")

            chatbot = gr.Chatbot(height=480, placeholder="Start a conversation...")

            with gr.Row():
                msg = gr.Textbox(
                    placeholder="Ask about the Orion platform...",
                    show_label=False,
                    scale=9,
                    container=False,
                )
                send_btn = gr.Button("Send", variant="primary", scale=1)

    # ---- Wire events ----
    msg.submit(respond, [msg, chatbot, session_id_state], [chatbot, msg, session_id_state])
    send_btn.click(respond, [msg, chatbot, session_id_state], [chatbot, msg, session_id_state])

    new_chat_btn.click(new_chat, outputs=[chatbot, msg, session_id_state, sidebar_html])
    refresh_btn.click(refresh_sidebar, outputs=[sidebar_html])
    load_btn.click(load_session, [load_session_id], [chatbot, session_id_state, sidebar_html])
    delete_btn.click(
        delete_chat,
        [delete_session_id, session_id_state],
        [chatbot, session_id_state, sidebar_html],
    )
    health_btn.click(check_health, outputs=health_display)


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, theme=gr.themes.Soft())