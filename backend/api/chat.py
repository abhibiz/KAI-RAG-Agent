import json
from typing import List

from flask import Blueprint, Response, current_app, jsonify, request

from backend.config import load_settings
from backend.observability import span
from backend.services.llm_service import LLMService
from backend.services.retrieval_service import RetrievalService
from backend.storage.sqlite_repo import SQLiteRepo


chat_bp = Blueprint("chat", __name__)


def _repo() -> SQLiteRepo:
    return current_app.config["REPO"]


def _citation_payload(items: List[dict]) -> List[dict]:
    out = []
    for i, item in enumerate(items, start=1):
        out.append(
            {
                "id": i,
                "file_name": item.get("file_name"),
                "sheet_name": item.get("sheet_name"),
                "row_index": item.get("row_index"),
                "score": item.get("score", 0),
            }
        )
    return out


def _build_retrieval_query(query: str, recent_history: List[dict]) -> str:
    prev_user_turns = [
        m.get("content", "").strip()
        for m in recent_history
        if m.get("role") == "user" and m.get("content")
    ]
    intent_window = prev_user_turns[-4:]
    if not intent_window:
        return query
    intent_block = "\n".join([f"- {turn}" for turn in intent_window])
    return (
        "Conversation intent context:\n"
        f"{intent_block}\n"
        f"Current question:\n- {query}"
    )


@chat_bp.post("/chat")
def chat():
    body = request.get_json(silent=True) or {}
    query = (body.get("query") or "").strip()
    stream = bool(body.get("stream"))
    session_id = (body.get("session_id") or "").strip() or None
    if not query:
        return jsonify({"error": "query is required"}), 400

    repo = _repo()
    session_id = repo.ensure_session(session_id=session_id, title="GemAI Chat")
    settings = load_settings()
    retriever = RetrievalService(repo)
    llm = LLMService()

    with span("chat_request", {"stream": stream, "session_id": session_id}):
        repo.append_message(session_id, "user", query)
        recent_history = repo.get_recent_messages(session_id, limit=12)
        memory_summary = repo.get_summary(session_id)
        retrieval_query = _build_retrieval_query(
            f"{memory_summary}\n{query}" if memory_summary else query,
            recent_history,
        )
        contexts = retriever.search(retrieval_query, top_k=settings.max_context_chunks)
        citations = _citation_payload(contexts)

        if stream:
            def _gen():
                yield f"data: {json.dumps({'type': 'session', 'session_id': session_id})}\n\n"
                answer_parts = []
                for chunk in llm.stream(query, contexts, history=recent_history, memory_summary=memory_summary):
                    try:
                        payload = json.loads(chunk.replace("data: ", "").strip())
                        if payload.get("type") == "token":
                            answer_parts.append(payload.get("text", ""))
                    except Exception:
                        pass
                    yield chunk
                answer = "".join(answer_parts).strip()
                if answer:
                    repo.append_message(session_id, "assistant", answer)
                    msg_count = repo.count_messages(session_id)
                    if msg_count % 6 == 0:
                        updated_summary = llm.summarize_memory(
                            repo.get_summary(session_id),
                            repo.get_recent_messages(session_id, limit=18),
                        )
                        if updated_summary:
                            repo.upsert_summary(session_id, updated_summary)
                yield f"data: {json.dumps({'type': 'citations', 'data': citations})}\n\n"
                yield "data: {\"type\":\"done\"}\n\n"

            return Response(_gen(), mimetype="text/event-stream")

        answer = llm.complete(query, contexts, history=recent_history, memory_summary=memory_summary)
        repo.append_message(session_id, "assistant", answer)
        msg_count = repo.count_messages(session_id)
        if msg_count % 6 == 0:
            updated_summary = llm.summarize_memory(repo.get_summary(session_id), repo.get_recent_messages(session_id, limit=18))
            if updated_summary:
                repo.upsert_summary(session_id, updated_summary)
        return jsonify({"answer": answer, "citations": citations, "session_id": session_id})


@chat_bp.post("/chat/clear")
def clear_chat():
    body = request.get_json(silent=True) or {}
    session_id = (body.get("session_id") or "").strip() or None
    repo = _repo()
    session_id = repo.ensure_session(session_id=session_id, title="GemAI Chat")
    repo.clear_session_memory(session_id)
    return jsonify({"ok": True, "session_id": session_id})


@chat_bp.get("/chat/history")
def chat_history():
    """Return persisted messages so the UI can restore after reload."""

    session_id = (request.args.get("session_id") or "").strip()
    if not session_id:
        return jsonify({"error": "session_id is required"}), 400
    repo = _repo()
    if not repo.session_exists(session_id):
        return jsonify({"ok": False, "stale": True, "session_id": session_id, "messages": []})
    rows = repo.get_recent_messages(session_id, limit=80)
    return jsonify(
        {
            "ok": True,
            "stale": False,
            "session_id": session_id,
            "messages": [{"role": r["role"], "content": r["content"]} for r in rows],
        }
    )
