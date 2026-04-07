import json
from typing import Dict, Iterable, List, Optional

from openai import OpenAI

from backend.config import load_settings


class LLMService:
    def __init__(self):
        self.settings = load_settings()
        self.client = OpenAI(api_key=self.settings.openai_api_key)

    def build_prompt(self, query: str, contexts: List[Dict], history: Optional[List[Dict]] = None, memory_summary: str = "") -> str:
        context_lines = []
        for i, c in enumerate(contexts, start=1):
            context_lines.append(
                f"[{i}] file={c['file_name']} sheet={c.get('sheet_name')} row={c.get('row_index')} text={c['text']}"
            )
        context_text = "\n".join(context_lines)[: self.settings.max_context_chars]
        history = history or []
        history_lines = []
        for msg in history[-8:]:
            role = msg.get("role", "user")
            content = (msg.get("content", "") or "")[:600]
            history_lines.append(f"{role}: {content}")
        history_text = "\n".join(history_lines)
        return (
            "You are a data analysis assistant. Answer using provided context only when possible.\n"
            "Cite sources by bracket numbers like [1], [2]. If uncertain, say so.\n\n"
            f"Memory summary:\n{memory_summary or 'N/A'}\n\n"
            f"Recent conversation:\n{history_text or 'N/A'}\n\n"
            f"Context:\n{context_text}\n\nQuestion: {query}"
        )

    def complete(self, query: str, contexts: List[Dict], history: Optional[List[Dict]] = None, memory_summary: str = "") -> str:
        prompt = self.build_prompt(query, contexts, history=history, memory_summary=memory_summary)
        resp = self.client.chat.completions.create(
            model=self.settings.chat_model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
        )
        return resp.choices[0].message.content or ""

    def stream(self, query: str, contexts: List[Dict], history: Optional[List[Dict]] = None, memory_summary: str = "") -> Iterable[str]:
        prompt = self.build_prompt(query, contexts, history=history, memory_summary=memory_summary)
        stream = self.client.chat.completions.create(
            model=self.settings.chat_model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
            stream=True,
        )
        for chunk in stream:
            delta = chunk.choices[0].delta.content if chunk.choices else None
            if delta:
                payload = {"type": "token", "text": delta}
                yield f"data: {json.dumps(payload)}\n\n"

    def summarize_memory(self, previous_summary: str, recent_messages: List[Dict]) -> str:
        lines = []
        for m in recent_messages[-12:]:
            lines.append(f"{m.get('role','user')}: {(m.get('content','') or '')[:400]}")
        prompt = (
            "Update a concise memory summary for a data-analysis chat session.\n"
            "Retain durable user preferences, ongoing goals, important conclusions, and unresolved questions.\n"
            "Keep it under 1200 characters.\n\n"
            f"Previous summary:\n{previous_summary or 'N/A'}\n\n"
            f"Recent messages:\n{chr(10).join(lines)}"
        )
        resp = self.client.chat.completions.create(
            model=self.settings.chat_model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
        )
        return (resp.choices[0].message.content or "").strip()
