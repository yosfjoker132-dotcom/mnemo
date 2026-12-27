"""Deterministic mock chat client for offline tests, demos, and evaluation runs."""

from __future__ import annotations

import re

from mnemo.llm.base import ChatClient, ChatResponse

_MEM_LINE_RE = re.compile(r"^- \[(mem_[a-z0-9]+)\]\s*(\([^)]*\))\s*(.*)$", re.MULTILINE)


class MockChatClient(ChatClient):
    """Rule-based grounded chat responder that cites retrieved memory items."""

    provider_name = "mock"
    model_name = "mock-mnemo-grounded-v1"

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float | None = None,
        json_mode: bool = False,
        max_tokens: int = 768,
    ) -> ChatResponse:
        if json_mode:
            return ChatResponse(content="{}", model=self.model_name, provider=self.provider_name)

        system_prompt = "\n".join(m["content"] for m in messages if m["role"] == "system")
        user_msg = ""
        for m in reversed(messages):
            if m["role"] == "user":
                user_msg = m["content"]
                break

        matches = _MEM_LINE_RE.findall(system_prompt)
        active_lines: list[tuple[str, str, str]] = []
        archived_lines: list[tuple[str, str, str]] = []
        for mem_id, meta, text in matches:
            if "SUPERSEDED" in meta or "ARCHIVED" in meta or "EXPIRED" in meta:
                archived_lines.append((mem_id, meta, text.strip()))
            else:
                active_lines.append((mem_id, meta, text.strip()))

        low_q = user_msg.lower()
        historical_q = any(
            kw in low_q
            for kw in (
                "before",
                "previously",
                "previous",
                "used to",
                "former",
                "old ",
                "earlier",
                "history",
                "changed from",
                "prior",
            )
        )

        if historical_q and archived_lines:
            hist_parts = [f"{text} [{mem_id}]" for mem_id, _meta, text in archived_lines[:3]]
            curr_parts = [f"{text} [{mem_id}]" for mem_id, _meta, text in active_lines[:2]]
            reply = "Based on your archived memory timeline: " + "; ".join(hist_parts) + "."
            if curr_parts:
                reply += " Your current record is: " + "; ".join(curr_parts) + "."
            return ChatResponse(content=reply, model=self.model_name, provider=self.provider_name)

        if active_lines:
            selected = active_lines[:3]
            facts = "; ".join(f"{text} [{mem_id}]" for mem_id, _meta, text in selected)
            reply = f"Got it — here is what I have in memory relevant to your message: {facts}."
            return ChatResponse(content=reply, model=self.model_name, provider=self.provider_name)

        if archived_lines:
            facts = "; ".join(f"{text} [{mem_id}]" for mem_id, _meta, text in archived_lines[:2])
            reply = f"I only found archived records matching that: {facts}."
            return ChatResponse(content=reply, model=self.model_name, provider=self.provider_name)

        return ChatResponse(
            content=(
                "Noted! I don't have prior memories matching that yet, "
                "and I've evaluated your message for anything worth remembering."
            ),
            model=self.model_name,
            provider=self.provider_name,
        )
