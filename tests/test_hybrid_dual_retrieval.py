"""Tests for Hybrid (vector + FTS) search and Context-Aware Dual Query retrieval."""

from __future__ import annotations

from mnemo.agent.engine import MnemoAgent


def test_hybrid_search_recalls_exact_technical_ids(agent: MnemoAgent) -> None:
    agent.chat("Project PRJ-4092 uses Redis Streams and PostgreSQL.", conversation_id="c_hyb")
    agent.chat("I live in Cairo.", conversation_id="c_hyb")
    agent.chat("I prefer concise responses.", conversation_id="c_hyb")

    hits, hist = agent.retriever.retrieve("test_user", "PRJ-4092", touch=False)
    assert hist is False
    assert hits
    assert "PRJ-4092" in hits[0].memory.content
    assert "fts" in hits[0].matched_channels
    assert "vector" in hits[0].matched_channels


def test_dual_query_resolves_elliptical_followup(agent: MnemoAgent) -> None:
    agent.chat(
        "Ticket TICKET-812 tracks the OAuth gateway timeout ERR_504_GATEWAY.",
        conversation_id="c_dual",
    )
    agent.chat(
        "I am investigating TICKET-812 right now.", conversation_id="c_dual", persist_memories=False
    )

    followup = agent.chat(
        "What error code does it track?",
        conversation_id="c_dual",
        persist_memories=False,
    )
    assert followup.citations
    assert any("ERR_504_GATEWAY" in c.content for c in followup.citations)
    assert any("contextual" in c.matched_queries for c in followup.citations)
