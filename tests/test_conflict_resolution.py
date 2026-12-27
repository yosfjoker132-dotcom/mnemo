"""Tests for ADD/UPDATE/DUPLICATE conflict resolution and superseded_by versioning."""

from __future__ import annotations

from mnemo.agent.engine import MnemoAgent
from mnemo.domain.enums import MemoryStatus


def test_conflict_add_duplicate_update_and_timeline(agent: MnemoAgent) -> None:
    t1 = agent.chat("I work at Acme Corp.", conversation_id="c1")
    assert [a.action for a in t1.memory_actions] == ["ADD"]
    v1_id = t1.memory_actions[0].memory_id
    assert v1_id is not None

    # Repeat should deduplicate rather than duplicate
    t2 = agent.chat("I work at Acme Corp.", conversation_id="c1")
    assert [a.action for a in t2.memory_actions] == ["DUPLICATE"]
    assert t2.memory_actions[0].target_memory_id == v1_id

    # Changing employer should archive v1 and link v1.superseded_by -> v2
    t3 = agent.chat("I just joined Stripe.", conversation_id="c1")
    assert [a.action for a in t3.memory_actions] == ["UPDATE"]
    v2_id = t3.memory_actions[0].memory_id
    assert v2_id is not None and v2_id != v1_id

    old_rec = agent.repo.get_memory(v1_id)
    new_rec = agent.repo.get_memory(v2_id)
    assert old_rec is not None and old_rec.status == MemoryStatus.SUPERSEDED
    assert old_rec.superseded_by == v2_id
    assert old_rec.archived_at is not None
    assert new_rec is not None and new_rec.status == MemoryStatus.ACTIVE
    assert new_rec.supersedes_id == v1_id

    # Third move creates a 3-node timeline
    t4 = agent.chat("I moved jobs to Cloudflare.", conversation_id="c1")
    v3_id = t4.memory_actions[0].memory_id
    timeline = agent.get_timeline(v2_id)
    assert [node.id for node in timeline] == [v1_id, v2_id, v3_id]
    assert [node.status for node in timeline] == [
        MemoryStatus.SUPERSEDED,
        MemoryStatus.SUPERSEDED,
        MemoryStatus.ACTIVE,
    ]


def test_historical_query_retrieves_superseded_memory(agent: MnemoAgent) -> None:
    agent.chat("I work at Acme Corp.", conversation_id="c_hist")
    agent.chat("I just joined Stripe.", conversation_id="c_hist")

    ans = agent.chat("Where did I work before?", conversation_id="c_hist")
    assert ans.historical_mode is True
    assert any(
        c.status == MemoryStatus.SUPERSEDED and "acme corp" in c.content.lower()
        for c in ans.citations
    )
    assert "acme corp" in ans.reply.lower()
