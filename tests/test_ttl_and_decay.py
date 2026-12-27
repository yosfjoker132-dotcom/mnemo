"""Tests for memory TTL expiration and type-aware decay scoring."""

from __future__ import annotations

from datetime import timedelta

from mnemo.agent.engine import MnemoAgent
from mnemo.domain.enums import MemoryStatus, MemoryType
from mnemo.domain.models import utc_now


def test_temporary_memory_expires_while_permanent_persists(agent: MnemoAgent) -> None:
    t0 = utc_now()
    agent.chat("I work at Linear.", conversation_id="c_ttl", ref_time=t0)
    agent.chat("My sprint demo deadline is tomorrow.", conversation_id="c_ttl", ref_time=t0)

    active_before = agent.list_memories(statuses=[MemoryStatus.ACTIVE])
    assert len(active_before) == 2

    # Advance 3 days past tomorrow's TTL
    t_later = t0 + timedelta(days=3)
    res = agent.chat(
        "Remind me about my job and deadline.", conversation_id="c_ttl", ref_time=t_later
    )
    assert res.expired_count == 1
    assert any(a.action == "EXPIRED" for a in res.memory_actions)

    active_after = agent.list_memories(statuses=[MemoryStatus.ACTIVE])
    expired_after = agent.list_memories(statuses=[MemoryStatus.EXPIRED])
    assert len(active_after) == 1
    assert active_after[0].memory_type == MemoryType.PERMANENT
    assert len(expired_after) == 1
    assert expired_after[0].memory_type == MemoryType.TEMPORARY


def test_decay_factor_differs_by_memory_type(agent: MnemoAgent) -> None:
    t0 = utc_now()
    agent.chat("I work at Notion.", conversation_id="c_decay", ref_time=t0)
    agent.chat("My report deadline is in 2 days.", conversation_id="c_decay", ref_time=t0)

    perm = agent.list_memories(memory_type=MemoryType.PERMANENT)[0]
    temp = agent.list_memories(memory_type=MemoryType.TEMPORARY)[0]

    near_expiry = t0 + timedelta(hours=44)
    d_perm = agent.lifecycle.compute_decay_factor(perm, ref_time=near_expiry)
    d_temp = agent.lifecycle.compute_decay_factor(temp, ref_time=near_expiry)
    assert d_perm >= 0.90
    assert d_temp < d_perm
