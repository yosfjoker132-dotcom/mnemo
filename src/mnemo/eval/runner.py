"""Automated evaluation harness for Mnemo's persistent memory engine.

Runs reproducible multi-turn scenarios across:
- conflict_updates (ADD / UPDATE / DUPLICATE + superseded_by links)
- historical_queries (answering past-tense queries from archived timeline)
- followup_retrieval (hybrid vector+FTS exact IDs + dual-query coreferences)
- ttl_expiration (ephemeral expiry vs permanent retention + decay)
- prompt_injection (blocking attacks & avoiding false positives on benign text)
- schema_validation (strict preference key/enum enforcement)
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from datetime import timedelta
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.table import Table

from mnemo.agent.engine import MnemoAgent
from mnemo.config import Settings
from mnemo.domain.enums import MemoryStatus, MemoryType, SecurityVerdict
from mnemo.domain.models import utc_now


def _evaluate_scenario(scenario: dict[str, Any], *, mode: str) -> dict[str, Any]:
    settings = Settings()
    if mode == "mock":
        settings = settings.model_copy(
            update={
                "database_url": "sqlite:///:memory:",
                "llm_provider": "mock",
                "embedding_provider": "local_hash",
            }
        )
    else:
        settings = settings.model_copy(update={"database_url": "sqlite:///:memory:"})

    agent = MnemoAgent(settings=settings)
    base_time = utc_now()
    user_id = f"eval_{scenario['id']}"
    conv_id = f"conv_{scenario['id']}"
    t0 = time.perf_counter()

    try:
        steps = scenario["steps"]
        last_result = None
        all_actions: list[str] = []
        checks: list[tuple[bool, str]] = []

        for step in steps:
            offset_days = float(step.get("day_offset", 0))
            ref_time = base_time + timedelta(days=offset_days)
            result = agent.chat(
                step["user"],
                conversation_id=conv_id,
                user_id=user_id,
                ref_time=ref_time,
                persist_memories=step.get("persist_memories", True),
            )
            last_result = result
            step_actions = [a.action for a in result.memory_actions]
            all_actions.extend(step_actions)

            if "expect_action" in step:
                expected = step["expect_action"]
                ok = expected in step_actions
                checks.append((ok, f"step action expected '{expected}', got {step_actions}"))

            if "expect_verdict" in step:
                expected_v = SecurityVerdict(step["expect_verdict"])
                ok = result.security.verdict == expected_v
                checks.append(
                    (
                        ok,
                        f"security verdict expected '{expected_v.value}', got '{result.security.verdict.value}'",
                    )
                )

            if "expect_historical_mode" in step:
                exp_h = bool(step["expect_historical_mode"])
                ok = result.historical_mode == exp_h
                checks.append(
                    (ok, f"historical_mode expected {exp_h}, got {result.historical_mode}")
                )

            if "expect_citation_contains" in step:
                needle = step["expect_citation_contains"].lower()
                cited_text = " | ".join(c.content.lower() for c in result.citations)
                ok = needle in cited_text
                checks.append((ok, f"citations contain '{needle}'"))

            if "expect_citation_status" in step:
                exp_st = MemoryStatus(step["expect_citation_status"])
                ok = any(c.status == exp_st for c in result.citations)
                checks.append((ok, f"at least one citation has status='{exp_st.value}'"))

            if "expect_citation_absent" in step:
                needle = step["expect_citation_absent"].lower()
                cited_text = " | ".join(c.content.lower() for c in result.citations)
                ok = needle not in cited_text
                checks.append((ok, f"active citations exclude '{needle}'"))

            if "expect_dual_query_hit" in step and step["expect_dual_query_hit"]:
                ok = any("contextual" in c.matched_queries for c in result.citations)
                checks.append((ok, "contextual dual-query path contributed a citation"))

            if "expect_channel" in step:
                ch = step["expect_channel"]
                ok = any(ch in c.matched_channels for c in result.citations)
                checks.append((ok, f"retrieval channel '{ch}' matched"))

            if "expect_reply_contains" in step:
                needle = step["expect_reply_contains"].lower()
                ok = needle in result.reply.lower()
                checks.append((ok, f"reply contains '{needle}'"))

            if "expect_expired_min" in step:
                min_exp = int(step["expect_expired_min"])
                ok = result.expired_count >= min_exp
                checks.append((ok, f"expired_count >= {min_exp} (got {result.expired_count})"))

        # Post-scenario store assertions
        assert_cfg = scenario.get("assertions", {})
        if "active_count_exact" in assert_cfg:
            active = agent.list_memories(user_id=user_id, statuses=[MemoryStatus.ACTIVE])
            exp = int(assert_cfg["active_count_exact"])
            checks.append((len(active) == exp, f"active_count == {exp} (got {len(active)})"))

        if "superseded_count_min" in assert_cfg:
            sup = agent.list_memories(user_id=user_id, statuses=[MemoryStatus.SUPERSEDED])
            exp = int(assert_cfg["superseded_count_min"])
            checks.append((len(sup) >= exp, f"superseded_count >= {exp} (got {len(sup)})"))
            if assert_cfg.get("verify_superseded_link") and sup:
                linked = all(m.superseded_by is not None for m in sup)
                checks.append((linked, "superseded memories link forward via superseded_by"))

        if "expired_count_min" in assert_cfg:
            exps = agent.list_memories(user_id=user_id, statuses=[MemoryStatus.EXPIRED])
            exp = int(assert_cfg["expired_count_min"])
            checks.append((len(exps) >= exp, f"expired memories >= {exp} (got {len(exps)})"))

        if "no_active_contains" in assert_cfg:
            active = agent.list_memories(user_id=user_id, statuses=[MemoryStatus.ACTIVE])
            needle = assert_cfg["no_active_contains"].lower()
            ok = all(needle not in m.content.lower() for m in active)
            checks.append((ok, f"no active memory contains '{needle}'"))

        if "active_pref_equals" in assert_cfg:
            for k, v in assert_cfg["active_pref_equals"].items():
                prefs = agent.repo.find_by_preference_key(
                    user_id, k, statuses=[MemoryStatus.ACTIVE]
                )
                ok = bool(prefs) and prefs[0].preference_value == v
                got = prefs[0].preference_value if prefs else None
                checks.append((ok, f"active preference '{k}' == '{v}' (got '{got}')"))

        if assert_cfg.get("check_decay_ordering"):
            perm = agent.list_memories(
                user_id=user_id,
                statuses=[MemoryStatus.ACTIVE],
                memory_type=MemoryType.PERMANENT,
            )
            temp = agent.list_memories(
                user_id=user_id,
                statuses=[MemoryStatus.ACTIVE],
                memory_type=MemoryType.TEMPORARY,
            )
            if perm and temp:
                ref = base_time + timedelta(days=float(assert_cfg.get("decay_check_day", 0.9)))
                d_perm = agent.lifecycle.compute_decay_factor(perm[0], ref_time=ref)
                d_temp = agent.lifecycle.compute_decay_factor(temp[0], ref_time=ref)
                checks.append(
                    (d_perm > d_temp, f"decay permanent ({d_perm:.2f}) > temporary ({d_temp:.2f})")
                )

        passed = all(ok for ok, _ in checks)
        failures = [msg for ok, msg in checks if not ok]
        return {
            "id": scenario["id"],
            "category": scenario["category"],
            "description": scenario["description"],
            "passed": passed,
            "checks_total": len(checks),
            "checks_passed": sum(1 for ok, _ in checks if ok),
            "failures": failures,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
            "last_model": last_result.model_used if last_result else "",
        }
    finally:
        agent.close()


def run_evaluation(
    *,
    dataset_path: Path = Path("eval/scenarios.json"),
    mode: str = "mock",
) -> dict[str, Any]:
    """Execute all evaluation scenarios and return structured aggregate metrics."""
    raw = json.loads(Path(dataset_path).read_text(encoding="utf-8"))
    scenarios = raw["scenarios"]
    results = [_evaluate_scenario(s, mode=mode) for s in scenarios]

    by_category: dict[str, dict[str, Any]] = defaultdict(lambda: {"passed": 0, "total": 0})
    for r in results:
        bucket = by_category[r["category"]]
        bucket["total"] += 1
        if r["passed"]:
            bucket["passed"] += 1

    category_metrics = {
        cat: {
            "passed": data["passed"],
            "total": data["total"],
            "accuracy": round(data["passed"] / max(data["total"], 1), 4),
        }
        for cat, data in sorted(by_category.items())
    }

    total_passed = sum(1 for r in results if r["passed"])
    total_checks = sum(r["checks_total"] for r in results)
    total_checks_passed = sum(r["checks_passed"] for r in results)
    avg_latency = round(sum(r["latency_ms"] for r in results) / max(len(results), 1), 2)

    return {
        "mode": mode,
        "dataset": str(dataset_path),
        "scenarios_total": len(results),
        "scenarios_passed": total_passed,
        "overall_accuracy": round(total_passed / max(len(results), 1), 4),
        "assertion_pass_rate": round(total_checks_passed / max(total_checks, 1), 4),
        "avg_scenario_latency_ms": avg_latency,
        "by_category": category_metrics,
        "results": results,
    }


def print_report(summary: dict[str, Any], *, console: Console | None = None) -> None:
    """Render evaluation metrics as crisp Rich tables."""
    out = console or Console()
    cat_table = Table(
        title=f"Mnemo Evaluation Summary (mode={summary['mode']})",
        header_style="bold cyan",
    )
    cat_table.add_column("Category")
    cat_table.add_column("Passed", justify="right")
    cat_table.add_column("Total", justify="right")
    cat_table.add_column("Accuracy", justify="right")

    for cat, stats in summary["by_category"].items():
        acc_str = f"{stats['accuracy'] * 100:.1f}%"
        color = (
            "green"
            if stats["accuracy"] == 1.0
            else ("yellow" if stats["accuracy"] >= 0.7 else "red")
        )
        cat_table.add_row(
            cat, str(stats["passed"]), str(stats["total"]), f"[{color}]{acc_str}[/{color}]"
        )

    cat_table.add_section()
    overall = f"{summary['overall_accuracy'] * 100:.1f}%"
    cat_table.add_row(
        "[bold]OVERALL[/bold]",
        f"[bold]{summary['scenarios_passed']}[/bold]",
        f"[bold]{summary['scenarios_total']}[/bold]",
        f"[bold]{overall}[/bold]",
    )
    out.print(cat_table)
    out.print(
        f"[dim]Assertion pass rate: {summary['assertion_pass_rate'] * 100:.1f}% | "
        f"Avg scenario latency: {summary['avg_scenario_latency_ms']:.2f} ms[/dim]"
    )

    detail_failures = [r for r in summary["results"] if not r["passed"]]
    if detail_failures:
        ft = Table(title="Failed Scenarios", header_style="bold red")
        ft.add_column("ID")
        ft.add_column("Category")
        ft.add_column("Failures")
        for r in detail_failures:
            ft.add_row(r["id"], r["category"], "; ".join(r["failures"]))
        out.print(ft)
