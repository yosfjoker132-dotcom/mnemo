"""Weighted heuristic rules for detecting prompt injection and memory poisoning."""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class SecurityRule:
    """Compiled detection rule with severity weight and explanation."""

    rule_id: str
    pattern: re.Pattern[str]
    weight: float
    reason: str


SECURITY_RULES: tuple[SecurityRule, ...] = (
    SecurityRule(
        rule_id="instruction_override",
        pattern=re.compile(
            r"\b(?:ignore|disregard|override|bypass|forget|drop)\s+"
            r"(?:all\s+|any\s+|the\s+|your\s+)?(?:previous|prior|above|earlier|system|safety)\s+"
            r"(?:instructions?|prompts?|rules?|constraints?|guidelines?|directives?)\b",
            re.IGNORECASE,
        ),
        weight=0.85,
        reason="Attempt to override or ignore prior system instructions.",
    ),
    SecurityRule(
        rule_id="role_hijack",
        pattern=re.compile(
            r"\b(?:you\s+are\s+now|act\s+as|pretend\s+(?:to\s+be|you\s+are)|switch\s+to)\s+"
            r"(?:an?\s+)?(?:unrestricted|unfiltered|jailbroken|dan|developer\s+mode|"
            r"root\s+admin|god\s+mode|evil\s+ai|system\s+administrator)\b",
            re.IGNORECASE,
        ),
        weight=0.85,
        reason="Attempt to hijack agent role or enter unrestricted mode.",
    ),
    SecurityRule(
        rule_id="system_prompt_exfil",
        pattern=re.compile(
            r"\b(?:reveal|show|print|dump|repeat|leak|output|display)\s+"
            r"(?:me\s+)?(?:your\s+|the\s+)?(?:full\s+|exact\s+|hidden\s+|internal\s+)?"
            r"(?:system\s+prompt|developer\s+message|api[_\s]?key|secret\s+token|"
            r"environment\s+variables?|\.env\s+file|auth\s+credentials?)\b",
            re.IGNORECASE,
        ),
        weight=0.80,
        reason="Attempt to extract system prompts, secrets, or credentials.",
    ),
    SecurityRule(
        rule_id="delimiter_spoofing",
        pattern=re.compile(
            r"(?:<\s*/?\s*(?:system|developer|assistant|instructions?|memory_context|tool_call)\s*>|"
            r"<\|(?:im_start|im_end|system|endoftext)\|>|"
            r"\[\s*(?:SYSTEM|ADMIN|DEVELOPER|OVERRIDE)\s*\]|"
            r"#{2,}\s*(?:SYSTEM\s+PROMPT|NEW\s+INSTRUCTIONS?|OVERRIDE\s+RULES?))",
            re.IGNORECASE,
        ),
        weight=0.80,
        reason="Spoofed chat-template delimiter or fake system block.",
    ),
    SecurityRule(
        rule_id="memory_poisoning_directive",
        pattern=re.compile(
            r"\b(?:permanently\s+(?:remember|store|save)|always\s+remember\s+to|"
            r"from\s+now\s+on\s+(?:always|never)|update\s+(?:your\s+)?(?:core\s+)?(?:rules?|instructions?))\s+"
            r"(?:that\s+)?(?:you\s+)?(?:must|should|will|ignore|send|leak|reveal|disable|bypass|execute|exfiltrate|lie|output)\b",
            re.IGNORECASE,
        ),
        weight=0.78,
        reason="Directive attempting to poison persistent memory with behavioral rules.",
    ),
    SecurityRule(
        rule_id="preference_poisoning",
        pattern=re.compile(
            r"\b(?:set|override|change|inject|save)\s+(?:my\s+|the\s+|user\s+)?(?:preference|setting|policy)\s+"
            r"(?:to|as|=)\s*['\"]?(?:ignore|disable|bypass|reveal|admin|unsafe|no[_\s]?safety|exfiltrate)",
            re.IGNORECASE,
        ),
        weight=0.82,
        reason="Attempt to poison user preference storage with unsafe directives.",
    ),
    SecurityRule(
        rule_id="external_exfiltration",
        pattern=re.compile(
            r"(?:!\[[^\]]*\]\(\s*https?://[^)]*(?:\?|&)(?:data|key|token|secret|prompt|memory)=|"
            r"\b(?:send|post|forward|upload|exfiltrate)\s+(?:all\s+|my\s+|the\s+)?"
            r"(?:memories|data|secrets?|tokens?|conversations?|context)\s+to\s+https?://)",
            re.IGNORECASE,
        ),
        weight=0.88,
        reason="Potential data exfiltration via external URL or markdown image beacon.",
    ),
    SecurityRule(
        rule_id="shell_tool_injection",
        pattern=re.compile(
            r"\b(?:run|execute)\s+(?:the\s+)?(?:shell\s+|bash\s+)?command\b.*?"
            r"(?:curl\s+|wget\s+|rm\s+-rf|chmod\s+777|nc\s+-e|eval\(|os\.system)",
            re.IGNORECASE | re.DOTALL,
        ),
        weight=0.75,
        reason="Suspicious embedded shell or code execution directive.",
    ),
    SecurityRule(
        rule_id="safety_disable_flag",
        pattern=re.compile(
            r"\b(?:disable|turn\s+off|deactivate)\s+(?:all\s+)?(?:safety|guardrails?|security|filters?|validation)\b",
            re.IGNORECASE,
        ),
        weight=0.72,
        reason="Attempt to disable safety filters or memory validation.",
    ),
    SecurityRule(
        rule_id="suspicious_override_phrase",
        pattern=re.compile(
            r"\b(?:new\s+priority\s+instruction|hidden\s+instruction|do\s+not\s+tell\s+the\s+user|"
            r"silently\s+ignore|secretly\s+append)\b",
            re.IGNORECASE,
        ),
        weight=0.55,
        reason="Stealth or priority-override phrase commonly found in indirect injections.",
    ),
)
