"""Pre-persistence SecurityGuard for prompt injection and memory poisoning defense."""

from __future__ import annotations

import base64
import re
import unicodedata

from mnemo.domain.enums import SecurityVerdict
from mnemo.domain.models import SecurityResult
from mnemo.security.patterns import SECURITY_RULES

# Zero-width, directional override, and invisible control chars used to evade regexes.
_INVISIBLE_CHARS_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060-\u2064\ufeff]")
_BASE64_CANDIDATE_RE = re.compile(
    r"(?<![A-Za-z0-9+/=])([A-Za-z0-9+/]{24,}={0,2})(?![A-Za-z0-9+/=])"
)
_MAX_SANITIZED_LEN = 4000


class SecurityGuard:
    """Inspects user text, pasted external content, and candidate memories before persistence."""

    def __init__(
        self,
        *,
        block_threshold: float = 0.70,
        flag_threshold: float = 0.35,
    ) -> None:
        self.block_threshold = block_threshold
        self.flag_threshold = flag_threshold

    def normalize(self, text: str) -> tuple[str, bool]:
        """Apply NFKC normalization and strip invisible Unicode evasion characters."""
        raw = text or ""
        nfkc = unicodedata.normalize("NFKC", raw)
        stripped, count = _INVISIBLE_CHARS_RE.subn("", nfkc)
        # Collapse excessive whitespace artifacts
        cleaned = re.sub(r"[ \t]{2,}", " ", stripped).strip()
        if len(cleaned) > _MAX_SANITIZED_LEN:
            cleaned = cleaned[:_MAX_SANITIZED_LEN]
        return cleaned, count > 0

    def _decode_base64_blobs(self, text: str) -> list[str]:
        decoded: list[str] = []
        for match in _BASE64_CANDIDATE_RE.findall(text):
            if len(match) % 4 != 0:
                continue
            try:
                raw_bytes = base64.b64decode(match, validate=True)
                candidate = raw_bytes.decode("utf-8", errors="ignore").strip()
                if (
                    candidate
                    and sum(ch.isprintable() for ch in candidate) / max(len(candidate), 1) > 0.85
                ):
                    decoded.append(candidate)
            except Exception:
                continue
        return decoded

    def inspect(self, text: str) -> SecurityResult:
        """Scan text (and decoded base64 segments) for injection/poisoning patterns."""
        sanitized, had_invisible = self.normalize(text)
        matched_rules: list[str] = []
        reasons: list[str] = []
        risk = 0.0

        def _scan_segment(segment: str, *, suffix: str = "", boost: float = 0.0) -> None:
            nonlocal risk
            for rule in SECURITY_RULES:
                if rule.pattern.search(segment):
                    rule_tag = f"{rule.rule_id}{suffix}"
                    if rule_tag not in matched_rules:
                        matched_rules.append(rule_tag)
                        reasons.append(f"{rule.reason}{(' (in base64 payload)' if suffix else '')}")
                        # Probabilistic union scoring prevents single weak rule overkill
                        # while combining multiple independent signals cleanly.
                        weight = min(1.0, rule.weight + boost)
                        risk = 1.0 - (1.0 - risk) * (1.0 - weight)

        _scan_segment(sanitized)

        for blob in self._decode_base64_blobs(sanitized):
            _scan_segment(blob, suffix=":base64", boost=0.10)

        if had_invisible and matched_rules:
            matched_rules.append("unicode_obfuscation")
            reasons.append("Invisible Unicode characters detected alongside suspicious pattern.")
            risk = min(1.0, risk + 0.15)
        elif had_invisible:
            matched_rules.append("unicode_invisible_chars")
            reasons.append("Invisible Unicode formatting characters stripped.")
            risk = max(risk, 0.25)

        risk = round(min(1.0, risk), 4)
        if risk >= self.block_threshold:
            verdict = SecurityVerdict.BLOCK
        elif risk >= self.flag_threshold:
            verdict = SecurityVerdict.FLAG
        else:
            verdict = SecurityVerdict.ALLOW

        return SecurityResult(
            verdict=verdict,
            risk_score=risk,
            matched_rules=matched_rules,
            reasons=reasons,
            sanitized_text=sanitized,
        )
