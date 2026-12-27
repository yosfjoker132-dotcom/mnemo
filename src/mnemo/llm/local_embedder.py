"""Lightweight deterministic local feature-hashing embedder.

Intended for zero-cost offline tests, CI, and reproducible evaluation runs.
In production, set EMBEDDING_PROVIDER=openrouter (or openai_compat) to use dense
neural embeddings from a cloud API.
"""

from __future__ import annotations

import hashlib
import math
import re

from mnemo.llm.base import EmbeddingClient

_WORD_RE = re.compile(r"[a-z0-9][a-z0-9_\-\.]*")

# Tiny domain concept map so offline paraphrased queries ("employer" <-> "work at",
# "relocated" <-> "live in") align reliably during CI and deterministic evals.
_CONCEPT_CLUSTERS: dict[str, tuple[str, ...]] = {
    "concept_work": (
        "work",
        "works",
        "working",
        "worked",
        "employer",
        "company",
        "job",
        "engineer",
        "developer",
        "role",
        "joined",
        "hired",
        "employed",
        "career",
        "startup",
        "previous",
        "previously",
        "former",
        "before",
    ),
    "concept_location": (
        "live",
        "lives",
        "living",
        "lived",
        "move",
        "moved",
        "relocate",
        "relocated",
        "city",
        "country",
        "based",
        "reside",
        "apartment",
        "home",
    ),
    "concept_preference": (
        "prefer",
        "prefers",
        "preferred",
        "preference",
        "style",
        "tone",
        "concise",
        "brief",
        "detailed",
        "format",
        "theme",
        "dark",
        "light",
        "timezone",
        "language",
        "bullet",
        "bullets",
        "markdown",
    ),
    "concept_deadline": (
        "deadline",
        "due",
        "submit",
        "submission",
        "expires",
        "tomorrow",
        "meeting",
        "exam",
        "interview",
        "appointment",
        "sprint",
        "launch",
        "reminder",
        "temporary",
        "shortterm",
    ),
    "concept_project": (
        "project",
        "repo",
        "repository",
        "architecture",
        "service",
        "database",
        "api",
        "migration",
        "build",
        "building",
        "milestone",
        "ticket",
        "bug",
        "incident",
    ),
    "concept_contact": (
        "email",
        "phone",
        "manager",
        "mentor",
        "teammate",
        "colleague",
        "client",
        "advisor",
    ),
}

_TOKEN_TO_CONCEPTS: dict[str, list[str]] = {}
for _concept, _words in _CONCEPT_CLUSTERS.items():
    for _w in _words:
        _TOKEN_TO_CONCEPTS.setdefault(_w, []).append(_concept)


def _hash_feature(feature: str, dim: int) -> tuple[int, float]:
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
    val = int.from_bytes(digest, "little")
    idx = val % dim
    sign = 1.0 if ((val >> 63) & 1) == 0 else -1.0
    return idx, sign


class LocalHashEmbeddingClient(EmbeddingClient):
    """Fast, pure-Python signed feature-hashing embedder (zero ML dependencies)."""

    provider_name = "local_hash"

    def __init__(self, dimension: int = 384) -> None:
        self.dimension = dimension

    def _embed_single(self, text: str) -> list[float]:
        vec = [0.0] * self.dimension
        words = _WORD_RE.findall((text or "").lower())
        if not words:
            return vec

        for w in words:
            idx, sign = _hash_feature(f"w:{w}", self.dimension)
            vec[idx] += 2.0 * sign

            # Boost technical IDs / codes containing digits or separators
            if any(ch.isdigit() or ch in "-_" for ch in w):
                id_idx, id_sign = _hash_feature(f"id:{w}", self.dimension)
                vec[id_idx] += 3.0 * id_sign

            # Lightweight concept expansion for offline semantic similarity
            for concept in _TOKEN_TO_CONCEPTS.get(w, ()):
                c_idx, c_sign = _hash_feature(f"c:{concept}", self.dimension)
                vec[c_idx] += 1.4 * c_sign

            # Character 3-grams handle morphology and minor spelling variations
            if len(w) >= 4:
                padded = f"<{w}>"
                for i in range(len(padded) - 2):
                    g = padded[i : i + 3]
                    g_idx, g_sign = _hash_feature(f"g:{g}", self.dimension)
                    vec[g_idx] += 0.35 * g_sign

        # Word bigrams capture short phrases ("software engineer", "due tomorrow")
        for i in range(len(words) - 1):
            bg = f"{words[i]}_{words[i + 1]}"
            b_idx, b_sign = _hash_feature(f"b:{bg}", self.dimension)
            vec[b_idx] += 1.2 * b_sign

        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0.0:
            vec = [v / norm for v in vec]
        return vec

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_single(t) for t in texts]
