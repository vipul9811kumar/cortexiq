"""
Core entities shared across the provider seam. See spec section 6 (data model
& API contract). `domain` is the department-level data-mesh unit (Phase 1);
`acl` and `sensitivity` are populated at ingest time from the domain's
blueprint once the registry lands.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Chunk:
    id: str
    text: str
    domain: str
    source: str
    acl: list[str] = field(default_factory=lambda: ["all"])
    sensitivity: str = "internal"
    embedding: list[float] | None = None
    metadata: dict = field(default_factory=dict)


@dataclass
class Retrieved:
    chunk: Chunk
    score: float


@dataclass
class Citation:
    source: str
    domain: str
    deep_link: str | None = None


@dataclass
class Principal:
    subject: str
    groups: list[str] = field(default_factory=list)


@dataclass
class ChatRequest:
    question: str
    top_k: int = 4
    domain: str | None = None


@dataclass
class ChatResponse:
    answer: str
    citations: list[Citation] = field(default_factory=list)
