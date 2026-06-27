"""Knowledge Forest — node types and dataclasses."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any


class NodeType(Enum):
    PAPER = "paper"
    HYPOTHESIS = "hypothesis"
    EXPERIMENT = "experiment"
    INSIGHT = "insight"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class KnowledgeNode:
    """A single node in the Knowledge Forest.

    Fields:
        id: Auto-assigned by the store on creation.
        node_type: One of paper/hypothesis/experiment/insight.
        title: Human-readable short title for display and search.
        content: Type-specific structured data (dict, JSON-serializable).
        parent_ids: IDs of parent nodes (edges point here from those).
        child_ids: IDs of child nodes.
        created_at: ISO-8601 timestamp.
        tags: Free-form tags for search and filtering.
    """
    node_type: NodeType
    title: str
    content: dict[str, Any] = field(default_factory=dict)
    id: int | None = None
    parent_ids: list[int] = field(default_factory=list)
    child_ids: list[int] = field(default_factory=list)
    created_at: str = field(default_factory=_now)
    tags: list[str] = field(default_factory=list)
