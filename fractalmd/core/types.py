"""Shared types for agent input/output and research loop state."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class AgentInput:
    """Normalized input passed to any agent."""
    data: dict[str, Any]
    metadata: dict[str, Any] = field(default_factory=dict)
    timestamp: str = field(default_factory=_now)


@dataclass
class AgentResult:
    """Normalized output returned by any agent."""
    success: bool
    output: dict[str, Any]
    logs: list[str] = field(default_factory=list)
    error: str | None = None
    wall_time_s: float = 0.0


class AgentError(Exception):
    """Non-recoverable agent failure."""
    pass
