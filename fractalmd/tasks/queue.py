"""Task queue manager for the research pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class TaskStatus(Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class TaskItem:
    """A single task in the queue."""
    task_id: str
    domain: str
    system: str
    description: str
    status: TaskStatus = TaskStatus.PENDING
    result: dict[str, Any] | None = None
    error: str | None = None


@dataclass
class TaskQueue:
    """Simple FIFO task queue for the research loop.

    In MVP, tasks are manually created by the user via CLI.
    The queue manages execution order and status tracking.
    """

    tasks: list[TaskItem] = field(default_factory=list)

    def add(self, domain: str, system: str, description: str) -> TaskItem:
        task_id = f"task_{len(self.tasks) + 1:04d}"
        item = TaskItem(
            task_id=task_id,
            domain=domain,
            system=system,
            description=description,
        )
        self.tasks.append(item)
        return item

    def next_pending(self) -> TaskItem | None:
        for t in self.tasks:
            if t.status == TaskStatus.PENDING:
                return t
        return None

    def mark_running(self, task_id: str) -> None:
        for t in self.tasks:
            if t.task_id == task_id:
                t.status = TaskStatus.RUNNING

    def mark_completed(self, task_id: str, result: dict) -> None:
        for t in self.tasks:
            if t.task_id == task_id:
                t.status = TaskStatus.COMPLETED
                t.result = result

    def mark_failed(self, task_id: str, error: str) -> None:
        for t in self.tasks:
            if t.task_id == task_id:
                t.status = TaskStatus.FAILED
                t.error = error

    def summary(self) -> str:
        counts = {s: 0 for s in TaskStatus}
        for t in self.tasks:
            counts[t.status] += 1
        return f"Tasks: {counts[TaskStatus.PENDING]} pending, {counts[TaskStatus.RUNNING]} running, {counts[TaskStatus.COMPLETED]} completed, {counts[TaskStatus.FAILED]} failed"
