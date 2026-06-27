"""Execution sandbox — abstract backend and result types."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass
class ExecutionResult:
    """Result of running code in a sandbox.

    Fields:
        success: True if exit_code == 0 and no sandbox-level errors.
        exit_code: Process exit code.
        stdout: Captured standard output.
        stderr: Captured standard error.
        output_files: Mapping of filename → bytes for files the code produced.
        gpu_metrics: Dict with keys like utilization_pct, memory_used_mb, temperature_c.
        wall_time_s: Wall-clock execution time in seconds.
    """
    success: bool
    exit_code: int
    stdout: str
    stderr: str
    output_files: dict[str, bytes] = field(default_factory=dict)
    gpu_metrics: dict = field(default_factory=dict)
    wall_time_s: float = 0.0


@dataclass
class ResourceQuota:
    """Limits enforced by the sandbox during execution.

    Fields:
        max_time_s: Maximum wall-clock time. Exceeded → SIGTERM then SIGKILL.
        max_cost_usd: Maximum estimated cost. Exceeded → kill.
        max_gpu_memory_mb: Maximum GPU memory in MB before kill.
        allowed_commands: Whitelist of allowed executable names.
    """
    max_time_s: int = 7200
    max_cost_usd: float = 15.0
    max_gpu_memory_mb: int = 24000
    allowed_commands: list[str] = field(default_factory=lambda: ["python", "python3"])


class ExecutionBackend(ABC):
    """Abstract interface for code execution.

    Two implementations:
    - LocalExecutionBackend: subprocess on dev machine.
    - CloudExecutionBackend: SSH to cloud GPU instance.
    """

    @abstractmethod
    def execute(
        self,
        code: str,
        files: dict[str, bytes] | None = None,
        quota: ResourceQuota | None = None,
    ) -> ExecutionResult:
        """Run *code* (a Python script) and collect results."""
        ...

    @abstractmethod
    def is_available(self) -> bool:
        """Check if this backend is reachable."""
        ...
