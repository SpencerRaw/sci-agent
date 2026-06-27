"""Resource quota enforcement utilities."""

from __future__ import annotations

from fractalmd.sandbox.backend import ResourceQuota


class QuotaExceededError(Exception):
    """Raised when a resource quota is exceeded."""
    pass


class QuotaEnforcer:
    """Tracks and enforces resource quotas during sandbox execution.

    Designed to be polled periodically by the execution backend.
    For local backend, quota is enforced via subprocess timeout.
    For cloud backend, this runs as a watchdog thread.
    """

    def __init__(self, quota: ResourceQuota):
        self.quota = quota
        self._start_time: float | None = None
        self._killed = False

    def start(self) -> None:
        import time
        self._start_time = time.perf_counter()

    def check(self, gpu_memory_used_mb: float = 0.0) -> None:
        """Check all quotas. Raises QuotaExceededError if any limit is hit."""
        import time
        if self._start_time is None:
            return
        elapsed = time.perf_counter() - self._start_time
        if elapsed > self.quota.max_time_s:
            raise QuotaExceededError(
                f"Time quota exceeded: {elapsed:.0f}s > {self.quota.max_time_s}s"
            )
        if gpu_memory_used_mb > self.quota.max_gpu_memory_mb:
            raise QuotaExceededError(
                f"GPU memory quota exceeded: {gpu_memory_used_mb:.0f}MB > {self.quota.max_gpu_memory_mb}MB"
            )

    @property
    def elapsed_s(self) -> float:
        if self._start_time is None:
            return 0.0
        import time
        return time.perf_counter() - self._start_time
