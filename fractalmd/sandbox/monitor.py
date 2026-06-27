"""GPU monitor — polls nvidia-smi for GPU metrics."""

import subprocess
import time
import threading


class GPUMonitor:
    """Polls nvidia-smi for GPU utilization, memory, and temperature.

    Used standalone or by CloudExecutionBackend during sandbox execution
    to track GPU resource usage and enforce quotas.

    Usage:
        monitor = GPUMonitor(gpu_id=0, poll_interval_s=2.0)
        monitor.start()
        # ... do work ...
        metrics = monitor.stop()  # Returns aggregate metrics over the session
    """

    def __init__(self, gpu_id: int = 0, poll_interval_s: float = 2.0):
        self.gpu_id = gpu_id
        self.poll_interval_s = poll_interval_s
        self._samples: list[dict] = []
        self._thread: threading.Thread | None = None
        self._running = False

    def start(self) -> None:
        """Start background GPU monitoring."""
        self._running = True
        self._samples = []
        self._thread = threading.Thread(target=self._poll_loop, daemon=True)
        self._thread.start()

    def stop(self) -> dict:
        """Stop monitoring and return aggregate metrics."""
        self._running = False
        if self._thread:
            self._thread.join(timeout=5.0)
        return self._aggregate()

    def get_current_metrics(self) -> dict:
        """Get a single snapshot of current GPU metrics."""
        return self._query_nvidia_smi()

    def _poll_loop(self) -> None:
        while self._running:
            metrics = self._query_nvidia_smi()
            if metrics:
                self._samples.append(metrics)
            time.sleep(self.poll_interval_s)

    def _query_nvidia_smi(self) -> dict:
        try:
            result = subprocess.run(
                [
                    "nvidia-smi",
                    f"--id={self.gpu_id}",
                    "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if result.returncode != 0:
                return {}
            parts = [x.strip() for x in result.stdout.strip().split(",")]
            if len(parts) < 4:
                return {}
            return {
                "utilization_pct": float(parts[0]),
                "memory_used_mb": float(parts[1]),
                "memory_total_mb": float(parts[2]),
                "temperature_c": float(parts[3]),
                "power_w": float(parts[4]) if len(parts) >= 5 else 0.0,
            }
        except Exception:
            return {}

    def _aggregate(self) -> dict:
        if not self._samples:
            return {"samples": 0}

        utils = [s["utilization_pct"] for s in self._samples if "utilization_pct" in s]
        mems = [s["memory_used_mb"] for s in self._samples if "memory_used_mb" in s]
        temps = [s["temperature_c"] for s in self._samples if "temperature_c" in s]

        return {
            "samples": len(self._samples),
            "duration_s": round(len(self._samples) * self.poll_interval_s, 1),
            "utilization_avg_pct": round(sum(utils) / len(utils), 1) if utils else 0,
            "utilization_max_pct": round(max(utils), 1) if utils else 0,
            "memory_avg_mb": round(sum(mems) / len(mems), 1) if mems else 0,
            "memory_max_mb": round(max(mems), 1) if mems else 0,
            "temperature_avg_c": round(sum(temps) / len(temps), 1) if temps else 0,
            "temperature_max_c": round(max(temps), 1) if temps else 0,
        }
