"""Local execution backend — runs code via subprocess in a temp directory."""

from __future__ import annotations

import os
import subprocess
import tempfile
import time
from pathlib import Path

from fractalmd.sandbox.backend import ExecutionBackend, ExecutionResult, ResourceQuota


class LocalExecutionBackend(ExecutionBackend):
    """Execute Python scripts in a temporary directory via subprocess."""

    def execute(
        self,
        code: str,
        files: dict[str, bytes] | None = None,
        quota: ResourceQuota | None = None,
    ) -> ExecutionResult:
        quota = quota or ResourceQuota()
        start = time.perf_counter()

        with tempfile.TemporaryDirectory(prefix="fractalmd_sandbox_") as tmpdir:
            tmp = Path(tmpdir)

            # Write code
            script_path = tmp / "run.py"
            script_path.write_text(code)

            # Write any input files
            if files:
                for name, content in files.items():
                    dest = tmp / name
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(content)

            # Execute
            try:
                proc = subprocess.run(
                    ["python3", str(script_path)],
                    capture_output=True,
                    text=True,
                    cwd=str(tmp),
                    timeout=quota.max_time_s,
                )
            except subprocess.TimeoutExpired:
                elapsed = time.perf_counter() - start
                return ExecutionResult(
                    success=False,
                    exit_code=-1,
                    stdout="",
                    stderr=f"Timed out after {quota.max_time_s}s",
                    wall_time_s=elapsed,
                )

            # Collect output files (anything not input + not run.py)
            output_files = {}
            for fpath in tmp.rglob("*"):
                if fpath.is_file() and fpath.name != "run.py":
                    rel = str(fpath.relative_to(tmp))
                    if files is None or rel not in files:
                        output_files[rel] = fpath.read_bytes()

            elapsed = time.perf_counter() - start
            return ExecutionResult(
                success=proc.returncode == 0,
                exit_code=proc.returncode,
                stdout=proc.stdout,
                stderr=proc.stderr,
                output_files=output_files,
                wall_time_s=elapsed,
            )

    def is_available(self) -> bool:
        try:
            subprocess.run(["python3", "--version"], capture_output=True, timeout=5)
            return True
        except Exception:
            return False
