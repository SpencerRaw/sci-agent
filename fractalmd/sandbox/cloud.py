"""Cloud execution backend — SSH to cloud GPU instance.

Executes MD simulation code on a remote GPU server via SSH/SFTP.
Includes GPU monitoring via nvidia-smi.
"""

from __future__ import annotations

import logging
import os
import tempfile
import time
from pathlib import Path

from fractalmd.sandbox.backend import ExecutionBackend, ExecutionResult, ResourceQuota

logger = logging.getLogger("fractalmd.sandbox.cloud")


class CloudExecutionBackend(ExecutionBackend):
    """Execute Python scripts on a cloud GPU instance via SSH.

    Workflow:
      1. SFTP code + input files to remote temp directory
      2. SSH: run ``python3 run.py`` with timeout
      3. Poll nvidia-smi for GPU metrics during execution
      4. SFTP output files back
      5. Clean up remote temp directory

    Requires paramiko for SSH/SFTP.
    """

    def __init__(self, host: str, user: str = "ubuntu",
                 key_path: str = "~/.ssh/cloud_gpu_rsa", gpu_id: int = 0,
                 password: str | None = None):
        self.host = host
        self.user = user
        self.key_path = os.path.expanduser(key_path)
        self.gpu_id = gpu_id
        self.password = password
        self._available: bool | None = None

    # ── public API ────────────────────────────────────────────

    def execute(
        self,
        code: str,
        files: dict[str, bytes] | None = None,
        quota: ResourceQuota | None = None,
    ) -> ExecutionResult:
        quota = quota or ResourceQuota()
        start = time.perf_counter()

        ssh, sftp = self._connect()
        if ssh is None:
            elapsed = time.perf_counter() - start
            return ExecutionResult(
                success=False, exit_code=-1,
                stdout="", stderr="SSH connection failed",
                wall_time_s=elapsed,
            )

        remote_dir = None
        try:
            # 1. Create remote temp directory
            remote_dir = self._make_remote_dir(ssh)

            # 2. Upload code
            self._upload_str(sftp, f"{remote_dir}/run.py", code)

            # 3. Upload input files
            if files:
                for name, content in files.items():
                    remote_path = f"{remote_dir}/{name}"
                    self._ensure_remote_dir(ssh, str(Path(remote_path).parent))
                    self._upload_bytes(sftp, remote_path, content)

            # 4. Execute remotely
            stdout, stderr, exit_code, gpu_metrics = self._remote_execute(
                ssh, remote_dir, quota
            )

            # 5. Download output files
            output_files = self._download_outputs(sftp, ssh, remote_dir)

            elapsed = time.perf_counter() - start
            logger.info(
                f"Cloud execution: exit={exit_code}, "
                f"gpu_util={gpu_metrics.get('utilization_pct', 'N/A')}%, "
                f"wall_time={elapsed:.1f}s"
            )

            return ExecutionResult(
                success=exit_code == 0,
                exit_code=exit_code,
                stdout=stdout,
                stderr=stderr,
                output_files=output_files,
                gpu_metrics=gpu_metrics,
                wall_time_s=elapsed,
            )

        except Exception as e:
            logger.error(f"Cloud execution error: {e}")
            elapsed = time.perf_counter() - start
            return ExecutionResult(
                success=False, exit_code=-1,
                stdout="", stderr=str(e),
                wall_time_s=elapsed,
            )
        finally:
            # Cleanup
            if remote_dir:
                try:
                    ssh.exec_command(f"rm -rf {remote_dir}", timeout=10)
                except Exception:
                    pass
            sftp.close()
            ssh.close()

    def is_available(self) -> bool:
        if self._available is not None:
            return self._available
        ssh, _ = self._connect()
        self._available = ssh is not None
        if ssh:
            ssh.close()
        return self._available

    # ── SSH / SFTP helpers ────────────────────────────────────

    def _connect(self) -> tuple:
        """Establish SSH + SFTP connection. Returns (ssh, sftp) or (None, None)."""
        try:
            import paramiko

            ssh = paramiko.SSHClient()
            ssh.set_missing_host_key_policy(paramiko.WarningPolicy())
            ssh.connect(
                self.host,
                username=self.user,
                key_filename=self.key_path if os.path.exists(self.key_path) else None,
                password=self.password,
                timeout=15,
            )
            sftp = ssh.open_sftp()
            return ssh, sftp
        except ImportError:
            logger.error("paramiko not installed. Run: pip install paramiko")
            return None, None
        except Exception as e:
            logger.error(f"SSH connection to {self.host} failed: {e}")
            return None, None

    @staticmethod
    def _make_remote_dir(ssh) -> str:
        _, stdout, _ = ssh.exec_command("mktemp -d /tmp/fractalmd_XXXXXX", timeout=10)
        return stdout.read().decode().strip()

    @staticmethod
    def _ensure_remote_dir(ssh, path: str) -> None:
        ssh.exec_command(f"mkdir -p {path}", timeout=10)

    @staticmethod
    def _upload_str(sftp, remote_path: str, content: str) -> None:
        with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
            f.write(content)
            tmp_path = f.name
        try:
            sftp.put(tmp_path, remote_path)
        finally:
            os.unlink(tmp_path)

    @staticmethod
    def _upload_bytes(sftp, remote_path: str, content: bytes) -> None:
        with tempfile.NamedTemporaryFile(mode="wb", delete=False) as f:
            f.write(content)
            tmp_path = f.name
        try:
            sftp.put(tmp_path, remote_path)
        finally:
            os.unlink(tmp_path)

    def _remote_execute(
        self, ssh, remote_dir: str, quota: ResourceQuota
    ) -> tuple[str, str, int, dict]:
        """Run the script remotely and collect stdout, stderr, exit code, GPU metrics."""
        timeout = quota.max_time_s

        cmd = (
            f"cd {remote_dir} && "
            f"CUDA_VISIBLE_DEVICES={self.gpu_id} "
            f"python3 run.py"
        )

        # Start GPU monitoring in background
        gpu_log = f"{remote_dir}/gpu_metrics.log"
        ssh.exec_command(
            f"nohup bash -c '"
            f"while true; do "
            f"nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu "
            f"--format=csv,noheader,nounits >> {gpu_log}; "
            f"sleep 2; "
            f"done' &>/dev/null &"
        )
        # Give the monitor a moment to start
        time.sleep(0.5)

        # Execute the simulation
        _, stdout_chan, stderr_chan = ssh.exec_command(cmd, timeout=timeout)

        stdout = stdout_chan.read().decode(errors="replace")
        stderr = stderr_chan.read().decode(errors="replace")
        exit_code = stdout_chan.channel.recv_exit_status()

        # Kill nvidia-smi background process
        ssh.exec_command("pkill -f 'nvidia-smi --query-gpu'", timeout=5)

        # Parse GPU metrics
        gpu_metrics = self._parse_gpu_log(ssh, gpu_log)

        return stdout, stderr, exit_code, gpu_metrics

    @staticmethod
    def _parse_gpu_log(ssh, log_path: str) -> dict:
        """Parse nvidia-smi log into aggregate GPU metrics."""
        try:
            _, stdout, _ = ssh.exec_command(f"cat {log_path}", timeout=10)
            lines = stdout.read().decode(errors="replace").strip().split("\n")
            if not lines or lines == [""]:
                return {}

            utils, mems_used, mems_total, temps = [], [], [], []
            for line in lines:
                parts = [x.strip() for x in line.split(",")]
                if len(parts) >= 4:
                    try:
                        utils.append(float(parts[0]))
                        mems_used.append(float(parts[1]))
                        mems_total.append(float(parts[2]))
                        temps.append(float(parts[3]))
                    except ValueError:
                        continue

            if not utils:
                return {}

            return {
                "utilization_pct": round(sum(utils) / len(utils), 1),
                "utilization_max_pct": round(max(utils), 1),
                "memory_used_mb": round(sum(mems_used) / len(mems_used), 1),
                "memory_max_mb": round(max(mems_used), 1),
                "memory_total_mb": round(mems_total[0]) if mems_total else 0,
                "temperature_c": round(sum(temps) / len(temps), 1),
                "temperature_max_c": round(max(temps), 1),
                "samples": len(utils),
            }
        except Exception as e:
            logger.warning(f"Failed to parse GPU log: {e}")
            return {}

    @staticmethod
    def _download_outputs(sftp, ssh, remote_dir: str) -> dict[str, bytes]:
        """Download all output files from remote temp directory."""
        output_files = {}
        try:
            _, stdout, _ = ssh.exec_command(f"find {remote_dir} -type f", timeout=10)
            file_list = stdout.read().decode(errors="replace").strip().split("\n")

            for remote_path in file_list:
                if not remote_path:
                    continue
                fname = str(Path(remote_path).relative_to(remote_dir))
                if fname in ("run.py", "gpu_metrics.log"):
                    continue
                try:
                    with tempfile.NamedTemporaryFile(mode="wb", delete=False) as f:
                        sftp.get(remote_path, f.name)
                        tmp_path = f.name
                    content = Path(tmp_path).read_bytes()
                    os.unlink(tmp_path)
                    output_files[fname] = content
                except Exception as e:
                    logger.warning(f"Failed to download {fname}: {e}")
        except Exception as e:
            logger.error(f"Failed to list remote directory: {e}")

        return output_files
