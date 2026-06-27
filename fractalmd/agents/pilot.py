"""Pilot Agent — MD experiment execution, crash recovery, analysis, and paper drafting."""

import json
import time
from pathlib import Path

from fractalmd.core.agent import BaseAgent
from fractalmd.core.types import AgentInput, AgentResult
from fractalmd.sandbox.backend import ExecutionBackend, ResourceQuota
from fractalmd.prompts.system_prompts import PILOT_SYSTEM
from fractalmd.prompts.md_docs import OPENMM_API_REFERENCE, ML_API_REFERENCE


ERROR_CLASSIFICATION_PROMPT = """Classify this code execution error into one of these categories:

- import_error: Missing Python package, ModuleNotFoundError, cannot import
- shape_mismatch: Tensor dimension mismatch, broadcasting error
- oom: CUDA out of memory, insufficient GPU/CPU memory
- cuda_error: CUDA runtime error, device mismatch
- convergence_error: Loss not decreasing, NaN loss, exploding gradients
- numeric_instability: NaN or Inf in tensors, division by zero
- syntax_error: Python syntax error, wrong API usage
- simulation_crash: MD simulation error (NaN energies, constraint violations)
- timeout: Execution exceeded time limit
- unknown: Any other error

Error traceback:
{stderr}

Return a JSON object with: {{"category": "...", "explanation": "..."}}"""


class PilotAgent(BaseAgent):
    """Executes MD experiments: generate code → execute → debug → analyze → write paper.

    The Pilot is the workhorse. Its run() method executes a 5-phase pipeline:
    1. Generate OpenMM simulation code from hypothesis + system config
    2. Execute in sandbox with automatic crash recovery
    3. Analyze trajectory and energy data
    4. Generate paper draft (LaTeX)
    """

    def __init__(self, llm, config, sandbox: ExecutionBackend, tools, kf):
        super().__init__(llm, config)
        self.sandbox = sandbox
        self.tools = tools
        self.kf = kf
        self.max_retries = getattr(config, "max_code_retries", 5) if config else 5

    def run(self, input: AgentInput) -> AgentResult:
        hypothesis = input.data.get("hypothesis", {})
        system_config = input.data.get("system_config", {})
        output_dir = input.data.get("output_dir", "./output")
        logs: list[str] = []

        # Phase 1: Generate MD simulation code
        logs.append("Phase 1: Generating MD simulation code")
        code = self._generate_code(hypothesis, system_config)
        logs.append(f"Generated {len(code)} chars of Python code")

        # Phase 2-3: Execute with crash-recovery loop
        logs.append("Phase 2: Executing in sandbox")
        result = self._execute_with_recovery(code, system_config, logs)

        if not result.success:
            return AgentResult(
                success=False, output={}, logs=logs,
                error=f"MD simulation failed after {self.max_retries} retry attempts",
            )

        # Phase 4: Analyze trajectory data
        logs.append("Phase 4: Analyzing trajectory data")
        analysis = self._analyze_results(hypothesis, result, system_config)
        logs.append("Analysis complete")

        # Phase 5: Generate paper draft
        logs.append("Phase 5: Generating paper draft")
        paper_draft = self._generate_paper_draft(hypothesis, result, analysis, system_config)
        logs.append(f"Paper draft: {len(paper_draft)} chars")

        return AgentResult(success=True, output={
            "code": code,
            "exit_code": result.exit_code,
            "wall_time_s": result.wall_time_s,
            "gpu_metrics": result.gpu_metrics,
            "output_files": list(result.output_files.keys()),
            "analysis": analysis,
            "paper_draft": paper_draft,
        }, logs=logs, wall_time_s=result.wall_time_s)

    # ── Phase 1: Code Generation ──────────────────────────────

    def _generate_code(self, hypothesis: dict, system_config: dict) -> str:
        """Generate a complete, runnable OpenMM simulation script."""
        prompt = self.build_prompt("pilot_code_gen",
            hypothesis=json.dumps(hypothesis, indent=2),
            system_config=json.dumps(system_config, indent=2),
            md_api_docs=OPENMM_API_REFERENCE + "\n" + ML_API_REFERENCE,
        )
        response = self.query(prompt, system=PILOT_SYSTEM)
        return self._extract_code(response)

    def _extract_code(self, response: str) -> str:
        """Extract Python code from LLM response, stripping markdown fences."""
        text = response.strip()
        if text.startswith("```python"):
            text = text[9:]
        elif text.startswith("```"):
            text = text[3:]
        if text.endswith("```"):
            text = text[:-3]
        return text.strip()

    # ── Phase 2-3: Execution with Crash Recovery ──────────────

    def _execute_with_recovery(self, code: str, system_config: dict,
                                logs: list[str]) -> "ExecutionResult":
        """Execute code with automatic crash detection and LLM-driven fixes."""
        q = ResourceQuota(
            max_time_s=getattr(self.config, "simulation_timeout_s", 7200) if self.config else 7200,
            max_cost_usd=15.0,
            max_gpu_memory_mb=24000,
        )

        for attempt in range(1, self.max_retries + 1):
            result = self.sandbox.execute(code, quota=q)
            if result.success:
                logs.append(f"Attempt {attempt}: SUCCESS ({result.wall_time_s:.0f}s)")
                return result

            error_category = self._classify_error(result.stderr)
            logs.append(f"Attempt {attempt}: FAILED — {error_category}")
            logs.append(f"  stderr: {result.stderr[:300]}")

            if attempt < self.max_retries:
                code = self._generate_fix(code, result.stderr, error_category, attempt)
                logs.append(f"  Generated fix ({len(code)} chars)")

        return result

    def _classify_error(self, stderr: str) -> str:
        """Classify MD simulation errors for targeted debugging."""
        # Fast path: keyword-based classification before trying LLM
        stderr_lower = stderr.lower()

        if "modulenotfounderror" in stderr_lower or "importerror" in stderr_lower:
            return "import_error"
        if "syntaxerror" in stderr_lower or "indentationerror" in stderr_lower:
            return "syntax_error"
        if "out of memory" in stderr_lower or "cuda out of memory" in stderr_lower:
            return "oom"
        if "cuda" in stderr_lower and "error" in stderr_lower:
            return "cuda_error"
        if "shape" in stderr_lower and ("mismatch" in stderr_lower or "mat1" in stderr_lower or "mat2" in stderr_lower):
            return "shape_mismatch"
        if "nan" in stderr_lower and ("loss" in stderr_lower or "gradient" in stderr_lower or "tensor" in stderr_lower):
            return "numeric_instability"
        if "nan" in stderr_lower and ("energy" in stderr_lower or "force" in stderr_lower):
            return "simulation_crash"
        if "particle coordinate is nan" in stderr_lower:
            return "simulation_crash"
        if "constraint" in stderr_lower and ("error" in stderr_lower or "violat" in stderr_lower):
            return "simulation_crash"
        if "could not find template" in stderr_lower or "no template found" in stderr_lower:
            return "simulation_crash"
        if "timed out" in stderr_lower or "timeout" in stderr_lower:
            return "timeout"

        # LLM-based classification for ambiguous errors
        try:
            resp = self.query_json(
                ERROR_CLASSIFICATION_PROMPT.format(stderr=stderr[:2000])
            )
            return resp.get("category", "unknown")
        except Exception:
            return "unknown"

    def _generate_fix(self, original_code: str, stderr: str,
                      error_category: str, attempt: int) -> str:
        """Ask LLM to fix the code given the error traceback."""
        prompt = self.build_prompt("pilot_debug",
            original_code=original_code,
            error_traceback=stderr[:3000],
            error_category=error_category,
            attempt=attempt,
        )
        response = self.query(prompt, system=PILOT_SYSTEM)
        return self._extract_code(response)

    # ── Phase 4: Analysis ─────────────────────────────────────

    def _analyze_results(self, hypothesis: dict, result: "ExecutionResult",
                         system_config: dict) -> dict:
        """Analyze trajectory data — energy conservation, observables, convergence."""
        analysis = {
            "hypothesis": hypothesis.get("statement", ""),
            "wall_time_s": result.wall_time_s,
        }

        # Parse energy log if available
        if "energy.log" in result.output_files:
            import tempfile, os
            with tempfile.TemporaryDirectory() as td:
                log_path = os.path.join(td, "energy.log")
                with open(log_path, "wb") as f:
                    f.write(result.output_files["energy.log"])
                try:
                    from fractalmd.tools.md_analysis import parse_energy_log
                    energy_data = parse_energy_log(log_path)
                    analysis["energy"] = energy_data.get("energy_drift", {})
                    analysis["temperature"] = energy_data.get("temperature_stability", {})
                except Exception as e:
                    analysis["energy_parse_error"] = str(e)

        # Analyze trajectory if available
        traj_file = None
        topo_file = None
        for name in result.output_files:
            if name.endswith(".dcd") or name.endswith(".xtc"):
                traj_file = name
            if name.endswith(".pdb"):
                topo_file = name

        if traj_file and topo_file:
            import tempfile, os
            with tempfile.TemporaryDirectory() as td:
                traj_path = os.path.join(td, traj_file)
                topo_path = os.path.join(td, topo_file)
                with open(traj_path, "wb") as f:
                    f.write(result.output_files[traj_file])
                with open(topo_path, "wb") as f:
                    f.write(result.output_files[topo_file])
                try:
                    from fractalmd.tools.md_analysis import analyze_trajectory
                    traj_analysis = analyze_trajectory(topo_path, traj_path)
                    analysis.update(traj_analysis)
                except Exception as e:
                    analysis["trajectory_parse_error"] = str(e)

        # LLM-based interpretation
        try:
            interpretation_prompt = self.build_prompt("pilot_analyze",
                hypothesis=json.dumps(hypothesis, indent=2),
                output_dir="output/",
                trajectory_path=traj_file or "N/A",
                energy_log_path="energy.log" if "energy.log" in result.output_files else "N/A",
            )
            analysis["interpretation"] = self.query(interpretation_prompt)
        except Exception:
            analysis["interpretation"] = "LLM interpretation unavailable"

        return analysis

    # ── Phase 5: Paper Draft ──────────────────────────────────

    def _generate_paper_draft(self, hypothesis: dict, result: "ExecutionResult",
                               analysis: dict, system_config: dict) -> str:
        """Generate a LaTeX paper draft from experiment results."""
        method_desc = f"""System: {system_config.get('name', 'unknown')}
Force field: {system_config.get('forcefield_files', ['unknown'])}
Temperature: {system_config.get('temperature_k', 300)} K
Timestep: {system_config.get('timestep_fs', 2.0)} fs
Production steps: {system_config.get('produce_steps', 500000)}
Wall time: {result.wall_time_s:.0f} s"""

        analysis_summary = json.dumps({
            k: v for k, v in analysis.items()
            if k not in ("interpretation", "rmsd", "phi_psi", "free_energy_landscape",
                         "cluster_populations", "trajectory_stats")
        }, indent=2)

        prompt = self.build_prompt("pilot_paper",
            hypothesis=json.dumps(hypothesis, indent=2),
            analysis_results=analysis_summary,
            method_description=method_desc,
        )
        return self.query(prompt, system=PILOT_SYSTEM)
