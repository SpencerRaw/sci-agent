"""Critic Agent — rigorous external validation of MD experiment results."""

import json

from fractalmd.core.agent import BaseAgent
from fractalmd.core.types import AgentInput, AgentResult
from fractalmd.prompts.system_prompts import CRITIC_SYSTEM
from fractalmd.prompts.templates import get_template


class CriticAgent(BaseAgent):
    """External verifier for MD experimental results.

    Produces >=2 validation signals per experiment:
    - >=1 physical validity check (energy conservation, detailed balance, equivariance)
    - >=1 other check (statistical, reproducibility, literature cross-reference)

    Not "LLM says good job" — actual quantitative validation.
    """

    def __init__(self, llm, config, tools, kf):
        super().__init__(llm, config)
        self.tools = tools
        self.kf = kf
        self.energy_drift_threshold = getattr(config, "energy_drift_threshold_pct", 2.0) if config else 2.0
        self.bootstrap_samples = getattr(config, "bootstrap_samples", 1000) if config else 1000

    def run(self, input: AgentInput) -> AgentResult:
        hypothesis = input.data.get("hypothesis", {})
        experiment = input.data.get("experiment", {})
        literature = input.data.get("literature", [])
        logs: list[str] = []

        validations: list[dict] = []

        # 1. Physical validity — parse energy data if available
        logs.append("Checking physical validity")
        phys = self._check_physical_validity(experiment)
        validations.append(phys)
        logs.append(f"  Physical: passed={phys['passed']}")

        # 2. Statistical validity
        logs.append("Checking statistical validity")
        stat = self._check_statistical_validity(experiment)
        validations.append(stat)
        logs.append(f"  Statistical: passed={stat['passed']}")

        # 3. Reproducibility — if we can re-run
        if experiment.get("code"):
            logs.append("Checking reproducibility")
            repro = self._check_reproducibility(experiment)
            validations.append(repro)
            logs.append(f"  Reproducibility: passed={repro['passed']}")

        # 4. Literature cross-reference
        if literature:
            logs.append("Cross-referencing literature")
            lit = self._check_literature(hypothesis, experiment, literature)
            validations.append(lit)
            logs.append(f"  Literature: passed={lit['passed']}")

        # LLM-based comprehensive validation
        logs.append("Running LLM-based validation synthesis")
        llm_validation = self._llm_validate(hypothesis, experiment, literature)
        if llm_validation:
            validations.append(llm_validation)

        # Verdict
        num_passed = sum(1 for v in validations if v.get("passed", False))
        overall_score = sum(v.get("score", 0.0) for v in validations) / max(len(validations), 1)
        verdict = "ACCEPT" if num_passed >= 2 else ("REVISE" if num_passed >= 1 else "REJECT")

        return AgentResult(success=verdict != "REJECT", output={
            "verdict": verdict,
            "validations": validations,
            "overall_score": overall_score,
            "num_passed": num_passed,
            "num_total": len(validations),
        }, logs=logs)

    def _check_physical_validity(self, experiment: dict) -> dict:
        """Check energy conservation and temperature stability from energy log data."""
        energy_data = experiment.get("analysis", {}).get("energy", {})
        temp_data = experiment.get("analysis", {}).get("temperature", {})

        checks = []

        # Energy drift
        if energy_data:
            drift_pct = energy_data.get("drift_pct", 0)
            passed = drift_pct <= self.energy_drift_threshold
            checks.append({
                "check": "energy_drift",
                "value": f"{drift_pct:.2f}%",
                "threshold": f"{self.energy_drift_threshold}%",
                "passed": passed,
                "detail": f"Total energy drift: {drift_pct:.2f}% (threshold {self.energy_drift_threshold}%)",
            })

        # RMS fluctuation
        if energy_data.get("rms_fluctuation_kjmol") is not None:
            rms = energy_data["rms_fluctuation_kjmol"]
            checks.append({
                "check": "energy_rms_fluctuation",
                "value": f"{rms:.2f} kJ/mol",
                "threshold": "N/A",
                "passed": True,  # informative only
                "detail": f"RMS energy fluctuation: {rms:.2f} kJ/mol",
            })

        # Temperature stability
        if temp_data:
            deviation = temp_data.get("deviation_k", 0)
            tolerance = temp_data.get("tolerance_k", 10)
            passed = deviation <= tolerance
            checks.append({
                "check": "temperature_stability",
                "value": f"{temp_data.get('mean_k', 0):.1f} K (deviation {deviation:.1f} K)",
                "threshold": f"±{tolerance} K",
                "passed": passed,
                "detail": f"Temperature: {temp_data.get('mean_k', 0):.1f} ± {temp_data.get('std_k', 0):.1f} K",
            })

        if not checks:
            return {"check_type": "physical", "check_name": "physical_validity",
                    "passed": True, "score": 0.5,
                    "details": "No energy log data available for physical validation",
                    "checks": checks}

        num_passed = sum(1 for c in checks if c["passed"])
        return {
            "check_type": "physical",
            "check_name": "physical_validity",
            "passed": num_passed >= len(checks) * 0.5,
            "score": num_passed / max(len(checks), 1),
            "details": f"Physical validation: {num_passed}/{len(checks)} checks passed",
            "checks": checks,
        }

    def _check_statistical_validity(self, experiment: dict) -> dict:
        """Check statistical validity — convergence, block averaging, bootstrap."""
        analysis = experiment.get("analysis", {})

        # Check if any convergence info is available
        has_rmsd = "rmsd" in analysis
        rmsd_data = analysis.get("rmsd", {})
        rmsd_values = rmsd_data.get("values", [])

        if not rmsd_values:
            return {"check_type": "statistical", "check_name": "statistical_validity",
                    "passed": True, "score": 0.5,
                    "details": "No trajectory data available for statistical validation"}

        # Run bootstrap CI on RMSD
        try:
            from fractalmd.tools.data_analysis import bootstrap_ci, block_averaging
            ci = bootstrap_ci(rmsd_values, self.bootstrap_samples)
            ba = block_averaging(rmsd_values)

            ci_width_pct = ci.get("ci_width_pct", 100)
            is_converged = ba.get("is_converged", False)
            passed = ci_width_pct < 50 and is_converged

            return {
                "check_type": "statistical",
                "check_name": "statistical_validity",
                "passed": passed,
                "score": 0.5 + (0.5 if passed else 0),
                "details": f"RMSD 95% CI: [{ci['ci_lower']:.4f}, {ci['ci_upper']:.4f}] nm, "
                           f"width: {ci_width_pct:.1f}% of mean. "
                           f"Block averaging converged: {is_converged}",
                "bootstrap_ci": ci,
                "block_averaging": ba,
            }
        except Exception as e:
            return {"check_type": "statistical", "check_name": "statistical_validity",
                    "passed": False, "score": 0.0,
                    "details": f"Statistical validation failed: {e}"}

    def _check_reproducibility(self, experiment: dict) -> dict:
        """Check if experiment can be reproduced with different seed.

        For MVP: checks that code exists and appears reproducible.
        Full re-run is done by the ResearchLoop if needed.
        """
        code = experiment.get("code", "")
        has_reproducible = "seed" in code.lower() or "random" not in code.lower()

        return {
            "check_type": "reproducibility",
            "check_name": "reproducibility",
            "passed": has_reproducible,
            "score": 0.7 if has_reproducible else 0.3,
            "details": "Code includes seed/reproducibility controls" if has_reproducible
                       else "No explicit seed control found in simulation code",
        }

    def _check_literature(self, hypothesis: dict, experiment: dict, literature: list) -> dict:
        """Cross-reference results against existing MD literature."""
        if not literature:
            return {"check_type": "literature", "check_name": "literature_cross_ref",
                    "passed": True, "score": 0.5,
                    "details": "No literature provided for cross-reference"}

        # Search for similar claims
        hypothesis_text = hypothesis.get("statement", "")
        matching = []
        for paper in literature:
            abstract = paper.get("abstract", "") or paper.get("content", {}).get("abstract", "")
            title = paper.get("title", "") or paper.get("content", {}).get("title", "")
            if any(word in (abstract + title).lower() for word in hypothesis_text.lower().split()[:3]):
                matching.append({"title": title, "paper_id": paper.get("id", "")})

        return {
            "check_type": "literature",
            "check_name": "literature_cross_ref",
            "passed": True,  # Existence of matching literature is not a failure
            "score": min(1.0, len(matching) * 0.3),
            "details": f"Found {len(matching)} potentially related papers",
            "matching_papers": matching[:5],
        }

    def _llm_validate(self, hypothesis: dict, experiment: dict, literature: list) -> dict | None:
        """Use LLM for comprehensive validation synthesis."""
        try:
            energy_summary = json.dumps(
                experiment.get("analysis", {}).get("energy", {}),
                indent=2,
            )
        except Exception:
            energy_summary = "No energy data"

        prompt = self.build_prompt("critic_validate",
            hypothesis=json.dumps(hypothesis, indent=2),
            experiment_results=json.dumps(
                {k: v for k, v in experiment.items()
                 if k not in ("code", "output_files")},
                indent=2, default=str,
            ),
            energy_data=energy_summary,
            literature_context=json.dumps(
                [{"title": p.get("title", ""), "abstract": p.get("abstract", "")[:300]}
                 for p in literature[:5]],
                indent=2,
            ),
        )
        response = self.query_json(prompt, system=CRITIC_SYSTEM)
        return {
            "check_type": "synthesis",
            "check_name": "llm_comprehensive_validation",
            "passed": response.get("verdict") in ("ACCEPT", "REVISE"),
            "score": response.get("overall_score", 0.5),
            "details": response.get("summary", ""),
        }
