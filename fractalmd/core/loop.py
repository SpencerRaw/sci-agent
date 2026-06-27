"""ResearchLoop — orchestrates the Architect → Pilot → Critic pipeline."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from fractalmd.core.types import AgentInput, AgentResult
from fractalmd.knowledge.models import KnowledgeNode, NodeType


logger = logging.getLogger("fractalmd.loop")


class LoopPhase(Enum):
    ARCHITECT = "architect"
    PILOT = "pilot"
    CRITIC = "critic"
    COMPLETE = "complete"


@dataclass
class LoopState:
    phase: LoopPhase = LoopPhase.ARCHITECT
    task: dict = field(default_factory=dict)
    hypotheses: list[dict] = field(default_factory=list)
    experiments: list[dict] = field(default_factory=list)
    validations: list[dict] = field(default_factory=list)
    insights: list[dict] = field(default_factory=list)
    iteration: int = 0
    history: list[dict] = field(default_factory=list)


@dataclass
class LoopResult:
    success: bool
    state: LoopState = field(default_factory=LoopState)
    error: str | None = None
    wall_time_s: float = 0.0


class ResearchLoop:
    """Orchestrates the Architect → Pilot → Critic research cycle.

    The loop is a state machine. Each phase's output becomes the next phase's input.
    Knowledge Forest stores intermediate results and provides literature context.

    Usage:
        loop = ResearchLoop(architect, pilot, critic, knowledge_forest, sandbox, tools)
        result = loop.run(task_definition)
    """

    def __init__(self, architect, pilot, critic, kf, sandbox, tools):
        self.architect = architect
        self.pilot = pilot
        self.critic = critic
        self.kf = kf
        self.sandbox = sandbox
        self.tools = tools

    def run(self, task: dict) -> LoopResult:
        """Execute one complete research cycle.

        Args:
            task: {
                "domain": str (e.g., "enhanced_sampling"),
                "system": str (e.g., "alanine_dipeptide"),
                "description": str (human-readable),
                "system_config": dict (OpenMM system parameters),
            }

        Returns:
            LoopResult with full pipeline output.
        """
        start_time = time.perf_counter()
        state = LoopState(phase=LoopPhase.ARCHITECT, task=task)

        try:
            # ── Phase 1: Architect ────────────────────────────
            self._phase_architect(state)

            if not state.hypotheses:
                return LoopResult(success=False, state=state,
                                  error="Architect generated no valid hypotheses")

            # ── Phase 2: Pilot (per hypothesis) ───────────────
            self._phase_pilot(state)

            if not state.experiments:
                return LoopResult(success=False, state=state,
                                  error="Pilot produced no successful experiments")

            # ── Phase 3: Critic ───────────────────────────────
            self._phase_critic(state)

            # ── Paper draft from best hypothesis ──────────────
            self._save_paper(state, task)

            state.phase = LoopPhase.COMPLETE
            elapsed = time.perf_counter() - start_time
            logger.info(f"Research loop complete in {elapsed:.0f}s — "
                        f"{len(state.hypotheses)} hypotheses, "
                        f"{len(state.experiments)} experiments, "
                        f"{len(state.insights)} insights")

            return LoopResult(success=True, state=state, wall_time_s=elapsed)

        except Exception as e:
            logger.error(f"Research loop failed: {e}")
            elapsed = time.perf_counter() - start_time
            return LoopResult(success=False, state=state, error=str(e), wall_time_s=elapsed)

    def _phase_architect(self, state: LoopState) -> None:
        """Generate hypotheses from task + literature."""
        logger.info("Phase 1: Architect generating hypotheses")

        # Gather literature from Knowledge Forest
        literature = self.kf.search_papers(state.task.get("domain", ""), limit=10)
        logger.info(f"  Found {len(literature)} papers in Knowledge Forest")

        result = self.architect.run(AgentInput(data={
            "task": state.task,
            "literature": [n.content for n in literature],
        }))

        if result.success:
            state.hypotheses = result.output.get("hypotheses", [])
            logger.info(f"  Generated {len(state.hypotheses)} hypotheses")

            # Store hypotheses in Knowledge Forest
            for h in state.hypotheses:
                self.kf.create_node(KnowledgeNode(
                    node_type=NodeType.HYPOTHESIS,
                    title=h.get("statement", "")[:100],
                    content=h,
                    tags=[state.task.get("domain", ""), "hypothesis"],
                ))
        else:
            logger.error(f"  Architect failed: {result.error}")

    def _phase_pilot(self, state: LoopState) -> None:
        """Execute experiments for each hypothesis."""
        logger.info(f"Phase 2: Pilot executing {len(state.hypotheses)} experiments")
        system_config = state.task.get("system_config", {})

        for i, hyp in enumerate(state.hypotheses):
            logger.info(f"  Hypothesis {i+1}/{len(state.hypotheses)}: {hyp.get('statement', '')[:80]}")
            output_dir = f"output/experiment_{i+1}"

            result = self.pilot.run(AgentInput(data={
                "hypothesis": hyp,
                "system_config": system_config,
                "output_dir": output_dir,
                "hypothesis_index": i,
            }))

            experiment_data = {
                "hypothesis": hyp,
                "success": result.success,
                "output": result.output,
                "error": result.error,
                "wall_time_s": result.wall_time_s,
            }
            state.experiments.append(experiment_data)

            # Store in Knowledge Forest
            self.kf.create_node(KnowledgeNode(
                node_type=NodeType.EXPERIMENT,
                title=f"Experiment: {hyp.get('statement', '')[:80]}",
                content=experiment_data,
                tags=[state.task.get("domain", ""), "experiment",
                      "success" if result.success else "failed"],
            ))

            if result.success:
                logger.info(f"    SUCCESS ({result.wall_time_s:.0f}s)")
            else:
                logger.warning(f"    FAILED: {result.error}")

    def _phase_critic(self, state: LoopState) -> None:
        """Validate each successful experiment."""
        successful = [e for e in state.experiments if e["success"]]
        logger.info(f"Phase 3: Critic validating {len(successful)} experiments")

        for i, exp in enumerate(successful):
            logger.info(f"  Validating experiment {i+1}")

            result = self.critic.run(AgentInput(data={
                "hypothesis": exp["hypothesis"],
                "experiment": exp["output"],
                "literature": [],
            }))

            validation = {
                "hypothesis": exp["hypothesis"],
                "verdict": result.output.get("verdict", "UNKNOWN"),
                "validations": result.output.get("validations", []),
                "overall_score": result.output.get("overall_score", 0),
            }
            state.validations.append(validation)

            # Extract insights
            insights = self._extract_insights(exp, validation)
            state.insights.extend(insights)

            logger.info(f"    Verdict: {validation['verdict']}, Score: {validation['overall_score']:.2f}")

    def _extract_insights(self, experiment: dict, validation: dict) -> list[dict]:
        """Extract structured insights from experiment + validation."""
        insights = []

        # Physical validity insight
        phys = [v for v in validation.get("validations", [])
                if v.get("check_type") == "physical"]
        if phys:
            insights.append({
                "type": "physical_validity",
                "statement": f"Physical validity: {'PASSED' if phys[0].get('passed') else 'FAILED'}",
                "evidence": phys[0].get("details", ""),
            })

        # Statistical insight
        stat = [v for v in validation.get("validations", [])
                if v.get("check_type") == "statistical"]
        if stat:
            insights.append({
                "type": "convergence",
                "statement": f"Statistical convergence: {'PASSED' if stat[0].get('passed') else 'FAILED'}",
                "evidence": stat[0].get("details", ""),
            })

        # Wall-time insight
        wall_time = experiment.get("wall_time_s", 0)
        if wall_time > 0:
            ns_per_day = experiment.get("output", {}).get("analysis", {})
            insights.append({
                "type": "performance",
                "statement": f"Experiment completed in {wall_time:.0f}s",
                "evidence": f"Wall time: {wall_time:.0f}s",
            })

        for insight in insights:
            self.kf.create_node(KnowledgeNode(
                node_type=NodeType.INSIGHT,
                title=insight["statement"][:100],
                content=insight,
                tags=[self.state.task.get("domain", "") if hasattr(self, 'state') else ""],
            ))

        return insights

    def _save_paper(self, state: LoopState, task: dict) -> None:
        """Save the best paper draft to disk."""
        output_dir = Path("output")
        output_dir.mkdir(exist_ok=True)

        paper_drafts = []
        for exp in state.experiments:
            if exp["success"] and exp["output"].get("paper_draft"):
                paper_drafts.append(exp["output"]["paper_draft"])

        if not paper_drafts:
            # Generate a summary paper from all hypotheses
            paper_drafts = [self._generate_summary_paper(state, task)]

        paper_path = output_dir / f"paper_{task.get('domain', 'research')}.tex"
        paper_path.write_text(paper_drafts[0])
        logger.info(f"Paper draft saved to {paper_path}")

    def _generate_summary_paper(self, state: LoopState, task: dict) -> str:
        """Generate a summary paper when no single experiment has one."""
        sections = [
            r"\title{Automated MD Study: " + task.get("domain", "Research").replace("_", " ").title() + "}",
            r"\author{Fractal Science}",
            r"\date{\today}",
            r"\begin{document}",
            r"\maketitle",
            r"\begin{abstract}",
            f"Automated molecular dynamics investigation of {task.get('domain', '')} "
            f"using the {task.get('system', 'unknown')} system. "
            f"Generated {len(state.hypotheses)} hypotheses and ran "
            f"{len(state.experiments)} experiments with "
            f"{sum(1 for e in state.experiments if e['success'])} successful completions.",
            r"\end{abstract}",
        ]

        for i, hyp in enumerate(state.hypotheses):
            sections.append(rf"\section{{Hypothesis {i+1}}}")
            sections.append(hyp.get("statement", ""))
            sections.append(rf"\subsection{{Method}}")
            sections.append(hyp.get("method", ""))

        sections.append(r"\end{document}")
        return "\n\n".join(sections)
