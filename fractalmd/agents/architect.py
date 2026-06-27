"""Architect Agent — SPICE-style hypothesis generation grounded in MD literature."""

import json

from fractalmd.core.agent import BaseAgent
from fractalmd.core.types import AgentInput, AgentResult
from fractalmd.prompts.system_prompts import ARCHITECT_SYSTEM


class ArchitectAgent(BaseAgent):
    """Generates research hypotheses grounded in MD literature.

    MVP scope: SPICE-style corpus grounding, no Difficulty Curator yet.
    Input: task description + literature from Knowledge Forest.
    Output: ranked list of hypotheses {statement, rationale, method, ...}
    """

    def __init__(self, llm, config, tools, kf):
        super().__init__(llm, config)
        self.tools = tools
        self.kf = kf
        self.max_hypotheses = getattr(config, "max_hypotheses_per_task", 3) if config else 3

    def run(self, input: AgentInput) -> AgentResult:
        task = input.data.get("task", {})
        literature = input.data.get("literature", [])
        logs: list[str] = []

        # 1. Build SPICE-style grounding context from literature
        logs.append("Building literature grounding context")
        grounding = self._build_grounding(task, literature)
        logs.append(f"Grounding: {len(grounding)} chars from {len(literature)} papers")

        # 2. Search for additional literature if needed
        if len(literature) < 3:
            logs.append("Searching for additional MD literature")
            try:
                from fractalmd.tools.literature import search_md_literature
                topic = task.get("domain", "enhanced sampling")
                lit_results = search_md_literature(topic, max_results=5)
                extra_papers = lit_results.get("semantic_scholar", [])[:3]
                if extra_papers:
                    for p in extra_papers:
                        grounding += f"\n\nPaper: {p.get('title', '')}\n{p.get('abstract', '')[:500]}"
                    logs.append(f"Added {len(extra_papers)} papers from literature search")
            except Exception as e:
                logs.append(f"Literature search failed: {e}")

        # 3. Generate hypotheses
        logs.append(f"Generating up to {self.max_hypotheses} hypotheses")
        hypotheses = self._generate_hypotheses(task, grounding)
        logs.append(f"Generated {len(hypotheses)} hypotheses")

        return AgentResult(success=len(hypotheses) > 0, output={
            "task_domain": task.get("domain", "unknown"),
            "hypotheses": hypotheses,
            "literature_count": len(literature),
        }, logs=logs)

    def _build_grounding(self, task: dict, literature: list) -> str:
        """Build SPICE-style corpus grounding context for hypothesis generation.

        Extracts key findings, methods, and open questions from literature.
        """
        parts = []
        domain = task.get("domain", "")
        description = task.get("description", "")

        parts.append(f"## Research Domain: {domain}")
        parts.append(f"## Task Description: {description}")

        if literature:
            parts.append("\n## Relevant Literature\n")
            for i, paper in enumerate(literature):
                if isinstance(paper, dict):
                    title = paper.get("title", "") or paper.get("content", {}).get("title", "")
                    abstract = paper.get("abstract", "") or paper.get("content", {}).get("abstract", "")
                    if title:
                        parts.append(f"\n### Paper {i+1}: {title}")
                    if abstract:
                        parts.append(f"{abstract[:800]}")
                elif hasattr(paper, "title"):
                    parts.append(f"\n### Paper {i+1}: {paper.title}")
                    content = getattr(paper, "content", {})
                    if isinstance(content, dict):
                        abstract = content.get("abstract", "")
                        if abstract:
                            parts.append(f"{abstract[:800]}")

        return "\n".join(parts)

    def _generate_hypotheses(self, task: dict, grounding: str) -> list[dict]:
        """Use LLM to generate hypotheses from grounding context."""
        prompt = self.build_prompt("architect_generate",
            task_domain=task.get("domain", "enhanced_sampling"),
            task_description=task.get("description", task.get("domain", "")),
            literature_context=grounding,
            max_hypotheses=self.max_hypotheses,
        )

        try:
            result = self.query_json(prompt, system=ARCHITECT_SYSTEM)
            hypotheses = result.get("hypotheses", [])

            # Validate each hypothesis has required fields
            required = {"statement", "method", "system"}
            valid = []
            for h in hypotheses:
                if isinstance(h, dict) and required.issubset(h.keys()):
                    valid.append(h)
            return valid
        except Exception:
            # Fallback: parse from text response
            text = self.query(prompt, system=ARCHITECT_SYSTEM)
            return [{"statement": "Hypothesis generation failed — text response",
                     "method": "unknown", "system": "unknown",
                     "raw_response": text[:500]}]
