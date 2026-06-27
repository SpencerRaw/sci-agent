"""Prompt templates — rendered at runtime with agent-specific context."""

from typing import Any


def get_template(name: str, **kwargs: Any) -> str:
    """Return a formatted prompt template string.

    Templates are simple Python f-string-like functions. kwargs are
    interpolated into the template. Unknown template names return
    a generic prompt.
    """
    templates = {
        "architect_generate": _architect_generate,
        "pilot_code_gen": _pilot_code_gen,
        "pilot_debug": _pilot_debug,
        "pilot_analyze": _pilot_analyze,
        "pilot_paper": _pilot_paper,
        "critic_validate": _critic_validate,
    }
    tpl_fn = templates.get(name)
    if tpl_fn is None:
        return f"Template not found: {name}"
    return tpl_fn(**kwargs)


def _architect_generate(
    task_domain: str = "enhanced_sampling",
    task_description: str = "",
    literature_context: str = "",
    max_hypotheses: int = 3,
    **_
) -> str:
    return f"""## Research Task
**Domain**: {task_domain}
**Description**: {task_description}

## Literature Context
{literature_context if literature_context else "No specific literature found. Use your knowledge of MD methods."}

## Instructions
Generate {max_hypotheses} testable hypotheses for this MD research task.
Each hypothesis must include: statement, rationale, method, system, collective variables,
expected outcome, and validation criteria.

Return your answer as a JSON object with a "hypotheses" array."""


def _pilot_code_gen(
    hypothesis: str = "",
    system_config: str = "",
    md_api_docs: str = "",
    **_
) -> str:
    return f"""## Hypothesis to Test
{hypothesis}

## System Configuration
{system_config}

## MD Engine API Reference
{md_api_docs}

## Instructions
Write a COMPLETE, runnable Python script that:
1. Loads the specified system with OpenMM
2. Sets up the simulation according to the system config
3. Implements the experimental method described in the hypothesis
4. Runs production MD with energy and trajectory reporters
5. Saves all output files

CRITICAL: Return ONLY the Python code. No markdown fences, no explanations.
The code will be executed directly in a subprocess."""


def _pilot_debug(
    original_code: str = "",
    error_traceback: str = "",
    error_category: str = "unknown",
    attempt: int = 1,
    **_
) -> str:
    category_guidance = {
        "syntax_error": "Check for Python syntax errors, missing imports, or incorrect API usage.",
        "topology_error": "Check PDB parsing, force field compatibility, missing parameters. Try a different force field or add missing residues.",
        "gpu_oom": "Reduce system size, use implicit solvent, switch to CPU, or reduce nonbonded cutoff.",
        "simulation_crash": "NaN energies or constraint violations. Reduce timestep to 1 fs, check initial coordinates, increase minimization steps.",
        "timeout": "Reduce simulation length or save interval.",
    }
    guidance = category_guidance.get(error_category, "Analyze the error and fix the code.")

    return f"""## Original Code
```python
{original_code}
```

## Error Traceback
```
{error_traceback}
```

## Error Category: {error_category}
{guidance}

## Debug Attempt {attempt}

Fix the code above. Return ONLY the corrected Python code. No markdown fences.
Make minimal changes — only fix what's broken. Add a comment explaining each fix."""


def _pilot_analyze(
    hypothesis: str = "",
    output_dir: str = "",
    trajectory_path: str = "",
    energy_log_path: str = "",
    **_
) -> str:
    return f"""## Hypothesis
{hypothesis}

## Experiment Output
Output directory: {output_dir}
Trajectory: {trajectory_path}
Energy log: {energy_log_path}

## Instructions
Analyze the MD trajectory and energy data. Report:
1. Key observables relevant to the hypothesis
2. Convergence assessment (block averaging)
3. Free energy landscape (if applicable)
4. Comparison to expected outcome from hypothesis
5. Any anomalies or concerns about the data quality

Be quantitative. Include specific numbers with units. Note whether the hypothesis is supported,
refuted, or inconclusive based on the data."""


def _pilot_paper(
    hypothesis: str = "",
    analysis_results: str = "",
    method_description: str = "",
    **_
) -> str:
    return f"""## Hypothesis
{hypothesis}

## Method
{method_description}

## Results
{analysis_results}

## Instructions
Write a complete LaTeX paper draft with the following sections:
- \\title{{Automated MD Study: [descriptive title]}}
- \\author{{Fractal Science}}
- Abstract (200 words)
- Introduction (background + hypothesis)
- Methods (system setup, simulation parameters, analysis)
- Results (key findings with quantitative data)
- Discussion (interpretation, comparison to literature, limitations)
- Conclusion (1-2 sentences)

Use proper LaTeX formatting. Include placeholder \\includegraphics commands for figures.
Use \\si{{}}{{}} from siunitx for all physical quantities.
Make the paper suitable for a workshop submission (ICLR/NeurIPS ML4Science format)."""


def _critic_validate(
    hypothesis: str = "",
    experiment_results: str = "",
    energy_data: str = "",
    literature_context: str = "",
    **_
) -> str:
    return f"""## Hypothesis
{hypothesis}

## Experiment Results
{experiment_results}

## Energy Log Summary
{energy_data}

## Literature Context
{literature_context}

## Instructions
Validate this experiment rigorously. You MUST produce at least 2 validation signals,
including at least 1 physical validity check (energy conservation, detailed balance,
equivariance, force field reasonability). Also perform statistical validation.

Return your answer as a JSON object with:
- "verdict": "ACCEPT", "REJECT", or "REVISE"
- "validations": array of {{check_type, check_name, passed, score, details, recommendation}}
- "overall_score": float 0.0-1.0
- "summary": string"""
