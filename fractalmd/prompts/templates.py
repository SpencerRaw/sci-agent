"""Prompt templates -- rendered at runtime with agent-specific context.

Now focused on AI-driven algorithm design: ML force fields, neural samplers,
adaptive CV discovery, and ML-enhanced sampling.
"""

from typing import Any


def get_template(name: str, **kwargs: Any) -> str:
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
    task_domain: str = "ml_force_field",
    task_description: str = "",
    literature_context: str = "",
    max_hypotheses: int = 3,
    **_
) -> str:
    return f"""## Research Task
**Domain**: {task_domain}
**Description**: {task_description}

## Literature Context
{literature_context if literature_context else "No specific literature found. Use your knowledge of ML force fields, equivariant networks, neural samplers, and enhanced sampling methods."}

## Instructions
Generate {max_hypotheses} NOVEL hypotheses for AI-driven acceleration of MD simulation.
Each hypothesis must propose a concrete algorithmic innovation -- a new neural architecture,
training objective, or sampling strategy. Every hypothesis MUST include: statement, rationale,
method (specific architecture details), baseline comparison, expected quantitative improvement,
and validation criteria.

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

## API Reference
{md_api_docs}

## Instructions
Write a COMPLETE, runnable Python script that implements the ML algorithm described
in the hypothesis. The script should:

1. Generate reference MD data using OpenMM (or load pre-existing data)
2. Implement the proposed neural network architecture in PyTorch
3. Train the model with proper train/validation splits
4. Evaluate against the specified baseline
5. Report all metrics: force RMSE, energy MAE, training time, GPU memory
6. Save model checkpoint, training curves, and evaluation results

Include a requirements check at the top. Set all random seeds for reproducibility.
Use GPU if available.

CRITICAL: Return ONLY the Python code. No markdown fences, no explanations.
The code will be executed directly.
"""

def _pilot_debug(
    original_code: str = "",
    error_traceback: str = "",
    error_category: str = "unknown",
    attempt: int = 1,
    **_
) -> str:
    category_guidance = {
        "import_error": "Missing Python package. Check imports and add pip install logic or fallback.",
        "shape_mismatch": "Tensor dimension mismatch. Check input shapes, batch dimensions, and model output dimensions.",
        "oom": "Out of memory. Reduce batch size, model hidden dimensions, or switch to CPU.",
        "cuda_error": "CUDA error. Check GPU availability, device placement, and CUDA version compatibility.",
        "convergence_error": "Loss not decreasing. Reduce learning rate, check data normalization, add gradient clipping.",
        "numeric_instability": "NaN or Inf values. Reduce learning rate, add gradient clipping, check for division by zero.",
        "syntax_error": "Python syntax error. Check for typos, missing imports, incorrect API usage.",
        "simulation_crash": "MD simulation error. Check force field parameters, initial coordinates, timestep.",
        "timeout": "Execution timed out. Reduce training epochs, simulation length, or model size.",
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
Make minimal changes -- only fix what's broken. Add a comment explaining each fix."""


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
Analyze the experimental results. Report:

1. **Model Performance**: Force RMSE, energy MAE, training/validation loss curves.
   Compare to the stated baseline. Is the improvement statistically significant?
2. **Training Dynamics**: Did the loss converge? Is there overfitting? How many epochs?
3. **Computational Cost**: Wall time, GPU memory used, inference latency.
4. **Physical Assessment**: For ML force fields -- do MD simulations with the learned
   potential remain stable? For neural samplers -- are generated structures physically valid?
5. **Conclusion**: Is the hypothesis supported, refuted, or inconclusive? Be quantitative.

Return a structured analysis with specific numbers and uncertainty estimates."""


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
Write a complete LaTeX paper draft in ML4Science workshop format (ICLR/NeurIPS style):

- \\title{{[Algorithm Name]: [One-line summary of innovation and result]}}
- \\author{{Fractal Science}}
- Abstract (200 words): state the algorithmic innovation and the key quantitative result
- Introduction: motivate the problem, state the hypothesis
- Related Work: cite NequIP, MACE, Allegro, etc. -- position your contribution
- Method: clearly describe the NOVEL architecture/training/algorithmic contribution
- Experiments: system setup, training protocol, evaluation metrics, baseline comparison
- Results: quantitative results in tables, comparison to baseline, statistical significance
- Discussion: why the method works (or doesn't), limitations, future work
- Conclusion: 1-2 sentence takeaway

Use proper LaTeX formatting with \\si{{}}{{}} for units. Include placeholder \\includegraphics
for architecture diagrams and result plots. The paper should be suitable for submission to
an ML4Science workshop."""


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

## Training Metrics / Energy Data
{energy_data}

## Literature Context
{literature_context}

## Instructions
Validate this AI algorithm experiment rigorously. You MUST produce at least 2 validation
signals, including at least 1 ML-specific technical check.

Evaluate:
1. Does the proposed algorithm beat the stated baseline? By what margin?
2. Is the improvement statistically significant (bootstrap test, multiple seeds)?
3. Did training converge properly? Is there overfitting?
4. Are the generated/learned results physically valid?
5. Is the claimed novelty real, or has this been done before?

Return your answer as a JSON object with:
- "verdict": "ACCEPT", "REJECT", or "REVISE"
- "validations": array of {{check_type, check_name, passed, score, details, recommendation}}
- "overall_score": float 0.0-1.0
- "summary": string

Thresholds:
- Must beat baseline quantitatively → REJECT if not
- Training/val gap > 30% → REVISE (overfitting)
- Not statistically significant → REVISE
- Novel approach, beats baseline, statistically sound → ACCEPT"""
