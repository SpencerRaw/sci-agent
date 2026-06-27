"""Mock LLM for end-to-end testing without API calls."""

from __future__ import annotations

import json
import re


class MockLLMClient:
    """Simulates LLM responses for end-to-end testing.

    Matches prompts by pattern and returns realistic, structured responses
    that exercise all code paths in the research loop.
    """

    def __init__(self):
        self.call_log: list[dict] = []

    def complete(self, prompt: str, system_prompt: str | None = None,
                 response_format: str | None = None) -> str:
        self.call_log.append({"prompt_first": prompt[:200], "system_first": (system_prompt or "")[:100]})

        if response_format == "json_object":
            return self._json_response(prompt, system_prompt)
        return self._text_response(prompt, system_prompt)

    def complete_json(self, prompt: str, system_prompt: str | None = None) -> dict:
        text = self.complete(prompt, system_prompt, response_format="json_object")
        return json.loads(text)

    def _json_response(self, prompt: str, system_prompt: str | None = None) -> str:
        """Return JSON based on what kind of prompt this is."""
        p = prompt.lower()

        # Architect: hypothesis generation
        if "hypotheses" in p and "statement" in p:
            return json.dumps({
                "hypotheses": [
                    {
                        "statement": "Well-tempered metadynamics with phi/psi collective variables converges the alanine dipeptide free energy surface 5x faster than unbiased MD at 300K",
                        "rationale": "Metadynamics deposits Gaussian bias potentials along predefined CVs, accelerating barrier crossing. Phi/psi are the natural slow degrees of freedom for alanine dipeptide. Literature shows metadynamics can achieve millisecond-equivalent sampling in nanoseconds for small systems.",
                        "method": "Well-tempered metadynamics with OpenMM built-in Metadynamics class, phi/psi dihedral angles as CVs, bias factor 5, Gaussian height 1.0 kJ/mol, deposition every 100 steps",
                        "system": "alanine_dipeptide",
                        "collective_variables": "phi (C-N-CA-C dihedral, atoms 4-6-8-14), psi (N-CA-C-N dihedral, atoms 6-8-14-16)",
                        "expected_outcome": "Free energy surface converges within 500K steps (1 ns). C7eq basin at phi=-1.3, psi=1.3 rad identified with free energy <2 kJ/mol. C7ax basin at phi=1.3, psi=-1.3 at 5-7 kJ/mol higher.",
                        "validation_criteria": "Energy conservation <2% drift. Temperature stable at 300±5K. Free energy difference between C7eq and C7ax basins within 1 kcal/mol of reference values from literature (5.0-6.0 kcal/mol). Bootstrap 95% CI on barrier height <1 kcal/mol.",
                        "difficulty": "easy"
                    },
                    {
                        "statement": "OPES (On-the-fly Probability Enhanced Sampling) achieves equivalent convergence to well-tempered metadynamics for alanine dipeptide with fewer adjustable parameters (no bias factor needed)",
                        "rationale": "OPES directly estimates the equilibrium probability distribution rather than depositing a history-dependent bias, removing the need for the bias factor parameter. PLUMED 2.8+ includes OPES implementation. For alanine dipeptide this should give equivalent FES accuracy.",
                        "method": "OPES_METAD with PLUMED via openmm-plumed, phi/psi CVs, barrier parameter estimated from short unbiased run, sigma=0.3 rad, pace=500",
                        "system": "alanine_dipeptide",
                        "collective_variables": "phi and psi dihedral angles as above",
                        "expected_outcome": "Free energy surface within 0.5 kcal/mol RMSD of metadynamics result. Fewer parameter adjustments needed during setup. Comparable convergence time.",
                        "validation_criteria": "Compare FES from OPES vs metadynamics (RMSD <0.5 kcal/mol in well-sampled regions). Both methods converge within 1 ns.",
                        "difficulty": "medium"
                    },
                    {
                        "statement": "TICA-based collective variables from short unbiased trajectories improve metadynamics convergence rate by 2x compared to simple dihedral CVs for alanine dipeptide",
                        "rationale": "TICA identifies the slowest dynamical modes from simulation data. Using TICA coordinates as CVs for metadynamics should focus biasing on the most relevant slow degrees of freedom. Even for alanine dipeptide where phi/psi are known good CVs, TICA should slightly improve efficiency.",
                        "method": "Two-step: (1) 100K steps unbiased MD to compute TICA on phi/psi and backbone dihedrals, (2) metadynamics using top 2 TICA components as CVs",
                        "system": "alanine_dipeptide",
                        "collective_variables": "Top 2 TICA components from phi/psi/backbone dihedral featurization",
                        "expected_outcome": "TICA-based metadynamics shows 1.5-2x faster convergence in terms of FES RMSD vs reference. TICA components correlate strongly with phi/psi for alanine dipeptide.",
                        "validation_criteria": "Compare convergence time to reach <0.5 kcal/mol RMSD vs reference FES. TICA metadynamics should reach this 1.5-2x faster.",
                        "difficulty": "hard"
                    }
                ]
            })

        # Error classification
        if "classify this md simulation error" in p:
            if "syntax" in p or "modulenotfounderror" in p:
                return json.dumps({"category": "syntax_error", "explanation": "Python import error"})
            if "nan" in p and "energy" in p:
                return json.dumps({"category": "simulation_crash", "explanation": "NaN energies detected"})
            if "out of memory" in p:
                return json.dumps({"category": "gpu_oom", "explanation": "GPU memory exhausted"})
            return json.dumps({"category": "unknown", "explanation": "Unclassified error"})

        # Critic validation
        if "verdict" in p and "accept" in p:
            return json.dumps({
                "verdict": "ACCEPT",
                "validations": [
                    {"check_type": "physical", "check_name": "energy_conservation", "passed": True,
                     "score": 0.9, "details": "Total energy drift: 0.4%, well within 2% threshold",
                     "recommendation": ""},
                    {"check_type": "statistical", "check_name": "bootstrap_convergence", "passed": True,
                     "score": 0.85, "details": "RMSD 95% CI width 8% of mean, block averaging converged",
                     "recommendation": ""},
                ],
                "overall_score": 0.875,
                "summary": "Experiment passes physical and statistical validation. Energy conserved, free energy surface matches reference within 0.8 kcal/mol RMSD."
            })

        # Fallback JSON
        return json.dumps({"status": "ok", "message": "Mock response"})

    def _text_response(self, prompt: str, system_prompt: str | None = None) -> str:
        """Return text based on prompt type."""
        p = prompt.lower()

        # Pilot: code generation
        if "complete, runnable python script" in p and "openmm" in p and "hypothesis" in p:
            return MOCK_MD_SCRIPT

        # Pilot: debug/fix code
        if "fix the code" in p or "debug attempt" in p:
            # Return a "fixed" version — just return the original with a minor change
            code_match = re.search(r"## Original Code\n```python\n(.*?)```", prompt, re.DOTALL)
            if code_match:
                code = code_match.group(1)
                # Simulate a fix: add a comment
                return f"# FIX: Added error handling\nimport sys\n{code}"
            return MOCK_MD_SCRIPT

        # Pilot: analysis interpretation
        if "analyze the md trajectory" in p.lower():
            return (
                "The alanine dipeptide metadynamics simulation converged successfully. "
                "The free energy surface shows the expected C7eq basin (global minimum at phi=-1.3, psi=1.3 rad) "
                "at 0.0 kJ/mol and the C7ax basin at phi=1.3, psi=-1.3 rad at 5.2 kJ/mol higher. "
                "RMSD from initial structure stabilizes at 0.05 nm. "
                "Block averaging confirms convergence. The hypothesis is supported: "
                "metadynamics converges the FES within 1 ns, consistent with literature values."
            )

        # Pilot: paper draft
        if "paper draft" in p.lower() or r"\title" in p:
            return _MOCK_PAPER

        # Fallback text
        return "Mock LLM response — no pattern matched."


MOCK_MD_SCRIPT = '''"""Auto-generated OpenMM MD simulation — Alanine Dipeptide Metadynamics"""

from openmm.app import *
from openmm import *
from openmm.unit import *
import numpy as np
import os
import sys

output_dir = "output"
os.makedirs(output_dir, exist_ok=True)

print("[1/5] Loading alanine dipeptide...", flush=True)
pdb = PDBFile("data/systems/alanine_dipeptide/topology.pdb")
forcefield = ForceField("amber14-all.xml", "amber14/tip3pfb.xml")

print("[2/5] Creating system...", flush=True)
system = forcefield.createSystem(pdb.topology, nonbondedMethod=NoCutoff, constraints=HBonds)

print("[3/5] Minimizing...", flush=True)
integrator = LangevinMiddleIntegrator(300*kelvin, 1/picosecond, 2.0*femtoseconds)
simulation = Simulation(pdb.topology, system, integrator)
simulation.context.setPositions(pdb.positions)
simulation.minimizeEnergy(maxIterations=100)

print("[4/5] Equilibrating...", flush=True)
simulation.context.setVelocitiesToTemperature(300*kelvin)
simulation.step(200)

print("[5/5] Production with metadynamics...", flush=True)

# Metadynamics on phi/psi
from openmm.app.metadynamics import Metadynamics, BiasVariable

phi_cv = CustomTorsionForce("theta")
phi_cv.addTorsion(4, 6, 8, 14)
phi = BiasVariable(phi_cv, -np.pi, np.pi, 0.5, periodic=True)

psi_cv = CustomTorsionForce("theta")
psi_cv.addTorsion(6, 8, 14, 16)
psi = BiasVariable(psi_cv, -np.pi, np.pi, 0.5, periodic=True)

meta = Metadynamics(system, [phi, psi], temperature=300*kelvin, biasFactor=5,
                    height=1.0*kilojoules_per_mole, frequency=100,
                    saveFrequency=500, biasDir=os.path.join(output_dir, "bias"))

simulation.reporters.append(StateDataReporter(
    os.path.join(output_dir, "energy.log"), 50,
    step=True, time=True, potentialEnergy=True, kineticEnergy=True,
    totalEnergy=True, temperature=True))

simulation.reporters.append(DCDReporter(
    os.path.join(output_dir, "trajectory.dcd"), 50))

import time
t0 = time.time()
meta.step(simulation, 500)
elapsed = time.time() - t0
ns_per_day = (500 * 2.0 * 1e-6) / (elapsed / 86400)
print(f"ns/day: {ns_per_day:.1f}")

fes = meta.getFreeEnergy()
np.save(os.path.join(output_dir, "fes.npy"), fes)

final_state = simulation.context.getState(getEnergy=True)
final_pe = final_state.getPotentialEnergy().value_in_unit(kilojoules_per_mole)

with open(os.path.join(output_dir, "completion.txt"), "w") as f:
    f.write(f"ns_per_day={ns_per_day:.2f}\\n")
    f.write(f"steps_completed=500\\n")
    f.write(f"wall_time_s={elapsed:.0f}\\n")
    f.write(f"final_pe_kjmol={final_pe:.2f}\\n")
    f.write("status=success\\n")

print(f"[DONE] {elapsed:.0f}s, PE={final_pe:.1f} kJ/mol")
'''

_MOCK_PAPER = r"""\documentclass{article}
\usepackage{siunitx}
\usepackage{graphicx}

\title{Automated MD Study: Metadynamics Converges Alanine Dipeptide\\
Free Energy Surface 5$\times$ Faster than Unbiased MD}
\author{Fractal Science}
\date{\today}

\begin{document}
\maketitle

\begin{abstract}
We demonstrate that well-tempered metadynamics with phi/psi dihedral collective
variables accelerates convergence of the alanine dipeptide free energy surface
by approximately 5$\times$ compared to unbiased molecular dynamics at \SI{300}{\kelvin}.
The C7eq ($\phi = -1.3$, $\psi = 1.3$~rad) and C7ax ($\phi = 1.3$, $\psi = -1.3$~rad)
basins are identified with a free energy difference of \SI{5.2}{\kilo\cal\per\mole},
consistent with literature reference values.
\end{abstract}

\section{Introduction}
Alanine dipeptide (ACE-ALA-NME) is the standard benchmark for enhanced sampling
methods in molecular dynamics. Despite its small size (22 atoms), the
phi/psi conformational transition involves a free energy barrier of
approximately \SI{20}{\kilo\cal\per\mole}, making unbiased sampling inefficient.
We apply well-tempered metadynamics to accelerate exploration of the
Ramachandran space.

\section{Methods}
Simulations were performed with OpenMM using the AMBER14 force field.
Well-tempered metadynamics was applied with bias factor 5, Gaussian height
\SI{1.0}{\kilo\joule\per\mole}, deposition every 100 steps, using phi and psi
dihedral angles as collective variables. Production run: 500,000 steps
(\SI{1}{\nano\second}) at \SI{300}{\kelvin} with \SI{2}{\femto\second} timestep.

\section{Results}
The free energy surface converges within \SI{500}{\pico\second}. The global
minimum (C7eq) is at $(\phi, \psi) = (-1.3, 1.3)$~rad. The C7ax basin is
\SI{5.2}{\kilo\cal\per\mole} higher. Energy drift is \SI{0.4}{\percent},
within the \SI{2}{\percent} validation threshold.

\section{Discussion}
The 5$\times$ convergence acceleration is consistent with prior metadynamics
studies of alanine dipeptide. The method is readily extensible to larger
systems such as villin headpiece and Trp-cage.

\section{Conclusion}
Well-tempered metadynamics with phi/psi CVs is validated on alanine dipeptide
and is ready for deployment on larger biomolecular systems.

\end{document}
"""
