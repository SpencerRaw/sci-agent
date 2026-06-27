"""MD simulation tool wrappers — OpenMM system preparation and running."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def prepare_openmm_system(
    pdb_path: str,
    forcefield_files: list[str] | None = None,
    water_model: str = "tip3p",
    padding_nm: float = 1.0,
    ionic_strength_molar: float = 0.15,
    nonbonded_method: str = "PME",
    constraints: str = "HBonds",
) -> dict[str, Any]:
    """Load a PDB, build an OpenMM System with solvent and force field.

    Returns a dict with serializable system description that Pilot can
    use to generate the full simulation script. The actual OpenMM objects
    are NOT serialized — this returns configuration, not the live System.

    Args:
        pdb_path: Path to PDB file.
        forcefield_files: List of force field XML files. Default: amber14 + tip3pfb.
        water_model: Solvent model (tip3p, tip4pew, spce).
        padding_nm: Solvent box padding in nm.
        ionic_strength_molar: Salt concentration in M.
        nonbonded_method: PME, NoCutoff, CutoffNonPeriodic, etc.
        constraints: HBonds, AllBonds, None.

    Returns:
        Dict with: num_atoms, topology_summary, forcefield_used, box_vectors_guess.
    """
    from openmm.app import PDBFile, ForceField, Modeller, PME, NoCutoff, HBonds
    from openmm.unit import nanometers, molar

    if forcefield_files is None:
        forcefield_files = ["amber14-all.xml", "amber14/tip3pfb.xml"]

    pdb = PDBFile(str(pdb_path))
    ff = ForceField(*forcefield_files)
    modeller = Modeller(pdb.topology, pdb.positions)
    modeller.addHydrogens(ff)
    modeller.addSolvent(
        ff,
        model=water_model,
        padding=padding_nm * nanometers,
        ionicStrength=ionic_strength_molar * molar,
    )

    nb_map = {"PME": PME, "NoCutoff": NoCutoff}
    method = nb_map.get(nonbonded_method, PME)
    constraint_map = {"HBonds": HBonds, "AllBonds": None, "None": None}
    cons = constraint_map.get(constraints, HBonds)

    system = ff.createSystem(
        modeller.topology,
        nonbondedMethod=method,
        nonbondedCutoff=1.0 * nanometers,
        constraints=cons,
        rigidWater=True,
    )

    num_atoms = system.getNumParticles()
    forces = [system.getForce(i).__class__.__name__ for i in range(system.getNumForces())]

    return {
        "num_atoms": num_atoms,
        "topology_summary": f"{modeller.topology.getNumAtoms()} atoms, "
        f"{modeller.topology.getNumResidues()} residues, "
        f"{modeller.topology.getNumChains()} chains",
        "forcefield_used": forcefield_files,
        "water_model": water_model,
        "forces_in_system": forces,
        "padding_nm": padding_nm,
        "ionic_strength_molar": ionic_strength_molar,
    }


def generate_simulation_script(
    system_config: dict[str, Any],
    output_dir: str = ".",
) -> str:
    """Generate a complete OpenMM simulation script from a system config.

    This is the primary code-generation helper used by the Pilot agent.
    It produces a Python script that:
    1. Loads the PDB and force field
    2. Builds the system with solvent
    3. Minimizes energy
    4. Equilibrates (NVT then NPT)
    5. Runs production with reporters

    The generated script is self-contained and runnable in the sandbox.

    Args:
        system_config: Dict with keys:
            pdb_path, forcefield_files, water_model, padding_nm,
            temperature_k, pressure_bar, minimize_steps,
            nvt_steps, npt_steps, produce_steps, timestep_fs,
            save_interval_ps, output_dir
        output_dir: Directory for output files.

    Returns:
        A complete Python script as a string.
    """
    pdb = system_config.get("pdb_path", "system.pdb")
    ff = system_config.get("forcefield_files", ["amber14-all.xml", "amber14/tip3pfb.xml"])
    water = system_config.get("water_model", "tip3p")
    temp = system_config.get("temperature_k", 300)
    pressure = system_config.get("pressure_bar", 1.0)
    ts = system_config.get("timestep_fs", 2.0)
    nvt = system_config.get("nvt_steps", 50000)
    npt_steps = system_config.get("npt_steps", 50000)
    prod = system_config.get("produce_steps", 500000)
    save_every = system_config.get("save_interval_steps", 5000)

    ff_list = ", ".join(f'"{f}"' for f in ff)

    return f'''"""Auto-generated OpenMM MD simulation — {system_config.get("name", "MD System")}"""

from openmm.app import *
from openmm import *
from openmm.unit import *
import numpy as np
import sys
import os

output_dir = "{output_dir}"
os.makedirs(output_dir, exist_ok=True)

print("[1/5] Loading system...", flush=True)
pdb = PDBFile("{pdb}")
forcefield = ForceField({ff_list})
modeller = Modeller(pdb.topology, pdb.positions)
modeller.addHydrogens(forcefield)
modeller.addSolvent(forcefield, model="{water}", padding={system_config.get("padding_nm", 1.0)}*nanometers,
                    ionicStrength={system_config.get("ionic_strength_molar", 0.15)}*molar)

print(f"[OK] {{modeller.topology.getNumAtoms()}} atoms, {{modeller.topology.getNumResidues()}} residues")
print("[2/5] Creating system...", flush=True)
system = forcefield.createSystem(modeller.topology,
    nonbondedMethod=PME, nonbondedCutoff=1.0*nanometer,
    constraints=HBonds, rigidWater=True)

print("[3/5] Minimizing energy...", flush=True)
integrator = LangevinMiddleIntegrator({temp}*kelvin, 1/picosecond, {ts}*femtoseconds)
simulation = Simulation(modeller.topology, system, integrator)
simulation.context.setPositions(modeller.positions)
simulation.minimizeEnergy(maxIterations={system_config.get("minimize_steps", 5000)})
state = simulation.context.getState(getEnergy=True, getPositions=True)
print(f"  Initial PE: {{state.getPotentialEnergy().value_in_unit(kilojoules_per_mole):.1f}} kJ/mol")

print("[4/5] Equilibrating...", flush=True)
simulation.context.setVelocitiesToTemperature({temp}*kelvin)
simulation.step({nvt})

print("  NPT equilibration...", flush=True)
system.addForce(MonteCarloBarostat({pressure}*atmosphere, {temp}*kelvin, 25))
simulation.context.reinitialize(preserveState=True)
simulation.step({npt_steps})

print("[5/5] Production run...", flush=True)
simulation.reporters.append(StateDataReporter(
    os.path.join(output_dir, "energy.log"), {save_every},
    step=True, time=True, potentialEnergy=True, kineticEnergy=True,
    totalEnergy=True, temperature=True, density=True, volume=True))
simulation.reporters.append(DCDReporter(
    os.path.join(output_dir, "trajectory.dcd"), {save_every}))
simulation.reporters.append(CheckpointReporter(
    os.path.join(output_dir, "checkpoint.chk"), {save_every * 10}))

import time
t0 = time.time()
simulation.step({prod})
elapsed = time.time() - t0
ns_per_day = ({prod} * {ts} * 1e-6) / (elapsed / 86400)

final_state = simulation.context.getState(getEnergy=True)
print(f"[DONE] Production complete in {{elapsed:.0f}}s ({{ns_per_day:.1f}} ns/day)")
print(f"  Final PE: {{final_state.getPotentialEnergy().value_in_unit(kilojoules_per_mole):.1f}} kJ/mol")

# Save final frame
with open(os.path.join(output_dir, "completion.txt"), "w") as f:
    f.write(f"ns_per_day={{ns_per_day:.2f}}\\n")
    f.write(f"steps_completed={prod}\\n")
    f.write(f"wall_time_s={{elapsed:.0f}}\\n")
    f.write(f"final_pe_kjmol={{final_state.getPotentialEnergy().value_in_unit(kilojoules_per_mole):.2f}}\\n")
    f.write("status=success\\n")
'''
