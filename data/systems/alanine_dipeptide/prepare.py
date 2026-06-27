"""Alanine dipeptide system preparation and benchmark.

Generates the topology PDB and provides system-specific configuration.
"""

SYSTEM_CONFIG = {
    "name": "alanine_dipeptide",
    "pdb_path": "data/systems/alanine_dipeptide/topology.pdb",
    "description": "Alanine dipeptide (ACE-ALA-NME), 22 atoms, standard benchmark for enhanced sampling",
    "forcefield_files": ["amber14-all.xml", "amber14/tip3pfb.xml"],
    "water_model": "tip3p",
    "padding_nm": 1.0,
    "ionic_strength_molar": 0.15,
    "temperature_k": 300,
    "pressure_bar": 1.0,
    "timestep_fs": 2.0,
    "minimize_steps": 5000,
    "nvt_steps": 25000,
    "npt_steps": 25000,
    "produce_steps": 500000,
    "save_interval_steps": 5000,
    "phi_atoms": (4, 6, 8, 14),   # C-N-CA-C indices for phi dihedral
    "psi_atoms": (6, 8, 14, 16),  # N-CA-C-N indices for psi dihedral
    "typical_ns_day": 500.0,
    "key_basins": {
        "C7eq": {"phi": -1.3, "psi": 1.3},
        "C7ax": {"phi": 1.3, "psi": -1.3},
        "alpha_R": {"phi": -1.0, "psi": -0.5},
        "alpha_L": {"phi": 1.0, "psi": 0.5},
    },
}


def prepare_system(output_dir: str = ".") -> dict:
    """Run OpenMM system preparation and return system info.

    This is the actual preparation function that calls OpenMM APIs.
    """
    from openmm.app import PDBFile, ForceField, Modeller, PME, NoCutoff
    from openmm import unit
    from openmm.unit import nanometers, molar

    pdb = PDBFile(SYSTEM_CONFIG["pdb_path"])
    ff = ForceField(*SYSTEM_CONFIG["forcefield_files"])
    modeller = Modeller(pdb.topology, pdb.positions)
    modeller.addHydrogens(ff)

    # For such a small system, use NoCutoff (gas phase) or implicit solvent.
    # For explicit solvent benchmarking, uncomment the solvation lines.
    system = ff.createSystem(
        modeller.topology,
        nonbondedMethod=NoCutoff,
        constraints=None,
    )

    return {
        "num_atoms": system.getNumParticles(),
        "num_forces": system.getNumForces(),
        "forces": [system.getForce(i).__class__.__name__ for i in range(system.getNumForces())],
        "config": SYSTEM_CONFIG,
    }


if __name__ == "__main__":
    import json
    info = prepare_system()
    print(json.dumps(info, indent=2))
