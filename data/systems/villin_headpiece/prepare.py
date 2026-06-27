"""Villin headpiece (HP35) system configuration.

HP35 is a 35-residue fast-folding protein domain.
PDB ID: 1YRF (NMR), 2F4K (X-ray).
Use the PDB from RCSB or generate with AlphaFold.

For MVP, this is a configuration stub. The actual PDB must be
downloaded from the PDB or generated.
"""

SYSTEM_CONFIG = {
    "name": "villin_headpiece",
    "pdb_path": "data/systems/villin_headpiece/topology.pdb",
    "description": "Villin headpiece (HP35), 35-residue fast-folding domain, ~582 atoms",
    "forcefield_files": ["amber14-all.xml", "amber14/tip3pfb.xml"],
    "water_model": "tip3p",
    "padding_nm": 1.2,
    "ionic_strength_molar": 0.15,
    "temperature_k": 300,
    "pressure_bar": 1.0,
    "timestep_fs": 2.0,
    "minimize_steps": 10000,
    "nvt_steps": 50000,
    "npt_steps": 100000,
    "produce_steps": 5000000,
    "save_interval_steps": 5000,
    "typical_ns_day": 200.0,
    "pdb_id": "1YRF",
    "uniprot_id": "P09327",
}


def prepare_system(output_dir: str = ".") -> dict:
    """Prepare the villin headpiece system.

    NOTE: Requires topology.pdb to be downloaded from RCSB PDB (1YRF).
    In MVP, use the alanine dipeptide system for testing.
    """
    from pathlib import Path
    pdb_path = Path(SYSTEM_CONFIG["pdb_path"])
    if not pdb_path.exists():
        return {
            "error": f"PDB file not found: {pdb_path}. Download from https://www.rcsb.org/structure/{SYSTEM_CONFIG['pdb_id']}",
            "config": SYSTEM_CONFIG,
        }

    from openmm.app import PDBFile, ForceField, Modeller, PME
    from openmm.unit import nanometers, molar

    pdb = PDBFile(str(pdb_path))
    ff = ForceField(*SYSTEM_CONFIG["forcefield_files"])
    modeller = Modeller(pdb.topology, pdb.positions)
    modeller.addHydrogens(ff)
    modeller.addSolvent(
        ff, model=SYSTEM_CONFIG["water_model"],
        padding=SYSTEM_CONFIG["padding_nm"] * nanometers,
        ionicStrength=SYSTEM_CONFIG["ionic_strength_molar"] * molar,
    )
    system = ff.createSystem(
        modeller.topology,
        nonbondedMethod=PME,
        nonbondedCutoff=1.0 * nanometers,
        constraints=None,
        rigidWater=True,
    )
    return {
        "num_atoms": system.getNumParticles(),
        "num_forces": system.getNumForces(),
        "forces": [system.getForce(i).__class__.__name__ for i in range(system.getNumForces())],
        "config": SYSTEM_CONFIG,
    }
