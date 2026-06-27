"""Human ubiquitin system configuration.

Ubiquitin is a 76-residue protein with a stable globular fold.
PDB ID: 1UBQ.
"""

SYSTEM_CONFIG = {
    "name": "ubiquitin",
    "pdb_path": "data/systems/ubiquitin/topology.pdb",
    "description": "Human ubiquitin, 76 residues, ~1231 atoms, stable globular fold",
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
    "typical_ns_day": 150.0,
    "pdb_id": "1UBQ",
    "uniprot_id": "P0CG48",
}


def prepare_system(output_dir: str = ".") -> dict:
    """Prepare ubiquitin system. Requires topology.pdb from RCSB PDB (1UBQ)."""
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
        modeller.topology, nonbondedMethod=PME,
        nonbondedCutoff=1.0 * nanometers, constraints=None, rigidWater=True,
    )
    return {
        "num_atoms": system.getNumParticles(),
        "num_forces": system.getNumForces(),
        "forces": [system.getForce(i).__class__.__name__ for i in range(system.getNumForces())],
        "config": SYSTEM_CONFIG,
    }
