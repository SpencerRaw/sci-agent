"""Task definitions — predefined MD research tasks for the task queue."""

TASK_DEFINITIONS: dict[str, dict] = {
    "enhanced_sampling": {
        "domain": "enhanced_sampling",
        "name": "Enhanced Conformational Sampling",
        "description": (
            "Investigate methods to accelerate sampling of rare conformational transitions "
            "in biomolecular systems. Compare standard MD with enhanced sampling methods "
            "(metadynamics, replica exchange, umbrella sampling) in terms of convergence "
            "speed, free energy accuracy, and computational efficiency."
        ),
        "example_hypotheses": [
            "Well-tempered metadynamics with phi/psi CVs converges the alanine dipeptide "
            "free energy surface 10x faster than unbiased MD",
            "OPES (On-the-fly Probability Enhanced Sampling) achieves equivalent convergence "
            "to metadynamics with fewer adjustable parameters",
            "TICA-based CVs from short unbiased trajectories improve metadynamics convergence "
            "compared to simple dihedral CVs",
        ],
        "methods": ["metadynamics", "OPES", "umbrella_sampling", "replica_exchange", "TICA"],
        "key_observables": [
            "free_energy_surface", "convergence_time", "transition_rate",
            "committor_probability", "autocorrelation_time",
        ],
    },
    "free_energy": {
        "domain": "free_energy",
        "name": "Free Energy Estimation",
        "description": (
            "Compute accurate free energy differences for biomolecular processes "
            "(conformational changes, solvation, binding). Evaluate methods including "
            "FEP, TI, MBAR, and umbrella sampling with WHAM."
        ),
        "example_hypotheses": [
            "MBAR analysis of umbrella sampling windows yields more precise free energy "
            "estimates than WHAM for the same computational cost",
            "Alchemical free energy calculations with 12 lambda windows converge to within "
            "0.5 kcal/mol of experimental binding free energies",
        ],
        "methods": ["FEP", "TI", "MBAR", "WHAM", "umbrella_sampling", "alchemical"],
        "key_observables": [
            "free_energy_difference", "convergence_vs_lambda", "hysteresis",
            "overlap_matrix", "effective_sample_size",
        ],
    },
    "force_field_learning": {
        "domain": "force_field_learning",
        "name": "Machine Learning Force Fields",
        "description": (
            "Develop and benchmark ML-based force fields (neural network potentials, "
            "kernel methods) for MD simulation. Compare accuracy against classical "
            "force fields and ab initio reference data."
        ),
        "example_hypotheses": [
            "An equivariant GNN potential trained on 10k QM conformations of alanine dipeptide "
            "reproduces the DFT free energy surface within 0.5 kcal/mol RMSD",
            "Delta-learning from AMBER to DFT-level energies improves accuracy while requiring "
            "10x less QM training data than direct DFT learning",
        ],
        "methods": ["neural_network_potential", "kernel_methods", "delta_learning",
                     "equivariant_network", "active_learning"],
        "key_observables": [
            "energy_rmse", "force_rmse", "free_energy_correlation",
            "extrapolation_error", "training_efficiency",
        ],
    },
    "conformational_clustering": {
        "domain": "conformational_clustering",
        "name": "Conformational Clustering & Kinetics",
        "description": (
            "Identify metastable states and quantify transition kinetics from MD trajectories. "
            "Apply Markov State Models (MSMs), dimensionality reduction (TICA, VAMP), "
            "and clustering methods to characterize conformational dynamics."
        ),
        "example_hypotheses": [
            "TICA dimensionality reduction with kinetic mapping identifies more kinetically "
            "meaningful states than PCA for MSM construction",
            "VAMP-based featurization of MD trajectories produces MSMs with higher timescale "
            "convergence than manually selected features (dihedrals + distances)",
            "Hierarchical clustering on RMSD distance matrix identifies functionally relevant "
            "conformational substates not captured by dihedral-based clustering",
        ],
        "methods": ["MSM", "TICA", "VAMP", "kmeans", "hierarchical_clustering",
                     "spectral_clustering", "HDX"],
        "key_observables": [
            "implied_timescales", "stationary_distribution", "transition_matrix",
            "cluster_populations", "mfpt", "chapman_kolmogorov_test",
        ],
    },
}


SYSTEM_CONFIGS: dict[str, dict] = {
    "alanine_dipeptide": {
        "name": "alanine_dipeptide",
        "pdb_path": "data/systems/alanine_dipeptide/topology.pdb",
        "description": "Alanine dipeptide (ACE-ALA-NME), 22 atoms, gas phase or implicit solvent",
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
        "typical_ns_day": 500.0,
    },
    "villin_headpiece": {
        "name": "villin_headpiece",
        "pdb_path": "data/systems/villin_headpiece/topology.pdb",
        "description": "Villin headpiece (HP35), 35-residue fast-folding protein, 582 atoms",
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
    },
    "ubiquitin": {
        "name": "ubiquitin",
        "pdb_path": "data/systems/ubiquitin/topology.pdb",
        "description": "Human ubiquitin, 76 residues, 1231 atoms, stable globular fold",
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
    },
    "trp_cage": {
        "name": "trp_cage",
        "pdb_path": "data/systems/trp_cage/topology.pdb",
        "description": "Trp-cage miniprotein (TC5b), 20 residues, fast-folding, 304 atoms",
        "forcefield_files": ["amber14-all.xml", "amber14/tip3pfb.xml"],
        "water_model": "tip3p",
        "padding_nm": 1.0,
        "ionic_strength_molar": 0.15,
        "temperature_k": 300,
        "pressure_bar": 1.0,
        "timestep_fs": 2.0,
        "minimize_steps": 10000,
        "nvt_steps": 50000,
        "npt_steps": 50000,
        "produce_steps": 5000000,
        "save_interval_steps": 5000,
        "typical_ns_day": 250.0,
    },
}
