"""Task definitions — AI-driven MD acceleration algorithm discovery.

FractalMD's purpose: AI invents novel algorithms that accelerate molecular
dynamics simulation beyond what humans have designed. The LLM (DeepSeek/GLM)
is the algorithm designer — it proposes new neural architectures, training
strategies, and sampling schemes, then tests them against baselines.
"""

TASK_DEFINITIONS: dict[str, dict] = {
    "ml_force_field": {
        "domain": "ml_force_field",
        "name": "ML Force Field Architecture Design",
        "description": (
            "Design novel neural network architectures for molecular force fields "
            "that outperform existing methods (NequIP, MACE, Allegro, TorchMD-Net) "
            "in accuracy, data efficiency, or computational speed. Propose new "
            "equivariant layers, attention mechanisms, message-passing schemes, "
            "or training objectives. The goal is to invent better ML potentials, "
            "not just apply existing ones."
        ),
        "example_hypotheses": [
            "A multi-scale message-passing scheme that combines local atomic "
            "embeddings with global attention over coarse-grained fragments "
            "improves force prediction accuracy on flexible peptides by 15% "
            "over NequIP with the same training budget",
            "Self-supervised pre-training on unlabeled MD trajectories followed "
            "by fine-tuning on QM energies reduces required DFT labels by 5x "
            "while maintaining <1 kcal/mol/A force accuracy for alanine dipeptide",
            "A hybrid physics-ML architecture that uses classical force field "
            "terms as an inductive bias in the first layer, then learns "
            "many-body corrections via an equivariant transformer, achieves "
            "DFT accuracy at 10x the inference speed of pure ML potentials",
        ],
        "methods": ["equivariant_gnn", "transformer", "message_passing",
                    "attention", "self_supervised", "delta_learning",
                    "multiscale", "hybrid_physics_ml"],
        "key_observables": [
            "force_rmse", "energy_mae", "extrapolation_error",
            "training_data_efficiency", "inference_latency",
            "free_energy_correlation", "stability_under_md",
        ],
    },
    "neural_sampler": {
        "domain": "neural_sampler",
        "name": "Neural Sampling & Generative Models for Conformations",
        "description": (
            "Invent neural network-based sampling methods that explore "
            "biomolecular conformational space more efficiently than MD. "
            "Design new Boltzmann generators, normalizing flows, diffusion "
            "models, or flow matching approaches on SE(3). The target is "
            "algorithms that can generate unbiased equilibrium ensembles "
            "without running long MD trajectories."
        ),
        "example_hypotheses": [
            "A conditional flow matching model with SE(3) equivariant "
            "vector fields, trained on short MD trajectories, generates "
            "physically valid alanine dipeptide conformations with a "
            "free energy surface within 0.3 kcal/mol RMSD of a 1 ms "
            "reference, while requiring only 1% of the simulation time",
            "A temperature-conditioned diffusion model over torsion angles "
            "generates conformational ensembles at arbitrary temperatures "
            "without re-running MD, enabling rapid free energy surface "
            "scanning across 280-400K for mini-proteins",
            "Combining a coarse normalizing flow for backbone coordinates "
            "with a fine-grained diffusion model for side-chain rotamers "
            "achieves 100x speedup over MD for protein loop ensemble generation",
        ],
        "methods": ["flow_matching", "diffusion_model", "boltzmann_generator",
                    "normalizing_flow", "se3_equivariant", "temperature_conditioned",
                    "coarse_grained", "torsion_space"],
        "key_observables": [
            "free_energy_rmse", "ensemble_divergence", "physical_validity_rate",
            "sampling_speedup", "temperature_extrapolation",
            "rare_event_coverage", "detailed_balance_violation",
        ],
    },
    "adaptive_cv": {
        "domain": "adaptive_cv",
        "name": "Automatic Collective Variable Discovery",
        "description": (
            "Design neural networks that automatically discover optimal "
            "collective variables (reaction coordinates) from MD data. "
            "Replace human intuition about 'phi/psi angles' with learned "
            "representations that capture the true slow dynamical modes. "
            "Applications: enhanced sampling, free energy estimation, "
            "kinetic modeling."
        ),
        "example_hypotheses": [
            "A VAMPnet architecture with an information bottleneck penalty "
            "discovers CVs that achieve 2x higher kinetic resolution than "
            "hand-picked dihedral angles for alanine dipeptide, measured by "
            "implied timescale convergence in the resulting MSM",
            "A contrastive learning objective that separates metastable states "
            "in embedding space, trained on short parallel MD runs, produces "
            "CVs that generalize across temperatures without re-training, "
            "enabling automated free energy surface exploration",
            "A transformer-based CV encoder that ingests full protein graphs "
            "and outputs a low-dimensional reaction coordinate, trained via "
            "committor prediction, identifies transition states for villin "
            "folding without any prior definition of folding coordinates",
        ],
        "methods": ["vampnet", "autoencoder", "contrastive_learning",
                    "committor_prediction", "information_bottleneck",
                    "graph_neural_network", "kinetic_variational"],
        "key_observables": [
            "implied_timescales", "kinetic_resolution", "cv_generalization",
            "transition_state_accuracy", "committor_correlation",
            "enhanced_sampling_efficiency", "transferability",
        ],
    },
    "ml_enhanced": {
        "domain": "ml_enhanced",
        "name": "ML-Driven Enhanced Sampling Strategies",
        "description": (
            "Invent new ways to combine machine learning potentials with "
            "enhanced sampling methods. Design adaptive biasing strategies "
            "that use learned CVs, reinforcement learning for bias deposition, "
            "or multi-fidelity schemes that accelerate expensive DFT-level "
            "sampling with cheap ML surrogate models."
        ),
        "example_hypotheses": [
            "A reinforcement learning agent that adaptively deposits "
            "metadynamics Gaussians by maximizing exploration of uncharted "
            "CV space achieves 3x faster FES convergence than fixed-schedule "
            "well-tempered metadynamics on alanine dipeptide",
            "A two-level sampling scheme using a cheap ML potential for "
            "rapid exploration and periodic DFT single-point corrections "
            "produces a free energy surface within 0.5 kcal/mol of full-DFT "
            "metadynamics at 1/10th the computational cost",
            "An uncertainty-aware neural network potential that signals "
            "when to query DFT for new training data during an MD run "
            "enables on-the-fly force field improvement that converges "
            "the FES with no pre-existing QM training set",
        ],
        "methods": ["reinforcement_learning", "multi_fidelity", "active_learning",
                    "uncertainty_quantification", "adaptive_biasing",
                    "ml_potential_driven", "on_the_fly_learning"],
        "key_observables": [
            "fes_convergence_rate", "computational_cost_vs_accuracy",
            "exploration_efficiency", "dft_calls_saved",
            "uncertainty_calibration", "extrapolation_safety",
        ],
    },
    "dynamics_predictor": {
        "domain": "dynamics_predictor",
        "name": "End-to-End Learned MD Propagators",
        "description": (
            "Design neural networks that directly predict the next molecular "
            "frame (atomic positions at t+Δt) from the current state, bypassing "
            "force calculation entirely. This is fundamentally different from "
            "learning a potential energy surface — the model learns the dynamics "
            "operator itself. Approaches include: learned symplectic integrators, "
            "graph neural ODEs, SE(3)-equivariant propagators, and neural "
            "operators that map phase-space neighborhoods to future states."
        ),
        "example_hypotheses": [
            "A learned symplectic propagator with SE(3)-equivariant graph "
            "convolutions predicts alanine dipeptide trajectories at 10 fs "
            "timesteps with the same accuracy as a 2 fs Verlet integrator, "
            "achieving 5x wall-clock speedup while maintaining energy "
            "drift < 0.5% over 100K steps",
            "A neural ODE parameterized by an equivariant transformer, trained "
            "on short MD trajectories, generates stable long-time dynamics for "
            "alanine dipeptide that reproduce the reference free energy surface "
            "within 0.3 kcal/mol RMSD — trained on 1 ns, tested on 100 ns",
            "A frame-predicting denoising diffusion model that iteratively "
            "refines a coarse guess of the next configuration, trained on "
            "adjacent MD frames, outperforms single-shot GNN predictors in "
            "long-horizon stability for mini-protein dynamics",
        ],
        "methods": ["neural_ode", "symplectic_network", "graph_propagator",
                    "denoising_diffusion", "se3_equivariant", "neural_operator",
                    "learned_integrator", "frame_prediction"],
        "key_observables": [
            "prediction_horizon", "energy_drift_over_time",
            "fes_reproduction_rmse", "timestep_efficiency",
            "long_term_stability", "lyapunov_exponent_agreement",
        ],
    },
    "conformational_distribution": {
        "domain": "conformational_distribution",
        "name": "Direct Conformational Distribution Modeling",
        "description": (
            "Design generative models that directly learn the equilibrium "
            "conformational distribution P(x) from MD or experimental data, "
            "without simulating any dynamics. Sample from P(x) to get physically "
            "valid conformations instantly. This is the most radical departure "
            "from traditional MD — no forces, no integration, no timesteps. "
            "Approaches: Boltzmann generators, normalizing flows on torsion "
            "space, SE(3) diffusion models, energy-based models with Langevin "
            "sampling, autoregressive models over internal coordinates."
        ),
        "example_hypotheses": [
            "A conditional normalizing flow over internal coordinates (bond "
            "lengths, angles, torsions) trained on 100K MD frames of alanine "
            "dipeptide generates physically valid conformations with a free "
            "energy surface within 0.2 kcal/mol RMSD of the reference — "
            "a 1000x speedup over generating equivalent MD data",
            "A denoising diffusion model on SE(3) that gradually refines "
            "random atomic coordinates into valid protein loop conformations, "
            "conditioned on the fixed scaffold, produces ensembles with better "
            "coverage of rare states than 1 μs of MD simulation",
            "An energy-based model with a trainable potential that directly "
            "parameterizes the Boltzmann distribution P(x) ∝ exp(-E_θ(x)/kT), "
            "trained via contrastive divergence on MD data, samples independent "
            "conformations 1000x faster than MD while matching the equilibrium "
            "distribution within statistical error",
        ],
        "methods": ["boltzmann_generator", "normalizing_flow", "diffusion_model",
                    "energy_based_model", "score_based", "autoregressive",
                    "se3_equivariant", "contrastive_divergence", "flow_matching"],
        "key_observables": [
            "distribution_divergence", "free_energy_rmse",
            "physical_validity_rate", "sampling_speedup",
            "rare_event_recall", "temperature_extrapolation",
            "mode_coverage", "independent_samples_per_second",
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
