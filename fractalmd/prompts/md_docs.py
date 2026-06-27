"""Condensed OpenMM API reference for few-shot injection into Pilot's code-gen prompt.

This is injected into every code-generation prompt so the LLM has
accurate API signatures available without needing to hallucinate them.
"""

OPENMM_API_REFERENCE = """
## OpenMM API Quick Reference

### System Building
```python
from openmm.app import PDBFile, ForceField, Modeller, Simulation, StateDataReporter, DCDReporter, CheckpointReporter
from openmm import LangevinMiddleIntegrator, MonteCarloBarostat, Platform
from openmm.unit import nanometers, picoseconds, femtoseconds, kelvin, atmosphere, kilojoules_per_mole, molar

# Load and prepare
pdb = PDBFile('system.pdb')
forcefield = ForceField('amber14-all.xml', 'amber14/tip3pfb.xml')
modeller = Modeller(pdb.topology, pdb.positions)
modeller.addHydrogens(forcefield)
modeller.addSolvent(forcefield, model='tip3p', padding=1.0*nanometers, ionicStrength=0.15*molar)

# Create system
system = forcefield.createSystem(modeller.topology,
    nonbondedMethod=PME,           # PME (periodic), NoCutoff (gas phase), CutoffNonPeriodic
    nonbondedCutoff=1.0*nanometer, # 1.0 nm standard
    constraints=HBonds,            # HBonds (fix H-bonds, 2fs OK), AllBonds, None
    rigidWater=True,
    hydrogenMass=None)             # None=normal, 4*amu for HMR (4fs timestep)
```

### Integrators
```python
integrator = LangevinMiddleIntegrator(300*kelvin, 1/picosecond, 2.0*femtoseconds)
# For 4 fs timestep with HMR: integrator = LangevinMiddleIntegrator(300*kelvin, 1/picosecond, 4.0*femtoseconds)
```

### Minimization & Equilibration
```python
simulation = Simulation(modeller.topology, system, integrator,
    platform=Platform.getPlatformByName('CUDA'),  # or 'CPU', 'OpenCL'
    platformProperties={'CudaPrecision': 'mixed'})  # mixed = default, single for speed

simulation.context.setPositions(modeller.positions)
simulation.minimizeEnergy(maxIterations=5000)

# NVT equilibration
simulation.context.setVelocitiesToTemperature(300*kelvin)
simulation.step(50000)  # 100 ps at 2fs timestep

# NPT equilibration
system.addForce(MonteCarloBarostat(1.0*atmosphere, 300*kelvin, 25))
simulation.context.reinitialize(preserveState=True)
simulation.step(50000)
```

### Production & Reporters
```python
simulation.reporters.append(StateDataReporter('energy.log', 5000,
    step=True, time=True, potentialEnergy=True, kineticEnergy=True,
    totalEnergy=True, temperature=True, density=True, volume=True))
simulation.reporters.append(DCDReporter('trajectory.dcd', 5000))
simulation.reporters.append(CheckpointReporter('checkpoint.chk', 50000))
simulation.step(500000)  # 1 ns
```

### Enhanced Sampling (Metadynamics)
```python
from openmm.app.metadynamics import Metadynamics, BiasVariable
from openmm import CustomTorsionForce
import numpy as np

# Define collective variables
phi = CustomTorsionForce('theta')
phi.addTorsion(4, 6, 8, 14)  # atom indices for phi dihedral (C-N-CA-C)
cv1 = BiasVariable(phi, -np.pi, np.pi, 0.5, periodic=True)

psi = CustomTorsionForce('theta')
psi.addTorsion(6, 8, 14, 16)  # psi dihedral (N-CA-C-N)
cv2 = BiasVariable(psi, -np.pi, np.pi, 0.5, periodic=True)

meta = Metadynamics(system, [cv1, cv2],
    temperature=300*kelvin,
    biasFactor=5,              # well-tempered metadynamics
    height=1.0*kilojoules_per_mole,
    frequency=100,             # deposit bias every 100 steps
    saveFrequency=1000,
    biasDir='bias_data')

meta.step(simulation, 50000)
fes = meta.getFreeEnergy()  # 2D free energy surface in kJ/mol
np.save('fes.npy', fes)
```

### GPU Selection
```python
platform = Platform.getPlatformByName('CUDA')
# For multi-GPU: platform.setPropertyDefaultValue('CudaDeviceIndex', '0')
```

### Common Force Fields
- 'amber14-all.xml' + 'amber14/tip3pfb.xml' — standard protein/water
- 'amber14/protein.ff14SB.xml' + 'amber14/tip3p.xml' — explicit protein
- 'charmm36.xml' + 'charmm36/water.xml' — CHARMM force field
- 'amber99sb.xml' + 'amber99sb-ildn.xml' + 'tip3p.xml' — older Amber

### Common Errors & Fixes
- "No template found for residue X": Missing force field parameters → add missing residues file or use different FF
- "Particle coordinate is NaN": Bad initial geometry → minimize more or check PDB
- "CUDA out of memory": Reduce system size, use implicit solvent, or reduce cutoff
- "Constraint error": Timestep too large → reduce to 1fs, or check for atomic clashes
"""

GROMACS_API_REFERENCE = """
## GROMACS API Quick Reference (gmxapi)

### Basic MD Run
```python
import gmxapi as gmx

sim = gmx.read_tpr('topol.tpr')
md = gmx.mdrun(sim, runtime_args={
    '-nt': '8',
    '-v': None,
    '-noappend': None,
    '-gpu_id': '0',
})
md.run()
trajectory = md.output.trajectory.result()
```

### System Preparation (via command line)
```python
# grompp: gmx grompp -f params.mdp -c conf.gro -p topol.top -o topol.tpr
grompp = gmx.commandline_operation(
    'gmx',
    arguments=['grompp', '-f', 'params.mdp', '-c', 'conf.gro', '-p', 'topol.top'],
    output_files={'-o': 'topol.tpr'}
)
```

### PLUMED + GROMACS
```python
# 1. Create plumed.dat
# 2. Run: gmx mdrun -s topol.tpr -plumed plumed.dat -nsteps 5000000
```
"""
