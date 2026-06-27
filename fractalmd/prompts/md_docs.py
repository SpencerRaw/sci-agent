"""Condensed OpenMM and ML force field API reference for few-shot injection
into Pilot's code-gen prompt.

This is injected into every code-generation prompt so the LLM has
accurate API signatures available without needing to hallucinate them.

Now includes ML force field / neural sampler APIs alongside OpenMM.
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
    nonbondedMethod=PME,
    nonbondedCutoff=1.0*nanometer,
    constraints=HBonds,
    rigidWater=True,
    hydrogenMass=None)
```

### Integrators
```python
integrator = LangevinMiddleIntegrator(300*kelvin, 1/picosecond, 2.0*femtoseconds)
```

### Minimization & Equilibration
```python
simulation = Simulation(modeller.topology, system, integrator,
    platform=Platform.getPlatformByName('CUDA'),
    platformProperties={'CudaPrecision': 'mixed'})

simulation.context.setPositions(modeller.positions)
simulation.minimizeEnergy(maxIterations=5000)
simulation.context.setVelocitiesToTemperature(300*kelvin)
simulation.step(50000)  # NVT

system.addForce(MonteCarloBarostat(1.0*atmosphere, 300*kelvin, 25))
simulation.context.reinitialize(preserveState=True)
simulation.step(50000)  # NPT
```

### Production & Reporters
```python
simulation.reporters.append(StateDataReporter('energy.log', 5000,
    step=True, time=True, potentialEnergy=True, kineticEnergy=True,
    totalEnergy=True, temperature=True))
simulation.reporters.append(DCDReporter('trajectory.dcd', 5000))
simulation.step(500000)
```

### GPU Selection
```python
platform = Platform.getPlatformByName('CUDA')
# For multi-GPU: platform.setPropertyDefaultValue('CudaDeviceIndex', '0')
```

### Common Force Fields
- 'amber14-all.xml' + 'amber14/tip3pfb.xml'
- 'amber14/protein.ff14SB.xml' + 'amber14/tip3p.xml'
- 'charmm36.xml' + 'charmm36/water.xml'
"""

ML_API_REFERENCE = """
## ML Force Field / Neural Sampler API Quick Reference

### PyTorch + PyTorch Geometric basics
```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing, global_mean_pool
from torch_geometric.data import Data, DataLoader
import numpy as np

# Device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Reproducibility
torch.manual_seed(42)
np.random.seed(42)
```

### Equivariant Message Passing (simplified NequIP-style)
```python
from e3nn import o3
from e3nn.nn import FullyConnectedNet

class EquivariantLayer(nn.Module):
    def __init__(self, irreps_in, irreps_out):
        super().__init__()
        self.tp = o3.FullyConnectedTensorProduct(irreps_in, o3.Irreps("1x0e"), irreps_out)
    def forward(self, x):
        return self.tp(x, torch.ones(x.shape[0], 1, device=x.device))

class EquivariantMLP(nn.Module):
    def __init__(self, irreps_in, irreps_out, hidden_irreps, layers=3):
        super().__init__()
        self.layers = nn.ModuleList()
        self.layers.append(EquivariantLayer(irreps_in, hidden_irreps))
        for _ in range(layers - 2):
            self.layers.append(EquivariantLayer(hidden_irreps, hidden_irreps))
        self.layers.append(EquivariantLayer(hidden_irreps, irreps_out))
    def forward(self, x):
        for layer in self.layers[:-1]:
            x = F.silu(layer(x))
        return self.layers[-1](x)
```

### Graph Neural Network for MD
```python
class MDMessagePassing(MessagePassing):
    def __init__(self, node_dim, edge_dim):
        super().__init__(aggr='add')
        self.mlp = nn.Sequential(
            nn.Linear(node_dim * 2 + edge_dim, node_dim),
            nn.SiLU(),
            nn.Linear(node_dim, node_dim))
    def forward(self, x, edge_index, edge_attr):
        return self.propagate(edge_index, x=x, edge_attr=edge_attr)
    def message(self, x_i, x_j, edge_attr):
        return self.mlp(torch.cat([x_i, x_j, edge_attr], dim=-1))

class MolecularGNN(nn.Module):
    def __init__(self, atom_types, node_dim=128, edge_dim=32, layers=3):
        super().__init__()
        self.embedding = nn.Embedding(atom_types, node_dim)
        self.edge_mlp = nn.Sequential(nn.Linear(1, edge_dim), nn.SiLU(), nn.Linear(edge_dim, edge_dim))
        self.layers = nn.ModuleList([MDMessagePassing(node_dim, edge_dim) for _ in range(layers)])
        self.energy_head = nn.Sequential(nn.Linear(node_dim, node_dim), nn.SiLU(), nn.Linear(node_dim, 1))
    def forward(self, z, pos, edge_index):
        h = self.embedding(z)
        dist = torch.norm(pos[edge_index[0]] - pos[edge_index[1]], dim=-1, keepdim=True)
        edge_attr = self.edge_mlp(dist)
        for layer in self.layers:
            h = layer(h, edge_index, edge_attr) + h  # residual
        return self.energy_head(h).sum()  # total energy
```

### Training loop
```python
model = MolecularGNN(atom_types=10, node_dim=128).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=20)

for epoch in range(1000):
    model.train()
    for batch in train_loader:
        batch = batch.to(device)
        energy_pred = model(batch.z, batch.pos, batch.edge_index)
        forces_pred = -torch.autograd.grad(energy_pred.sum(), batch.pos, create_graph=True)[0]
        loss_energy = F.mse_loss(energy_pred, batch.energy)
        loss_force = F.mse_loss(forces_pred, batch.forces)
        loss = loss_energy + 10.0 * loss_force  # forces weight
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    scheduler.step(loss)
```

### OpenMM → PyTorch Dataset
```python
# Generate MD trajectory with OpenMM, extract frames → train ML potential
from openmm.app import PDBFile, ForceField, Simulation
from openmm import LangevinMiddleIntegrator, Platform

def generate_training_data(pdb_path, n_frames=1000, steps_per_frame=100):
    pdb = PDBFile(pdb_path)
    ff = ForceField('amber14-all.xml', 'amber14/tip3pfb.xml')
    system = ff.createSystem(pdb.topology, nonbondedMethod=NoCutoff, constraints=HBonds)
    integrator = LangevinMiddleIntegrator(300*kelvin, 1/picosecond, 1.0*femtoseconds)
    sim = Simulation(pdb.topology, system, integrator, Platform.getPlatformByName('CUDA'))
    sim.context.setPositions(pdb.positions)
    sim.minimizeEnergy(maxIterations=5000)
    sim.context.setVelocitiesToTemperature(300*kelvin)

    positions, forces, energies = [], [], []
    for _ in range(n_frames):
        sim.step(steps_per_frame)
        state = sim.context.getState(getPositions=True, getForces=True, getEnergy=True)
        positions.append(state.getPositions(asNumpy=True).value_in_unit(nanometers))
        forces.append(state.getForces(asNumpy=True).value_in_unit(kilojoules_per_mole / nanometers))
        energies.append(state.getPotentialEnergy().value_in_unit(kilojoules_per_mole))
    return np.array(positions), np.array(forces), np.array(energies)
```

### Common ML FF architectures to reference as baselines
- **NequIP**: E(3)-equivariant, uses e3nn with tensor products. Paper: Batzner et al. 2022
- **MACE**: Higher-order equivariant message passing. Paper: Batatia et al. 2022
- **Allegro**: Strictly local equivariant, no message passing. Paper: Musaelian et al. 2023
- **TorchMD-Net**: Equivariant transformer. Paper: Tholke & Fabritiis 2022
- **SchNet**: Continuous-filter convolution. Paper: Schutt et al. 2018
- **DimeNet++**: Directional message passing. Paper: Gasteiger et al. 2020
- **GemNet**: Universal GNN. Paper: Gasteiger et al. 2021
"""

GROMACS_API_REFERENCE = """
## GROMACS API Quick Reference (gmxapi)

### Basic MD Run
```python
import gmxapi as gmx
md = gmx.mdrun(gmx.read_tpr('topol.tpr'), runtime_args={'-nt': '8', '-gpu_id': '0'})
md.run()
```
"""
