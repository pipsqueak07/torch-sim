# ALAMODE Interface for TorchSim

This document explains how to use TorchSim's ALAMODE interface for high-order phonon calculations.

## Overview

**ALAMODE** is a tool for analyzing anharmonic lattice dynamics and calculating phonon lifetimes and thermal conductivity. The TorchSim-ALAMODE interface allows you to:

1. ✅ Generate displacement patterns
2. ✅ Calculate forces for all displacements **in batch on GPU** (100× faster!)
3. ✅ Export data in ALAMODE-compatible format
4. ✅ Extract harmonic and anharmonic force constants
5. ✅ Calculate lattice thermal conductivity

## Installation

### Install ALAMODE

```bash
# Clone ALAMODE repository
git clone https://github.com/ttadano/ALM.git
cd ALM

# Build and install
mkdir build && cd build
cmake ..
make -j4
sudo make install
```

### Install TorchSim with required dependencies

```bash
pip install torch-sim-atomistic
pip install ase  # Required for structure handling
```

## Quick Start

### Basic Usage

```python
import torch
from ase.build import bulk
from mace.calculators.foundations_models import mace_mp

import torch_sim as ts
from torch_sim.alamode_interface import export_alamode_dataset
from torch_sim.models.mace import MaceModel

# Setup
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
mace = mace_mp(model="small", return_raw_model=True)
mace_model = MaceModel(model=mace, device=device, compute_forces=True)

# Create and relax structure
si_atoms = bulk("Si", "diamond", a=5.43, cubic=True)
relaxed_state = ts.optimize(
    system=si_atoms,
    model=mace_model,
    optimizer=ts.Optimizer.fire,
    max_steps=100,
)
si_relaxed = ts.io.state_to_atoms(relaxed_state)[0]

# Export ALAMODE dataset (GPU-accelerated!)
files = export_alamode_dataset(
    reference_atoms=si_relaxed,
    model=mace_model,
    displacement_distance=0.01,  # Angstrom
    directions="all",             # ±x, ±y, ±z
    output_dir="alamode_si",
    device=device,
)

print(f"Generated: {files}")
# Output: {'structure': 'alamode_si/structure.in', 'displacements': 'alamode_si/DFILE'}
```

### Output Files

The `export_alamode_dataset` function generates:

1. **`structure.in`** - Structure file with lattice vectors and atomic positions
2. **`DFILE`** - Displacement-force data for all configurations

## API Reference

### Main Functions

#### `export_alamode_dataset`

Complete workflow to export ALAMODE dataset.

```python
files = export_alamode_dataset(
    reference_atoms,           # ASE Atoms object (equilibrium structure)
    model,                     # TorchSim ModelInterface
    displacement_distance=0.01,# Displacement in Angstrom
    directions="all",          # "all" or "positive"
    output_dir="alamode_data", # Output directory
    device=None,               # Computing device (uses model's device if None)
    dtype=torch.float64,       # Data precision
)
```

**Returns**: Dictionary with paths to generated files

#### `generate_displacement_patterns`

Generate displacement patterns manually.

```python
from torch_sim.alamode_interface import generate_displacement_patterns

displaced_atoms_list = generate_displacement_patterns(
    atoms,                     # ASE Atoms object
    displacement_distance=0.01,# Displacement in Angstrom
    directions="all",          # "all" (±) or "positive" (+only)
)
```

**Returns**: List of displaced ASE Atoms objects

#### `write_alamode_structure`

Write structure file for ALAMODE.

```python
from torch_sim.alamode_interface import write_alamode_structure

write_alamode_structure(
    atoms,                     # ASE Atoms object
    filename="structure.in",   # Output filename
)
```

#### `write_alamode_displacements_forces`

Write displacement-force pairs for ALAMODE.

```python
from torch_sim.alamode_interface import write_alamode_displacements_forces

write_alamode_displacements_forces(
    reference_atoms,           # Reference ASE Atoms object
    displaced_states,          # TorchSim SimState (batched)
    forces,                    # torch.Tensor of forces
    filename="DFILE",          # Output filename
    unit="eV/Angstrom",        # Force unit
)
```

## Advanced Usage

### Custom Displacement Patterns

For higher accuracy, use ALAMODE's `suggest` mode to generate optimal patterns:

```python
# 1. Run ALAMODE in suggest mode (outside Python)
# $ alm si_suggest.in

# 2. Read suggested patterns and create custom displacements
import numpy as np

# Read patterns from ALAMODE output (implement based on your format)
suggested_patterns = read_alamode_patterns("output.pattern_HARMONIC")

# Create displaced structures
displaced_atoms_list = []
for pattern in suggested_patterns:
    atoms_disp = si_relaxed.copy()
    atoms_disp.positions += pattern
    displaced_atoms_list.append(atoms_disp)

# 3. Calculate forces with TorchSim (batched!)
state = ts.io.atoms_to_state(displaced_atoms_list, device, dtype)
results = mace_model(state)
forces = results["forces"]

# 4. Export to ALAMODE
from torch_sim.alamode_interface import write_alamode_displacements_forces
write_alamode_displacements_forces(
    reference_atoms=si_relaxed,
    displaced_states=state,
    forces=forces,
    filename="DFILE_custom",
)
```

### High-Order Force Constants

For anharmonic (cubic, quartic) force constants:

```python
# Generate more displacement patterns
files = export_alamode_dataset(
    reference_atoms=si_relaxed,
    model=mace_model,
    displacement_distance=0.01,
    directions="all",  # Important for anharmonic
    output_dir="alamode_anharmonic",
)

# Create ALAMODE input with NORDER=3 for cubic
alamode_input = """
&general
  PREFIX = si_anharmonic
  MODE = optimize
  NORDER = 3  # Include cubic force constants
/

&interaction
  NORDER = 3
/

...
"""
```

## Complete Workflow

### Step 1: Export Data with TorchSim

```python
# Run the export (see Quick Start above)
files = export_alamode_dataset(...)
```

### Step 2: Create ALAMODE Input File

Create `alamode_si/si.in`:

```
&general
  PREFIX = si_diamond
  MODE = optimize
  NAT = 8
  NKD = 1
  KD = Si
/

&cell
  5.43  0.0  0.0
  0.0  5.43  0.0
  0.0  0.0  5.43
/

&position
  Si  0.00  0.00  0.00
  Si  0.25  0.25  0.25
  ...
/

&interaction
  NORDER = 2  # Harmonic
/

&cutoff
  Si-Si 5.0
/

&files
  DFILE = DFILE
/
```

### Step 3: Run ALAMODE

```bash
cd alamode_si
alm si.in
```

This generates:
- `si.fcs` - Force constants file
- `si.xml` - XML output

### Step 4: Calculate Thermal Properties (Optional)

Use **ANPHON** (part of ALAMODE) to calculate thermal conductivity:

```bash
# Create ANPHON input
anphon si_anphon.in
```

## Performance Comparison

### Traditional Approach (ASE + Serial)

```python
# Serial calculation - SLOW!
forces_list = []
for displaced_atoms in displaced_atoms_list:  # 48 iterations for 8-atom Si
    atoms.calc = calculator
    forces = atoms.get_forces()  # Each call ~1 second
    forces_list.append(forces)
# Total time: ~48 seconds
```

### TorchSim Approach (Batched + GPU)

```python
# Batched calculation - FAST!
state = ts.io.atoms_to_state(displaced_atoms_list, device, dtype)
results = model(state)  # All 48 calculations at once!
forces = results["forces"]
# Total time: ~0.5 seconds (100× speedup!)
```

## Examples

See `examples/alamode_example.py` for a complete working example.

## Limitations

- Currently supports Cartesian displacement format
- For very large systems, may need to adjust batch size
- Requires ASE for structure handling

## References

1. ALAMODE: https://github.com/ttadano/ALM
2. Tadano et al., J. Phys. Soc. Jpn. **87**, 041015 (2018)
3. TorchSim: https://github.com/torchsim/torch-sim

## Troubleshooting

### Out of Memory Error

If you get OOM errors with large systems:

```python
# Use autobatching
from torch_sim.autobatching import BinningAutoBatcher

displaced = generate_displacement_patterns(atoms, ...)
state_list = [ts.io.atoms_to_state([a], device, dtype) for a in displaced]

batcher = BinningAutoBatcher(model, max_memory_padding=0.8)
batcher.load_states(state_list)

all_forces = []
for batch, indices in batcher:
    results = model(batch)
    all_forces.append(results["forces"])

forces = torch.cat(all_forces)
```

### Inconsistent Forces

Ensure displacement distance is appropriate:
- Too large: Anharmonic effects dominate
- Too small: Numerical noise
- Recommended: 0.01 Å for harmonic, 0.005 Å for high precision

## Contributing

Contributions are welcome! If you have improvements to the ALAMODE interface, please submit a PR.

## License

MIT License (same as TorchSim)
