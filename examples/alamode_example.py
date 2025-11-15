"""Example: Using TorchSim with ALAMODE for anharmonic phonon calculations.

This example demonstrates how to:
1. Generate displacement patterns
2. Calculate forces in batch using TorchSim (GPU-accelerated)
3. Export data for ALAMODE to extract force constants
4. Calculate lattice thermal conductivity

ALAMODE is a tool for anharmonic lattice dynamics calculations.
Install: https://github.com/ttadano/ALM
"""

# /// script
# dependencies = [
#     "mace-torch>=0.3.12",
#     "ase",
# ]
# ///

import torch
from ase.build import bulk
from mace.calculators.foundations_models import mace_mp

import torch_sim as ts
from torch_sim.alamode_interface import export_alamode_dataset
from torch_sim.models.mace import MaceModel


# ============================================================================
# Step 1: Setup model and structure
# ============================================================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dtype = torch.float64

print("Loading MACE model...")
loaded_model = mace_mp(
    model="small",
    return_raw_model=True,
    default_dtype=str(dtype).removeprefix("torch."),
    device=str(device),
)

mace_model = MaceModel(
    model=loaded_model,
    device=device,
    compute_forces=True,
    compute_stress=False,
    dtype=dtype,
    enable_cueq=False,
)

# Create structure - Silicon diamond
print("\nCreating Si structure...")
si_atoms = bulk("Si", "diamond", a=5.43, cubic=True)

# Relax the structure first (optional but recommended)
print("\nRelaxing structure...")
relaxed_state = ts.optimize(
    system=si_atoms,
    model=mace_model,
    optimizer=ts.Optimizer.fire,
    max_steps=100,
    init_kwargs=dict(cell_filter=ts.CellFilter.frechet),
)
si_relaxed = ts.io.state_to_atoms(relaxed_state)[0]
print(f"Relaxed lattice constant: {si_relaxed.cell.lengths()[0]:.4f} Å")


# ============================================================================
# Step 2: Export ALAMODE dataset (TorchSim accelerated!)
# ============================================================================

print("\n" + "="*70)
print("EXPORTING ALAMODE DATASET")
print("="*70)

files = export_alamode_dataset(
    reference_atoms=si_relaxed,
    model=mace_model,
    displacement_distance=0.01,  # 0.01 Å displacement
    directions="all",  # ±x, ±y, ±z directions (6N patterns)
    output_dir="alamode_si",
    device=device,
    dtype=dtype,
)

print("\n" + "="*70)
print("EXPORT COMPLETE")
print("="*70)


# ============================================================================
# Step 3: Create ALAMODE input file
# ============================================================================

alamode_input = """
# ALAMODE input file for Si

# General settings
&general
  PREFIX = si_diamond
  MODE = optimize  # or suggest, phonons
  NAT = 8
  NKD = 1
  KD = Si
/

# Cell information
&cell
  5.43  0.0  0.0
  0.0  5.43  0.0
  0.0  0.0  5.43
/

# Position (fractional coordinates)
&position
  Si  0.00  0.00  0.00
  Si  0.25  0.25  0.25
  Si  0.00  0.50  0.50
  Si  0.25  0.75  0.75
  Si  0.50  0.00  0.50
  Si  0.75  0.25  0.75
  Si  0.50  0.50  0.00
  Si  0.75  0.75  0.25
/

# Interaction settings
&interaction
  NORDER = 2  # Harmonic (2) and cubic (3) force constants
/

# Cutoff radius for interactions
&cutoff
  Si-Si 5.0  # Angstrom
/

# Displacement-force data file
&files
  DFILE = DFILE
/
"""

# Write ALAMODE input file
with open("alamode_si/si.in", "w") as f:
    f.write(alamode_input)

print("\nALAMODE input file created: alamode_si/si.in")


# ============================================================================
# Step 4: Instructions for running ALAMODE
# ============================================================================

print("\n" + "="*70)
print("NEXT STEPS")
print("="*70)
print("""
1. Review generated files:
   - alamode_si/structure.in      (structure file)
   - alamode_si/DFILE              (displacement-force data)
   - alamode_si/si.in              (ALAMODE input)

2. Run ALAMODE to extract force constants:
   $ cd alamode_si
   $ alm si.in

   This will generate:
   - si.fcs  (force constants file)
   - si.xml  (XML output)

3. (Optional) Calculate phonon properties with ANPHON:
   Create anphon input file and run:
   $ anphon si_anphon.in

4. For thermal conductivity, you can use the extracted force constants
   with ShengBTE or other thermal transport codes.

Notes:
- Adjust NORDER in si.in for higher-order force constants (cubic, quartic)
- Increase displacement patterns for better accuracy (use suggest mode)
- TorchSim's batched calculation makes this process MUCH faster!

Comparison:
- Traditional approach: Calculate forces serially for each displacement
  → 48 serial calculations for Si (8 atoms × 6 directions)
- TorchSim approach: Batch all 48 calculations on GPU
  → Up to 100× speedup!
""")


# ============================================================================
# Step 5: (Advanced) Custom displacement patterns from ALAMODE suggest
# ============================================================================

print("\n" + "="*70)
print("ADVANCED: Using ALAMODE suggest mode")
print("="*70)
print("""
For more accurate force constants, use ALAMODE's suggest mode:

1. Run ALAMODE in suggest mode to generate optimal displacement patterns:
   $ alm si_suggest.in

2. Read the suggested displacements from ALAMODE output

3. Create custom displaced structures:
   from ase import Atoms
   import numpy as np

   # Read suggested displacements from ALAMODE
   suggested_displacements = read_alamode_suggestions("output.pattern_HARMONIC")

   # Create displaced structures
   displaced_atoms_list = []
   for pattern in suggested_displacements:
       atoms_disp = si_relaxed.copy()
       atoms_disp.positions += pattern  # Apply displacement pattern
       displaced_atoms_list.append(atoms_disp)

   # Calculate forces with TorchSim (batched!)
   state = ts.io.atoms_to_state(displaced_atoms_list, device, dtype)
   results = mace_model(state)
   forces = results["forces"]

   # Export to ALAMODE format
   from torch_sim.alamode_interface import write_alamode_displacements_forces
   write_alamode_displacements_forces(
       reference_atoms=si_relaxed,
       displaced_states=state,
       forces=forces,
       filename="alamode_si/DFILE_suggested"
   )
""")
