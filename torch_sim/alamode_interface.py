"""ALAMODE interface for TorchSim.

This module provides utilities for interfacing TorchSim with ALAMODE,
a software for analyzing lattice anharmonicity and estimating phonon lifetimes.

ALAMODE workflow:
1. Generate displacement patterns (can use ALM or custom)
2. Calculate forces for each displacement using TorchSim (batched & GPU-accelerated)
3. Export data in ALAMODE format
4. Run ALAMODE to extract force constants and calculate thermal conductivity

References:
    ALAMODE: https://github.com/ttadano/ALM
    Paper: Tadano et al., J. Phys. Soc. Jpn. 87, 041015 (2018)
"""

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

import torch_sim as ts

if TYPE_CHECKING:
    from ase import Atoms


def write_alamode_structure(
    atoms: "Atoms",
    filename: str | Path,
) -> None:
    """Write structure file for ALAMODE input.

    Args:
        atoms (Atoms): ASE Atoms object containing the structure
        filename (str | Path): Output filename (e.g., "structure.in")

    Notes:
        - Uses Cartesian coordinates in Angstrom
        - Compatible with ALAMODE's structure format
    """
    from ase.data import chemical_symbols

    filename = Path(filename)

    with open(filename, "w") as f:
        # Write lattice vectors
        f.write("# Lattice vectors (Angstrom)\n")
        for vec in atoms.cell:
            f.write(f"{vec[0]:20.15f} {vec[1]:20.15f} {vec[2]:20.15f}\n")

        # Write number of atoms
        f.write(f"\n# Number of atoms\n{len(atoms)}\n\n")

        # Write atomic positions and species
        f.write("# Atomic positions (Cartesian, Angstrom) and species\n")
        for pos, num in zip(atoms.positions, atoms.numbers):
            symbol = chemical_symbols[num]
            f.write(
                f"{pos[0]:20.15f} {pos[1]:20.15f} {pos[2]:20.15f}  {symbol}\n"
            )


def write_alamode_displacements_forces(
    reference_atoms: "Atoms",
    displaced_states: "ts.SimState",
    forces: torch.Tensor,
    filename: str | Path,
    unit: str = "eV/Angstrom",
) -> None:
    """Write displacement-force pairs for ALAMODE.

    Args:
        reference_atoms (Atoms): Reference structure (equilibrium)
        displaced_states (SimState): Batched displaced structures
        forces (torch.Tensor): Forces for each displaced structure,
            shape (n_total_atoms, 3) matching displaced_states
        filename (str | Path): Output filename (e.g., "DFILE")
        unit (str): Force unit. Defaults to "eV/Angstrom" (ALAMODE's VASP mode)

    Notes:
        - ALAMODE expects displacement-force pairs
        - Format: displacement_x displacement_y displacement_z force_x force_y force_z
    """
    filename = Path(filename)

    # Convert to numpy
    positions_displaced = displaced_states.positions.detach().cpu().numpy()
    forces_numpy = forces.detach().cpu().numpy()
    system_indices = displaced_states.system_idx.detach().cpu().numpy()

    # Reference positions
    ref_positions = reference_atoms.positions

    n_atoms = len(reference_atoms)
    n_configs = displaced_states.n_systems

    with open(filename, "w") as f:
        f.write(f"# Displacement-Force data for ALAMODE\n")
        f.write(f"# Unit: {unit}\n")
        f.write(f"# Number of atoms: {n_atoms}\n")
        f.write(f"# Number of displacement patterns: {n_configs}\n\n")

        # Write data for each configuration
        for config_idx in range(n_configs):
            f.write(f"# Configuration {config_idx + 1}\n")

            # Get atoms belonging to this configuration
            mask = system_indices == config_idx
            config_positions = positions_displaced[mask]
            config_forces = forces_numpy[mask]

            # Calculate displacements
            displacements = config_positions - ref_positions

            # Write displacement-force pairs for each atom
            for atom_idx in range(n_atoms):
                disp = displacements[atom_idx]
                force = config_forces[atom_idx]
                f.write(
                    f"{disp[0]:20.15f} {disp[1]:20.15f} {disp[2]:20.15f} "
                    f"{force[0]:20.15f} {force[1]:20.15f} {force[2]:20.15f}\n"
                )
            f.write("\n")


def generate_displacement_patterns(
    atoms: "Atoms",
    displacement_distance: float = 0.01,
    directions: str = "all",
) -> list["Atoms"]:
    """Generate displacement patterns for force constant calculations.

    Args:
        atoms (Atoms): Reference structure
        displacement_distance (float): Displacement magnitude in Angstrom.
            Defaults to 0.01
        directions (str): Displacement directions. Options:
            - "all": ±x, ±y, ±z for each atom (6N patterns)
            - "positive": +x, +y, +z for each atom (3N patterns)
            Defaults to "all"

    Returns:
        list[Atoms]: List of displaced structures

    Notes:
        - For high-order force constants, you may need more complex patterns
        - Consider using ALAMODE's suggest module for optimal patterns
    """
    displaced_structures = []
    n_atoms = len(atoms)

    directions_list = [
        (1, 0, 0), (0, 1, 0), (0, 0, 1),  # +x, +y, +z
        (-1, 0, 0), (0, -1, 0), (0, 0, -1),  # -x, -y, -z
    ] if directions == "all" else [
        (1, 0, 0), (0, 1, 0), (0, 0, 1),  # +x, +y, +z only
    ]

    for atom_idx in range(n_atoms):
        for direction in directions_list:
            displaced_atoms = atoms.copy()
            displacement = np.array(direction) * displacement_distance
            displaced_atoms.positions[atom_idx] += displacement
            displaced_structures.append(displaced_atoms)

    return displaced_structures


def export_alamode_dataset(
    reference_atoms: "Atoms",
    model: "ts.models.interface.ModelInterface",
    displacement_distance: float = 0.01,
    directions: str = "all",
    output_dir: str | Path = "alamode_data",
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float64,
) -> dict[str, Path]:
    """Complete workflow to export ALAMODE dataset using TorchSim.

    This function generates displacement patterns, calculates forces in batch
    using TorchSim's GPU acceleration, and exports data in ALAMODE format.

    Args:
        reference_atoms (Atoms): Reference (equilibrium) structure
        model (ModelInterface): TorchSim model for force calculation
        displacement_distance (float): Displacement magnitude in Angstrom.
            Defaults to 0.01
        directions (str): "all" for ±directions or "positive" for + only.
            Defaults to "all"
        output_dir (str | Path): Output directory. Defaults to "alamode_data"
        device (torch.device | None): Computing device. If None, uses model's device
        dtype (torch.dtype): Data type. Defaults to torch.float64

    Returns:
        dict[str, Path]: Dictionary with paths to generated files:
            - "structure": structure.in
            - "displacements": DFILE (displacement-force data)

    Example:
        >>> from ase.build import bulk
        >>> from torch_sim.models.mace import MaceModel
        >>> atoms = bulk("Si", "diamond", a=5.43)
        >>> files = export_alamode_dataset(
        ...     reference_atoms=atoms,
        ...     model=mace_model,
        ...     displacement_distance=0.01,
        ...     output_dir="si_alamode"
        ... )
        >>> print(f"Generated {files}")
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if device is None:
        device = model.device

    # 1. Generate displacement patterns
    print(f"Generating displacement patterns (distance={displacement_distance} Å)...")
    displaced_atoms_list = generate_displacement_patterns(
        atoms=reference_atoms,
        displacement_distance=displacement_distance,
        directions=directions,
    )
    print(f"Generated {len(displaced_atoms_list)} displacement patterns")

    # 2. Convert to TorchSim state for batched calculation
    print("Converting to TorchSim state...")
    displaced_state = ts.io.atoms_to_state(
        atoms=displaced_atoms_list,
        device=device,
        dtype=dtype,
    )

    # 3. Calculate forces in batch (GPU-accelerated!)
    print(f"Calculating forces for {displaced_state.n_systems} configurations "
          f"({displaced_state.n_atoms} total atoms)...")
    print(f"Using device: {device}")

    results = model(displaced_state)
    forces = results["forces"]

    print(f"Force calculation complete")

    # 4. Write structure file
    structure_file = output_dir / "structure.in"
    print(f"Writing structure to {structure_file}...")
    write_alamode_structure(reference_atoms, structure_file)

    # 5. Write displacement-force data
    dfile = output_dir / "DFILE"
    print(f"Writing displacement-force data to {dfile}...")
    write_alamode_displacements_forces(
        reference_atoms=reference_atoms,
        displaced_states=displaced_state,
        forces=forces,
        filename=dfile,
    )

    print(f"\n✓ ALAMODE dataset export complete!")
    print(f"  Output directory: {output_dir.absolute()}")
    print(f"  Number of configurations: {displaced_state.n_systems}")
    print(f"\nNext steps:")
    print(f"  1. Review the generated files in {output_dir}")
    print(f"  2. Create ALAMODE input file (*.in)")
    print(f"  3. Run: alm *.in")

    return {
        "structure": structure_file,
        "displacements": dfile,
    }
