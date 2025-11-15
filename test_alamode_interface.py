"""Test ALAMODE interface implementation."""

import torch
from ase.build import bulk

import torch_sim as ts
from torch_sim.alamode_interface import (
    export_alamode_dataset,
    generate_displacement_patterns,
    write_alamode_displacements_forces,
    write_alamode_structure,
)
from torch_sim.models.lennard_jones import LennardJonesModel


def test_displacement_generation():
    """Test displacement pattern generation."""
    print("\n" + "="*70)
    print("TEST 1: Displacement Pattern Generation")
    print("="*70)

    atoms = bulk("Si", "diamond", a=5.43, cubic=True)
    print(f"Reference structure: {len(atoms)} atoms")

    # Generate displacement patterns
    displaced = generate_displacement_patterns(
        atoms=atoms,
        displacement_distance=0.01,
        directions="all",
    )

    expected = len(atoms) * 6  # 6 directions per atom
    print(f"Generated {len(displaced)} displacement patterns")
    print(f"Expected: {expected}")
    assert len(displaced) == expected, f"Expected {expected}, got {len(displaced)}"
    print("✓ Test passed!")


def test_structure_writing():
    """Test structure file writing."""
    print("\n" + "="*70)
    print("TEST 2: Structure File Writing")
    print("="*70)

    atoms = bulk("Si", "diamond", a=5.43, cubic=True)

    write_alamode_structure(atoms, "test_structure.in")
    print("✓ Structure file written: test_structure.in")

    # Verify file exists and has content
    with open("test_structure.in") as f:
        content = f.read()
        assert len(content) > 0, "Structure file is empty"
        assert "Si" in content, "Element symbol not found"
    print("✓ File content verified")


def test_full_export():
    """Test full export workflow with LennardJones model."""
    print("\n" + "="*70)
    print("TEST 3: Full Export Workflow")
    print("="*70)

    # Setup
    device = torch.device("cpu")
    dtype = torch.float64

    lj_model = LennardJonesModel(
        sigma=2.0,
        epsilon=0.1,
        device=device,
        dtype=dtype,
    )

    atoms = bulk("Si", "fcc", a=5.43, cubic=True)
    print(f"Structure: {len(atoms)} atoms")

    # Export dataset
    files = export_alamode_dataset(
        reference_atoms=atoms,
        model=lj_model,
        displacement_distance=0.01,
        directions="positive",  # Use fewer patterns for testing
        output_dir="test_alamode_data",
        device=device,
        dtype=dtype,
    )

    print(f"\n✓ Generated files:")
    for key, path in files.items():
        print(f"  - {key}: {path}")
        assert path.exists(), f"File not found: {path}"

    print("\n✓ All tests passed!")


def test_batched_calculation():
    """Test that batched calculation works correctly."""
    print("\n" + "="*70)
    print("TEST 4: Batched Force Calculation")
    print("="*70)

    device = torch.device("cpu")
    dtype = torch.float64

    lj_model = LennardJonesModel(
        sigma=2.0,
        epsilon=0.1,
        device=device,
        dtype=dtype,
    )

    atoms = bulk("Si", "fcc", a=5.43, cubic=True)

    # Generate displacements
    displaced = generate_displacement_patterns(
        atoms=atoms,
        displacement_distance=0.01,
        directions="positive",
    )

    print(f"Generated {len(displaced)} displacement patterns")

    # Convert to batched state
    state = ts.io.atoms_to_state(displaced, device, dtype)
    print(f"Batched state: {state.n_systems} systems, {state.n_atoms} total atoms")

    # Calculate forces
    results = lj_model(state)
    forces = results["forces"]

    print(f"Forces shape: {forces.shape}")
    expected_shape = (state.n_atoms, 3)
    assert forces.shape == expected_shape, f"Expected {expected_shape}, got {forces.shape}"

    print("✓ Batched calculation successful!")


if __name__ == "__main__":
    print("\n" + "="*70)
    print("ALAMODE INTERFACE TESTS")
    print("="*70)

    try:
        test_displacement_generation()
        test_structure_writing()
        test_full_export()
        test_batched_calculation()

        print("\n" + "="*70)
        print("ALL TESTS PASSED ✓")
        print("="*70)

    except Exception as e:
        print(f"\n✗ Test failed with error: {e}")
        raise
