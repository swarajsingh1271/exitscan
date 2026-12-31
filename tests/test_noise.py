"""The coordinate-uncertainty model behind the Monte Carlo trials.

The model is simple enough to predict exactly: every protein atom moves by an
independent normal draw per axis with standard deviation sqrt(B / 8 pi^2), so
the root-mean-square displacement of a large set of atoms is sqrt(3 B / 8 pi^2).
The tests check that prediction, that nothing but protein moves, and that a
trial can be repeated exactly from its seed.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from exitscan.config import NoiseParams
from exitscan.structure import (
    SystemPair,
    build_systems,
    find_ligand_sites,
    load_model,
    perturb_environment,
    select_site,
)

from .helpers import AtomRecord, cage_atoms, write_structure_cif

CAGE_RADIUS = 9.0


def make_system(directory: Path, b_factor: float) -> SystemPair:
    """A ligand at the origin inside a shell of protein atoms of one B-factor."""
    directory.mkdir(parents=True, exist_ok=True)
    protein = [
        AtomRecord(
            atom.name,
            atom.element,
            atom.resname,
            atom.chain,
            atom.seq_id,
            atom.position,
            b_factor=b_factor,
        )
        for atom in cage_atoms(CAGE_RADIUS)
    ]
    ligand = AtomRecord("C1", "C", "LIG", "B", 900, (0.0, 0.0, 0.0), hetatm=True)
    path = write_structure_cif(directory / "noise.cif", [*protein, ligand], entry_id="NOIS")
    model = load_model(path, "NOIS")
    return build_systems(model, select_site(find_ligand_sites(model)), assembly_chains="all")


def all_coordinates(structure) -> np.ndarray:
    return np.array([atom.coord for atom in structure.get_atoms()], dtype=np.float64)


def ligand_coordinates(systems: SystemPair) -> np.ndarray:
    residue = systems.bound[0][systems.site.chain_id][systems.site.residue_id]
    return np.array([atom.coord for atom in residue.get_atoms()], dtype=np.float64)


def protein_count() -> int:
    return len(cage_atoms(CAGE_RADIUS))


def test_disabled_noise_changes_nothing(tmp_path: Path) -> None:
    systems = make_system(tmp_path, 20.0)
    before = all_coordinates(systems.bound)

    record = perturb_environment(systems, NoiseParams(scale=0.0))

    assert record == {"atoms_displaced": 0, "rms_displacement": 0.0}
    assert np.array_equal(all_coordinates(systems.bound), before)


def test_every_protein_atom_moves_and_nothing_else(tmp_path: Path) -> None:
    systems = make_system(tmp_path, 40.0)
    ligand_before = ligand_coordinates(systems)
    free_before = all_coordinates(systems.free)
    bound_before = all_coordinates(systems.bound)

    record = perturb_environment(systems, NoiseParams(scale=1.0, seed=3))

    assert record["atoms_displaced"] == protein_count()
    # The ligand, in both systems, is exactly where it was.
    assert np.array_equal(ligand_coordinates(systems), ligand_before)
    assert np.array_equal(all_coordinates(systems.free), free_before)
    # And the protein really did move: only the ligand's own row is unchanged.
    moved = np.any(all_coordinates(systems.bound) != bound_before, axis=1)
    assert int(moved.sum()) == protein_count()


def test_applied_displacement_matches_the_b_factor(tmp_path: Path) -> None:
    b_factor = 30.0
    systems = make_system(tmp_path, b_factor)

    record = perturb_environment(systems, NoiseParams(scale=1.0, seed=11))

    expected = math.sqrt(3.0 * b_factor / (8.0 * math.pi**2))
    assert record["rms_displacement"] == pytest.approx(expected, rel=0.08)


def test_an_atom_with_zero_b_factor_does_not_move(tmp_path: Path) -> None:
    systems = make_system(tmp_path, 0.0)
    before = all_coordinates(systems.bound)

    record = perturb_environment(systems, NoiseParams(scale=1.0, seed=5))

    assert record["rms_displacement"] == 0.0
    assert np.array_equal(all_coordinates(systems.bound), before)


def test_the_displacement_is_proportional_to_the_scale(tmp_path: Path) -> None:
    # The same seed gives the same unit normal draws, so doubling the scale must
    # exactly double every displacement, not merely on average.
    half = perturb_environment(make_system(tmp_path / "a", 25.0), NoiseParams(scale=0.5, seed=2))
    full = perturb_environment(make_system(tmp_path / "b", 25.0), NoiseParams(scale=1.0, seed=2))

    assert full["rms_displacement"] == pytest.approx(2.0 * half["rms_displacement"], rel=1e-9)


def test_the_same_seed_repeats_exactly_and_another_seed_does_not(tmp_path: Path) -> None:
    def trial(seed: int, folder: str) -> np.ndarray:
        systems = make_system(tmp_path / folder, 25.0)
        perturb_environment(systems, NoiseParams(scale=1.0, seed=seed))
        return all_coordinates(systems.bound)

    assert np.array_equal(trial(7, "first"), trial(7, "second"))
    assert not np.array_equal(trial(7, "third"), trial(8, "fourth"))


def test_a_hotter_structure_is_displaced_further(tmp_path: Path) -> None:
    cool = perturb_environment(make_system(tmp_path / "c", 10.0), NoiseParams(scale=1.0, seed=1))
    hot = perturb_environment(make_system(tmp_path / "h", 60.0), NoiseParams(scale=1.0, seed=1))

    assert hot["rms_displacement"] == pytest.approx(
        cool["rms_displacement"] * math.sqrt(6.0), rel=1e-9
    )


def test_a_negative_scale_is_rejected() -> None:
    with pytest.raises(ValueError, match="scale"):
        NoiseParams(scale=-0.1)


def test_the_noise_setting_is_recorded_in_the_config() -> None:
    from exitscan.config import PipelineConfig

    config = PipelineConfig(entry_id="1abc", noise=NoiseParams(scale=0.5, seed=9))
    assert config.to_dict()["noise"] == {"scale": 0.5, "seed": 9}
