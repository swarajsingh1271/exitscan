"""Joining a component definition to coordinates, and placing hydrogens."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from rdkit import Chem

from exitscan.chemistry import ChemistryError, build_ligand_graph, read_component
from exitscan.structure import ligand_residue

from .conftest import LIGAND_CODE, ToySystem
from .helpers import (
    ComponentSpec,
    toluene_component,
    toluene_coordinates,
    write_component_cif,
)


class TestReadComponent:
    def test_atoms_bonds_and_metadata_are_read(self, toy: ToySystem) -> None:
        definition = read_component(toy.component_path)
        assert definition.code == LIGAND_CODE
        assert definition.formula == "C7 H8"
        assert definition.formula_weight == pytest.approx(92.141)
        assert len(definition.atom_names) == 15
        assert len(definition.heavy_atom_names) == 7
        assert len(definition.bonds) == 15

    def test_duplicate_atom_names_are_fatal(self, tmp_path: Path) -> None:
        # Names are the join key for the whole pipeline; a repeat would make
        # the per-atom tables silently wrong rather than loudly broken.
        spec = toluene_component()
        spec.atoms.append(("C1", "C", 0))
        path = write_component_cif(tmp_path / "dupe.cif", spec)
        with pytest.raises(ChemistryError, match="repeats atom name"):
            read_component(path)

    def test_a_definition_without_bonds_is_rejected(self, tmp_path: Path) -> None:
        spec = ComponentSpec(
            code="NA",
            name="sodium ion",
            formula="NA 1",
            formula_weight=22.99,
            atoms=[("NA", "NA", 1)],
            bonds=[],
        )
        path = write_component_cif(tmp_path / "na.cif", spec)
        with pytest.raises(ChemistryError, match="no _chem_comp_bond"):
            read_component(path)

    def test_null_charges_are_read_as_neutral(self, tmp_path: Path) -> None:
        spec = toluene_component()
        spec.atoms = [(name, element, 0) for name, element, _ in spec.atoms]
        path = write_component_cif(tmp_path / "null.cif", spec)
        definition = read_component(path)
        assert set(definition.atom_charges) == {0}


class TestLigandGraph:
    def test_only_heavy_atoms_enter_the_graph(self, toy: ToySystem) -> None:
        assert toy.graph.n_heavy_atoms == 7
        assert set(toy.graph.names) == set(toluene_coordinates())

    def test_aromaticity_is_perceived(self, toy: ToySystem) -> None:
        aromatic = [
            toy.graph.name(atom.GetIdx())
            for atom in toy.graph.mol.GetAtoms()
            if atom.GetIsAromatic()
        ]
        assert sorted(aromatic) == [f"C{index}" for index in range(1, 7)]
        assert toy.graph.sanitized is True

    def test_coordinates_come_from_the_structure_unchanged(
        self, toy: ToySystem
    ) -> None:
        expected = toluene_coordinates()
        coords = toy.graph.coords()
        for index, name in enumerate(toy.graph.names):
            np.testing.assert_allclose(
                coords[index], expected[name], rtol=0, atol=5e-4
            )

    def test_substitution_pattern_matches_the_geometry(self, toy: ToySystem) -> None:
        hydrogens = {
            toy.graph.name(atom.GetIdx()): atom.GetTotalNumHs()
            for atom in toy.graph.mol.GetAtoms()
        }
        assert hydrogens["C1"] == 0, "the substituted ring carbon has no hydrogen"
        assert hydrogens["C7"] == 3, "the methyl has three"
        assert all(hydrogens[f"C{index}"] == 1 for index in range(2, 7))

    def test_hydrogens_are_placed_at_chemically_sensible_distances(
        self, toy: ToySystem
    ) -> None:
        mol = toy.graph.mol_with_hs
        positions = np.asarray(mol.GetConformer().GetPositions())
        lengths = [
            float(
                np.linalg.norm(
                    positions[atom.GetIdx()]
                    - positions[atom.GetNeighbors()[0].GetIdx()]
                )
            )
            for atom in mol.GetAtoms()
            if atom.GetAtomicNum() == 1
        ]
        assert len(lengths) == 8
        # RDKit uses standard bond lengths; anything outside this window would
        # mean the hydrogens were not placed from the real geometry.
        assert all(0.9 <= length <= 1.2 for length in lengths)

    def test_aromatic_hydrogens_point_radially_outwards(self, toy: ToySystem) -> None:
        # On a flat ring centred at the origin, a ring hydrogen must lie in the
        # plane and point directly away from the centre. This is the property
        # the exit directions depend on, so it is asserted rather than assumed.
        mol = toy.graph.mol_with_hs
        positions = np.asarray(mol.GetConformer().GetPositions())
        for atom in mol.GetAtoms():
            if atom.GetAtomicNum() != 1:
                continue
            parent = atom.GetNeighbors()[0]
            parent_name = toy.graph.name(parent.GetIdx())
            if parent_name == "C7":
                continue
            parent_position = positions[parent.GetIdx()]
            direction = positions[atom.GetIdx()] - parent_position
            direction /= np.linalg.norm(direction)
            radial = parent_position / np.linalg.norm(parent_position)
            assert float(np.dot(direction, radial)) == pytest.approx(1.0, abs=0.02)
            assert abs(float(direction[2])) < 0.02


class TestSourceDisagreement:
    def test_an_unmodelled_atom_is_reported_and_excluded_from_geometry(
        self, toy: ToySystem, tmp_path: Path
    ) -> None:
        # Drop C5 from the coordinates while leaving it in the definition, as
        # happens whenever part of a ligand is disordered.
        residue = ligand_residue(toy.systems.bound, toy.site).copy()
        residue.detach_child(next(a.id for a in residue if a.get_name() == "C5"))

        graph = build_ligand_graph(read_component(toy.component_path), residue)

        assert graph.missing_from_structure == ("C5",)
        assert graph.n_heavy_atoms == 7, "topology must stay whole"
        assert int(graph.has_coords.sum()) == 6
        assert not np.isfinite(graph.coords()[graph.index_of["C5"]]).any()

    def test_an_undefined_atom_in_the_structure_is_reported_and_ignored(
        self, toy: ToySystem
    ) -> None:
        residue = ligand_residue(toy.systems.bound, toy.site).copy()
        extra = next(iter(residue)).copy()
        extra.id = "C99"
        extra.name = "C99"
        extra.fullname = "C99"
        residue.add(extra)

        graph = build_ligand_graph(read_component(toy.component_path), residue)

        assert graph.extra_in_structure == ("C99",)
        assert graph.n_heavy_atoms == 7

    def test_completely_mismatched_names_are_fatal(
        self, toy: ToySystem, tmp_path: Path
    ) -> None:
        spec = toluene_component("ZZZ")
        spec.atoms = [(f"X{name}", element, charge) for name, element, charge in spec.atoms]
        spec.bonds = [(f"X{a}", f"X{b}", order) for a, b, order in spec.bonds]
        path = write_component_cif(tmp_path / "mismatch.cif", spec)

        with pytest.raises(ChemistryError, match="no atom name is shared"):
            build_ligand_graph(
                read_component(path), ligand_residue(toy.systems.bound, toy.site)
            )


class TestDegradedSanitisation:
    def test_a_bad_valence_degrades_instead_of_crashing(
        self, toy: ToySystem, tmp_path: Path
    ) -> None:
        # Five bonds on a carbon: RDKit cannot sanitise it, but ring perception
        # and geometry are still usable and the run should continue.
        spec = toluene_component("BAD")
        spec.atoms.append(("C8", "C", 0))
        spec.atoms.append(("C9", "C", 0))
        spec.bonds.append(("C1", "C8", "SING"))
        spec.bonds.append(("C1", "C9", "SING"))
        path = write_component_cif(tmp_path / "bad.cif", spec)

        graph = build_ligand_graph(
            read_component(path),
            ligand_residue(toy.systems.bound, toy.site),
            add_hydrogens=True,
        )

        assert graph.sanitized is False
        assert graph.n_heavy_atoms == 9
        assert graph.mol_with_hs.GetNumAtoms() == 9, "no hydrogens without a valence model"
        assert Chem.GetSymmSSSR(graph.mol), "rings are still found"
