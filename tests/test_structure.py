"""Choosing the ligand and building the bound and free systems."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from exitscan.structure import (
    StructureError,
    build_systems,
    find_ligand_sites,
    heavy_atoms,
    ligand_residue,
    load_model,
    select_site,
)

from .conftest import LIGAND_CHAIN, LIGAND_CODE, LIGAND_SEQ, ToySystem
from .helpers import AtomRecord, write_structure_cif


class TestFindingComponents:
    def test_solvent_and_polymer_are_not_components(self, toy: ToySystem) -> None:
        model = load_model(toy.entry_path, "TOY")
        names = {site.resname for site in find_ligand_sites(model)}
        assert names == {LIGAND_CODE, "EDO"}, "HOH and ALA must not be listed"

    def test_components_are_ordered_largest_first(self, toy: ToySystem) -> None:
        model = load_model(toy.entry_path, "TOY")
        sites = find_ligand_sites(model)
        counts = [site.n_heavy_atoms for site in sites]
        assert counts == sorted(counts, reverse=True)
        assert sites[0].resname == LIGAND_CODE

    def test_the_site_records_exactly_where_it_is(self, toy: ToySystem) -> None:
        assert toy.site.chain_id == LIGAND_CHAIN
        assert toy.site.seq_id == LIGAND_SEQ
        assert toy.site.label == f"{LIGAND_CODE} {LIGAND_CHAIN}{LIGAND_SEQ}"


class TestSelecting:
    def test_default_is_the_largest_component(self, toy: ToySystem) -> None:
        model = load_model(toy.entry_path, "TOY")
        assert select_site(find_ligand_sites(model)).resname == LIGAND_CODE

    def test_unknown_code_lists_what_is_available(self, toy: ToySystem) -> None:
        model = load_model(toy.entry_path, "TOY")
        with pytest.raises(StructureError, match=f"EDO|{LIGAND_CODE}"):
            select_site(find_ligand_sites(model), ligand_code="XYZ")

    def test_wrong_chain_reports_the_chains_that_do_have_it(
        self, toy: ToySystem
    ) -> None:
        model = load_model(toy.entry_path, "TOY")
        with pytest.raises(StructureError, match=f"chain\\(s\\): {LIGAND_CHAIN}"):
            select_site(
                find_ligand_sites(model), ligand_code=LIGAND_CODE, chain_id="Z"
            )

    def test_an_apo_structure_says_so(self, tmp_path: Path) -> None:
        path = write_structure_cif(
            tmp_path / "apo.cif",
            [AtomRecord("CA", "C", "ALA", "A", 1, (0.0, 0.0, 0.0))],
            entry_id="APO",
        )
        model = load_model(path, "APO")
        with pytest.raises(StructureError, match="no non-solvent"):
            select_site(find_ligand_sites(model))

    def test_two_copies_pick_the_first_deterministically(self, tmp_path: Path) -> None:
        atoms = [
            AtomRecord("C1", "C", "LIG", chain, 500, (0.0, 0.0, 0.0), hetatm=True)
            for chain in ("B", "A")
        ]
        path = write_structure_cif(tmp_path / "two.cif", atoms, entry_id="TWO")
        model = load_model(path, "TWO")
        sites = find_ligand_sites(model)
        assert len(sites) == 2
        # Equal size, so the tie is broken by chain id, not by file order.
        assert select_site(sites).chain_id == "A"
        assert select_site(sites, chain_id="B").chain_id == "B"


class TestModels:
    def test_out_of_range_model_index_is_rejected(self, toy: ToySystem) -> None:
        with pytest.raises(StructureError, match="out of range"):
            load_model(toy.entry_path, "TOY", model_index=3)


class TestBuildingSystems:
    def test_free_system_holds_only_the_ligand(self, toy: ToySystem) -> None:
        free_residues = [residue for residue in toy.systems.free.get_residues()]
        assert len(free_residues) == 1
        assert free_residues[0].get_resname() == LIGAND_CODE

    def test_the_ligand_does_not_move_between_the_two_systems(
        self, toy: ToySystem
    ) -> None:
        # The whole method depends on this: if the coordinates differed, the
        # difference in surface area would not be attributable to the protein.
        bound = {
            atom.get_name(): atom.coord
            for atom in heavy_atoms(ligand_residue(toy.systems.bound, toy.site))
        }
        free = {
            atom.get_name(): atom.coord
            for atom in heavy_atoms(ligand_residue(toy.systems.free, toy.site))
        }
        assert bound.keys() == free.keys()
        for name in bound:
            np.testing.assert_array_equal(bound[name], free[name])

    def test_solvent_and_other_components_are_removed_and_counted(
        self, toy: ToySystem
    ) -> None:
        assert toy.systems.removed_solvent == 1
        assert toy.systems.removed_components == ("EDO x1",)
        resnames = {
            residue.get_resname() for residue in toy.systems.bound.get_residues()
        }
        assert "HOH" not in resnames
        assert "EDO" not in resnames

    def test_building_does_not_mutate_the_parsed_model(self, toy: ToySystem) -> None:
        model = load_model(toy.entry_path, "TOY")
        before = sum(1 for _ in model.get_residues())
        site = select_site(find_ligand_sites(model), ligand_code=LIGAND_CODE)
        build_systems(model, site, assembly_chains="all")
        assert sum(1 for _ in model.get_residues()) == before

    def test_contacting_excludes_a_chain_that_is_out_of_reach(
        self, toy_builder
    ) -> None:
        # The wall is 7.6 A from the nearest ligand atom, so it is not part of
        # the binding site and must not be included by the default selection.
        far = toy_builder(-9.0)
        model = load_model(far.entry_path, "TOY")
        site = select_site(find_ligand_sites(model), ligand_code=LIGAND_CODE)

        contacting = build_systems(model, site, assembly_chains="contacting")
        everything = build_systems(model, site, assembly_chains="all")
        selected = build_systems(model, site, assembly_chains="selected")

        assert contacting.chains_included == (LIGAND_CHAIN,)
        assert contacting.polymer_residues == 0
        assert set(everything.chains_included) == {"A", LIGAND_CHAIN}
        assert everything.polymer_residues > 0
        assert selected.chains_included == (LIGAND_CHAIN,)

    def test_contacting_includes_a_chain_that_is_in_reach(self, toy_builder) -> None:
        near = toy_builder(-5.0)
        model = load_model(near.entry_path, "TOY")
        site = select_site(find_ligand_sites(model), ligand_code=LIGAND_CODE)
        contacting = build_systems(model, site, assembly_chains="contacting")
        assert set(contacting.chains_included) == {"A", LIGAND_CHAIN}

    def test_unknown_assembly_option_is_rejected(self, toy: ToySystem) -> None:
        model = load_model(toy.entry_path, "TOY")
        site = select_site(find_ligand_sites(model), ligand_code=LIGAND_CODE)
        with pytest.raises(ValueError, match="assembly_chains"):
            build_systems(model, site, assembly_chains="nearby")


class TestHelpers:
    def test_heavy_atoms_drops_hydrogen_and_deuterium(self, tmp_path: Path) -> None:
        atoms = [
            AtomRecord("C1", "C", "LIG", "A", 1, (0.0, 0.0, 0.0), hetatm=True),
            AtomRecord("H1", "H", "LIG", "A", 1, (1.0, 0.0, 0.0), hetatm=True),
            AtomRecord("D1", "D", "LIG", "A", 1, (0.0, 1.0, 0.0), hetatm=True),
        ]
        path = write_structure_cif(tmp_path / "h.cif", atoms, entry_id="H")
        model = load_model(path, "H")
        residue = next(model.get_residues())
        assert [atom.get_name() for atom in heavy_atoms(residue)] == ["C1"]

