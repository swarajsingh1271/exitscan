"""Lysine accessibility, the second structural requirement for degradation."""

from __future__ import annotations

import numpy as np
import pytest

from exitscan.config import LysineParams, SasaParams
from exitscan.structure import build_systems, find_ligand_sites, load_model, select_site
from exitscan.ubiquitination import ACCEPTOR_ATOM, survey_lysines, target_chain

from .helpers import AtomRecord, write_structure_cif


def _lysine(seq_id: int, position, *, chain: str = "A", with_nz: bool = True):
    """A minimal lysine: backbone plus a side chain ending in its amine."""
    x, y, z = position
    atoms = [
        AtomRecord("N", "N", "LYS", chain, seq_id, (x, y, z)),
        AtomRecord("CA", "C", "LYS", chain, seq_id, (x + 1.5, y, z)),
        AtomRecord("C", "C", "LYS", chain, seq_id, (x + 2.5, y, z)),
        AtomRecord("O", "O", "LYS", chain, seq_id, (x + 3.0, y + 1.0, z)),
        AtomRecord("CB", "C", "LYS", chain, seq_id, (x + 1.5, y + 1.5, z)),
    ]
    if with_nz:
        atoms.append(
            AtomRecord(ACCEPTOR_ATOM, "N", "LYS", chain, seq_id, (x + 1.5, y + 5.0, z))
        )
    return atoms


@pytest.fixture
def lysine_system(tmp_path):
    atoms = [
        *_lysine(1, (0.0, 0.0, 0.0)),
        *_lysine(2, (0.0, 0.0, 12.0)),
        *_lysine(3, (0.0, 0.0, 24.0), with_nz=False),
        AtomRecord("C1", "C", "LIG", "B", 900, (0.0, 0.0, 6.0), hetatm=True),
    ]
    path = write_structure_cif(tmp_path / "lys.cif", atoms, entry_id="LYS")
    model = load_model(path, "LYS")
    site = select_site(find_ligand_sites(model))
    return build_systems(model, site, assembly_chains="all")


class TestSurvey:
    def test_every_lysine_is_reported_including_unresolved_side_chains(
        self, lysine_system
    ) -> None:
        survey = survey_lysines(lysine_system.bound, sasa=SasaParams(n_points=192))
        assert survey.n_total == 3
        unresolved = survey.table[~survey.table["side_chain_modelled"]]
        assert len(unresolved) == 1
        assert unresolved.iloc[0]["seq_id"] == 3

    def test_an_exposed_amine_is_counted_as_exposed(self, lysine_system) -> None:
        survey = survey_lysines(lysine_system.bound, sasa=SasaParams(n_points=960))
        modelled = survey.table[survey.table["side_chain_modelled"]]
        assert modelled["nz_sasa"].min() > 20.0
        assert int(modelled["is_exposed"].sum()) == 2

    def test_distances_are_measured_from_the_given_exit_point(
        self, lysine_system
    ) -> None:
        exit_point = np.array([0.0, 0.0, 6.0])
        survey = survey_lysines(
            lysine_system.bound, exit_point=exit_point, sasa=SasaParams(n_points=192)
        )
        modelled = survey.table[survey.table["side_chain_modelled"]]
        # Both amines sit at (1.5, 5.0) across the axis and 6 A along it:
        # sqrt(1.5^2 + 5^2 + 6^2).
        expected = float(np.sqrt(1.5**2 + 5.0**2 + 6.0**2))
        assert modelled["distance_to_exit"].to_numpy() == pytest.approx(expected)

    def test_reach_bands_count_only_exposed_lysines(self, lysine_system) -> None:
        survey = survey_lysines(
            lysine_system.bound,
            exit_point=np.array([0.0, 0.0, 6.0]),
            sasa=SasaParams(n_points=960),
        )
        assert survey.within(5.0) == 0
        assert survey.within(25.0) == 2

    def test_raising_the_threshold_reduces_the_count(self, lysine_system) -> None:
        strict = survey_lysines(
            lysine_system.bound,
            sasa=SasaParams(n_points=960),
            params=LysineParams(exposed_area=1000.0),
        )
        assert strict.n_exposed == 0

    def test_a_structure_without_lysines_is_handled(self, toy) -> None:
        survey = survey_lysines(toy.systems.bound, sasa=SasaParams(n_points=96))
        assert survey.n_total == 0
        assert survey.n_exposed == 0
        assert survey.within(10.0) == 0


@pytest.fixture
def two_chain_system(tmp_path):
    """A ligand bound to chain A, with a second copy of the protein far away.

    Chain B stands in for a neighbouring molecule in the crystal: it carries a
    lysine too, but it is not what the ligand is bound to.
    """
    atoms = [
        *_lysine(1, (0.0, 0.0, 0.0), chain="A"),
        *_lysine(1, (0.0, 0.0, 30.0), chain="B"),
        AtomRecord("C1", "C", "LIG", "A", 900, (2.0, 2.5, 0.0), hetatm=True),
    ]
    path = write_structure_cif(tmp_path / "two.cif", atoms, entry_id="TWO")
    model = load_model(path, "TWO")
    site = select_site(find_ligand_sites(model))
    return build_systems(model, site, assembly_chains="all"), site


class TestTargetChain:
    def test_the_chain_the_ligand_touches_is_chosen(self, two_chain_system) -> None:
        systems, site = two_chain_system
        assert target_chain(systems.bound, site) == "A"

    def test_survey_counts_only_the_target_chain(self, two_chain_system) -> None:
        systems, site = two_chain_system
        everything = survey_lysines(systems.bound, sasa=SasaParams(n_points=96))
        only_target = survey_lysines(
            systems.bound,
            target=target_chain(systems.bound, site),
            sasa=SasaParams(n_points=96),
        )
        # Counting every chain double counts the same residue once per copy,
        # which is exactly the inflation this restriction exists to remove.
        assert everything.n_total == 2
        assert only_target.n_total == 1
        assert set(only_target.table["chain"]) == {"A"}

    def test_a_chain_with_no_lysines_gives_an_empty_survey(
        self, two_chain_system
    ) -> None:
        systems, _ = two_chain_system
        survey = survey_lysines(
            systems.bound, target="Z", sasa=SasaParams(n_points=96)
        )
        assert survey.n_total == 0
        assert survey.n_exposed == 0

    def test_a_ligand_with_no_protein_nearby_is_an_error(self, toy_free) -> None:
        with pytest.raises(ValueError, match="no protein"):
            target_chain(toy_free.systems.bound, toy_free.site)

    def test_a_distant_protein_is_an_error_not_a_guess(self, two_chain_system) -> None:
        systems, site = two_chain_system
        with pytest.raises(ValueError, match="within"):
            target_chain(systems.bound, site, cutoff=0.5)
