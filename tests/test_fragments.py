"""Fragment assignment, on molecules whose ring systems are obvious.

These are topology tests, so they are written against SMILES: anyone reading
`C1CCC2(CC1)CCCC2` can see there is one spiro system of nine carbons, and the
test says exactly that.
"""

from __future__ import annotations

import pandas as pd
import pytest

from exitscan.fragments import assign_fragments, summarise_fragments

from .conftest import ToySystem
from .helpers import graph_from_smiles


def fragment_sizes(smiles: str) -> list[int]:
    graph = graph_from_smiles(smiles)
    return sorted(fragment.n_atoms for fragment in assign_fragments(graph))


class TestRingSystemMerging:
    @pytest.mark.parametrize(
        ("smiles", "description", "expected_cores"),
        [
            ("c1ccccc1", "benzene", [6]),
            ("c1ccc2ccccc2c1", "naphthalene: two rings sharing an edge", [10]),
            ("C1CCC2(CC1)CCCC2", "spiro[4.5]decane: two rings sharing one atom", [10]),
            ("c1ccc(-c2ccccc2)cc1", "biphenyl: two rings joined by a bond", [6, 6]),
            ("C1CC2CCC1CC2", "bicyclo[2.2.2]octane: bridged", [8]),
            ("c1ccc2c(c1)[nH]cc2", "indole: fused five and six", [9]),
        ],
    )
    def test_cores_merge_exactly_when_they_share_an_atom(
        self, smiles: str, description: str, expected_cores: list[int]
    ) -> None:
        graph = graph_from_smiles(smiles)
        fragments = assign_fragments(graph)
        sizes = sorted(len(fragment.core_indices) for fragment in fragments)
        assert sizes == sorted(expected_cores), description

    def test_a_spiro_centre_belongs_to_one_fragment_only(self) -> None:
        graph = graph_from_smiles("C1CCC2(CC1)CCCC2")
        fragments = assign_fragments(graph)
        assert len(fragments) == 1
        assert len(set(fragments.assignment.values())) == 1


class TestSubstituentAssignment:
    def test_a_substituent_joins_its_nearest_ring(self) -> None:
        # Toluene: the methyl is one bond from the ring, so it joins it.
        graph = graph_from_smiles("Cc1ccccc1")
        fragments = assign_fragments(graph)
        assert len(fragments) == 1
        assert fragments.fragments[0].n_atoms == 7
        assert len(fragments.fragments[0].core_indices) == 6

    def test_a_bridge_is_split_by_distance(self) -> None:
        # Two rings joined by a three-carbon bridge: the outer bridge atoms go
        # to the ring they are closer to, and the middle one is a tie.
        graph = graph_from_smiles("c1ccccc1CCCc1ccccc1")
        fragments = assign_fragments(graph)
        assert len(fragments) == 2
        assert sorted(fragment.n_atoms for fragment in fragments) == [7, 8]
        assert len(fragments.ties) == 1, "the central atom is equidistant"

    def test_ties_go_to_the_lower_numbered_fragment_and_are_recorded(self) -> None:
        graph = graph_from_smiles("c1ccccc1CCCc1ccccc1")
        fragments = assign_fragments(graph)
        atom_index, options = fragments.ties[0]
        assert len(options) == 2
        assert fragments.assignment[atom_index] == min(options)

    def test_every_atom_is_assigned_exactly_once(self) -> None:
        graph = graph_from_smiles("CC(=O)Nc1ccc(cc1)S(=O)(=O)N1CCC(CC1)Oc1ccncc1")
        fragments = assign_fragments(graph)
        assert set(fragments.assignment) == set(range(graph.n_heavy_atoms))
        total = sum(fragment.n_atoms for fragment in fragments)
        assert total == graph.n_heavy_atoms


class TestNoRings:
    def test_an_acyclic_molecule_falls_back_to_components(self) -> None:
        graph = graph_from_smiles("CCCCO")
        fragments = assign_fragments(graph)
        assert len(fragments) == 1
        assert fragments.fragments[0].n_atoms == 5
        assert fragments.fragments[0].is_ring_system is False
        assert "acyclic" in fragments.fragments[0].label

    def test_disconnected_pieces_become_separate_fragments(self) -> None:
        graph = graph_from_smiles("CCO.CCC")
        assert len(assign_fragments(graph)) == 2


class TestLabels:
    @pytest.mark.parametrize(
        ("smiles", "fragment_of_interest"),
        [
            ("c1ccccc1", "aromatic 6-ring carbocyclic"),
            ("C1CCCCC1", "saturated 6-ring carbocyclic"),
            ("c1ccncc1", "aromatic 6-ring with N"),
            ("C1CCNC1", "saturated 5-ring with N"),
            ("c1ccc2ccccc2c1", "aromatic fused 6+6-ring system carbocyclic"),
        ],
    )
    def test_labels_describe_what_the_graph_contains(
        self, smiles: str, fragment_of_interest: str
    ) -> None:
        graph = graph_from_smiles(smiles)
        labels = [fragment.label for fragment in assign_fragments(graph)]
        assert fragment_of_interest in labels, labels

    def test_numbering_is_stable_across_runs(self) -> None:
        smiles = "c1ccccc1CCCc1ccncc1"
        first = [f.label for f in assign_fragments(graph_from_smiles(smiles))]
        second = [f.label for f in assign_fragments(graph_from_smiles(smiles))]
        assert first == second


class TestSummaries:
    def test_areas_are_summed_and_fractions_recomputed_from_the_sums(
        self, toy: ToySystem
    ) -> None:
        fragments = assign_fragments(toy.graph)
        atoms = pd.DataFrame(
            {
                "atom_name": list(toy.graph.names),
                "sasa_free": [10.0] * toy.graph.n_heavy_atoms,
                # One atom fully buried, the rest fully exposed: the mean of the
                # per-atom fractions would be 6/7, while the correct answer from
                # the summed areas is 60/70. They agree here only because the
                # free areas are equal, which is why the next test varies them.
                "sasa_bound": [0.0] + [10.0] * (toy.graph.n_heavy_atoms - 1),
            }
        )
        summary = summarise_fragments(fragments, atoms, toy.graph)

        assert len(summary) == 1
        row = summary.iloc[0]
        assert row["n_atoms"] == 7
        assert row["sasa_free"] == pytest.approx(70.0)
        assert row["sasa_bound"] == pytest.approx(60.0)
        assert row["exposed_fraction"] == pytest.approx(60.0 / 70.0)
        assert row["buried_fraction"] == pytest.approx(10.0 / 70.0)

    def test_a_large_buried_atom_outweighs_small_exposed_ones(
        self, toy: ToySystem
    ) -> None:
        fragments = assign_fragments(toy.graph)
        n = toy.graph.n_heavy_atoms
        atoms = pd.DataFrame(
            {
                "atom_name": list(toy.graph.names),
                "sasa_free": [100.0] + [1.0] * (n - 1),
                "sasa_bound": [0.0] + [1.0] * (n - 1),
            }
        )
        summary = summarise_fragments(fragments, atoms, toy.graph)
        exposed = float(summary.iloc[0]["exposed_fraction"])
        per_atom_mean = (0.0 + (n - 1)) / n
        assert exposed == pytest.approx(6.0 / 106.0)
        assert exposed < per_atom_mean, "area weighting must dominate atom counting"

    def test_fragment_labels_are_carried_through(self, toy: ToySystem) -> None:
        fragments = assign_fragments(toy.graph)
        atoms = pd.DataFrame(
            {
                "atom_name": list(toy.graph.names),
                "sasa_free": 1.0,
                "sasa_bound": 1.0,
            }
        )
        summary = summarise_fragments(fragments, atoms, toy.graph)
        assert summary.iloc[0]["fragment"] == "F1"
        assert "aromatic" in summary.iloc[0]["label"]
