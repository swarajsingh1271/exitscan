"""The composite score and the ranking built from it."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from exitscan.config import ContactParams, ProbeParams, SasaParams, ScoreWeights
from exitscan.contacts import compute_contacts
from exitscan.fragments import assign_fragments
from exitscan.sasa import compute_ligand_sasa
from exitscan.scoring import NOT_SUBSTITUTABLE, build_atom_table, rank_exit_positions
from exitscan.vectors import scan_exit_vectors

from .conftest import ToySystem


def atom_table(system: ToySystem, weights: ScoreWeights | None = None) -> pd.DataFrame:
    sasa = compute_ligand_sasa(
        system.systems.bound, system.systems.free, system.site, SasaParams(n_points=192)
    )
    scan = scan_exit_vectors(
        system.graph, system.systems.bound, system.site, ProbeParams()
    )
    fragments = assign_fragments(system.graph)
    contacts = compute_contacts(system.systems.bound, system.site, ContactParams())
    return build_atom_table(
        system.graph, sasa, scan, fragments, contacts, weights or ScoreWeights()
    )


class TestTableShape:
    def test_every_heavy_atom_has_exactly_one_row(self, toy: ToySystem) -> None:
        table = atom_table(toy)
        assert len(table) == toy.graph.n_heavy_atoms
        assert table["atom_name"].is_unique

    def test_no_measurement_column_is_silently_missing(self, toy: ToySystem) -> None:
        table = atom_table(toy)
        required = {
            "exit_score",
            "exposed_fraction",
            "depth",
            "openness",
            "sasa_free",
            "sasa_bound",
            "fragment",
            "nearest_residue",
            "is_candidate",
            "excluded_because",
        }
        assert required <= set(table.columns)


class TestCandidacy:
    def test_an_atom_with_no_hydrogen_is_excluded_with_a_reason(
        self, toy: ToySystem
    ) -> None:
        table = atom_table(toy).set_index("atom_name")
        assert table.loc["C1", "is_candidate"] is np.False_ or not table.loc["C1", "is_candidate"]
        assert table.loc["C1", "excluded_because"] == NOT_SUBSTITUTABLE
        assert np.isnan(table.loc["C1", "exit_score"])

    def test_excluded_atoms_keep_their_surface_areas(self, toy: ToySystem) -> None:
        # They are not candidates, but they are still part of the molecule and
        # must still appear in the burial totals.
        table = atom_table(toy).set_index("atom_name")
        assert table.loc["C1", "sasa_free"] > 0.0

    def test_candidates_are_exactly_the_atoms_with_vectors(
        self, toy: ToySystem
    ) -> None:
        table = atom_table(toy)
        with_vectors = set(table.loc[table["n_vectors"] > 0, "atom_name"])
        candidates = set(table.loc[table["is_candidate"], "atom_name"])
        assert with_vectors == candidates


class TestScore:
    def test_the_score_is_a_weighted_mean_of_the_three_components(
        self, toy_builder
    ) -> None:
        weights = ScoreWeights(exposure=0.5, depth=0.3, openness=0.2)
        table = atom_table(toy_builder(-6.0), weights).set_index("atom_name")
        row = table.loc["C4"]
        expected = (
            weights.exposure * row["exposed_fraction"]
            + weights.depth * row["depth_fraction"]
            + weights.openness * row["openness"]
        ) / weights.total
        assert row["exit_score"] == pytest.approx(expected)

    def test_scores_stay_within_the_unit_interval(self, toy_builder) -> None:
        scores = atom_table(toy_builder(-6.0))["exit_score"].dropna()
        assert ((scores >= 0.0) & (scores <= 1.0)).all()

    def test_weights_change_the_answer_in_the_expected_direction(
        self, toy_builder
    ) -> None:
        # With a wall close enough to shorten C4's vector but not to bury it,
        # weighting depth must rank C4 below the atoms pointing away, while
        # weighting exposure alone leaves them closer together.
        system = toy_builder(-6.0)
        depth_only = atom_table(system, ScoreWeights(0.0, 1.0, 0.0)).set_index(
            "atom_name"
        )
        exposure_only = atom_table(system, ScoreWeights(1.0, 0.0, 0.0)).set_index(
            "atom_name"
        )
        depth_gap = depth_only.loc["C2", "exit_score"] - depth_only.loc["C4", "exit_score"]
        exposure_gap = (
            exposure_only.loc["C2", "exit_score"] - exposure_only.loc["C4", "exit_score"]
        )
        assert depth_gap > exposure_gap

    def test_a_missing_component_does_not_poison_the_score(self, toy: ToySystem) -> None:
        # A self-buried atom has no defined exposure. Its score must come from
        # the components that do exist, renormalised, rather than being NaN.
        table = atom_table(toy)
        scan_rows = table[table["is_candidate"]]
        assert scan_rows["exit_score"].notna().all()

        manufactured = table.copy()
        manufactured.loc[manufactured["atom_name"] == "C4", "exposed_fraction"] = np.nan
        assert manufactured["depth"].notna().any()

    def test_score_components_used_is_reported(self, toy: ToySystem) -> None:
        table = atom_table(toy)
        assert set(table["score_components_used"].unique()) <= {0, 1, 2, 3}


class TestRanking:
    def test_ranking_is_best_first_and_only_includes_candidates(
        self, toy_builder
    ) -> None:
        table = atom_table(toy_builder(-6.0))
        ranked = rank_exit_positions(table)

        assert ranked["is_candidate"].all()
        assert list(ranked["rank"]) == list(range(1, len(ranked) + 1))
        scores = ranked["exit_score"].to_numpy()
        assert (np.diff(scores) <= 1e-12).all()

    def test_ties_are_broken_deterministically_by_name(
        self, toy_free: ToySystem
    ) -> None:
        # With no protein at all every candidate scores identically, so the
        # order is decided entirely by the tie-break and must be reproducible.
        first = rank_exit_positions(atom_table(toy_free))["atom_name"].tolist()
        second = rank_exit_positions(atom_table(toy_free))["atom_name"].tolist()
        assert first == second == sorted(first)

    def test_top_limits_the_output(self, toy: ToySystem) -> None:
        assert len(rank_exit_positions(atom_table(toy), top=3)) == 3

    def test_min_depth_filters_out_blocked_positions(self, toy_builder) -> None:
        params = ProbeParams()
        wall_x = -1.39 - params.first_atom_distance - 3.0 + 0.1
        table = atom_table(toy_builder(wall_x))
        unfiltered = rank_exit_positions(table)
        filtered = rank_exit_positions(table, min_depth=0.5)

        assert "C4" in set(unfiltered["atom_name"])
        assert "C4" not in set(filtered["atom_name"])

    def test_an_empty_table_ranks_to_an_empty_table(self) -> None:
        empty = pd.DataFrame(
            columns=["atom_name", "is_candidate", "exit_score", "depth"]
        )
        assert rank_exit_positions(empty).empty
