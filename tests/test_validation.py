"""The validation statistics, against answers worked out by hand.

Every expectation is arithmetic done on paper on a molecule small enough to hold
in one's head, never the output of the code under test.
"""

from __future__ import annotations

import itertools
import math
from typing import ClassVar

import numpy as np
import pandas as pd
import pytest

from exitscan.validation import (
    BASELINE_MATCHED,
    BASELINE_TOP_K,
    LEVELS,
    SELECTION_TOP_K,
    SELECTION_VIABLE,
    Criterion,
    Observation,
    collapse,
    connected_components,
    connected_group_permutation,
    contingency,
    derive_criteria,
    enrichment_table,
    evaluate_criteria,
    joint_chance_of_passing,
    rediscovery_table,
    select,
)


def path_graph(names: list[str]) -> dict[str, tuple[str, ...]]:
    """Atoms bonded in a line: a-b-c-d-..."""
    adjacency: dict[str, list[str]] = {name: [] for name in names}
    for left, right in itertools.pairwise(names):
        adjacency[left].append(right)
        adjacency[right].append(left)
    return {name: tuple(neighbours) for name, neighbours in adjacency.items()}


def observation(
    *,
    ligand: str = "L",
    entry: str = "E1",
    chain: str = "A",
    candidates: tuple[str, ...] = ("a", "b", "c", "d", "e", "f"),
    known: tuple[frozenset[str], ...] = (frozenset({"a", "b"}),),
    viable: frozenset[str] = frozenset({"a", "c"}),
    ranking: tuple[str, ...] | None = None,
    exposure: dict[str, float] | None = None,
    adjacency: dict[str, tuple[str, ...]] | None = None,
) -> Observation:
    return Observation(
        ligand=ligand,
        entry=entry,
        chain=chain,
        candidates=candidates,
        known_groups=known,
        viable=viable,
        ranking=ranking if ranking is not None else candidates,
        exposure=exposure
        or {"a": 0.9, "b": 0.1, "c": 0.8, "d": 0.7, "e": 0.2, "f": 0.1},
        adjacency=adjacency or path_graph(list(candidates)),
    )


class TestConnectedComponents:
    def test_two_separate_pieces_of_a_chain(self) -> None:
        graph = path_graph(["a", "b", "c", "d", "e"])
        pieces = connected_components({"a", "b", "d", "e"}, graph)
        assert set(pieces) == {frozenset({"a", "b"}), frozenset({"d", "e"})}

    def test_a_connected_set_is_one_piece(self) -> None:
        graph = path_graph(["a", "b", "c"])
        assert connected_components({"a", "b", "c"}, graph) == (
            frozenset({"a", "b", "c"}),
        )

    def test_larger_pieces_come_first(self) -> None:
        graph = path_graph(["a", "b", "c", "d", "e", "f"])
        pieces = connected_components({"a", "c", "d", "e"}, graph)
        assert [len(piece) for piece in pieces] == [3, 1]

    def test_nothing_gives_nothing(self) -> None:
        assert connected_components(set(), {}) == ()


class TestSelect:
    def test_exposure_only_ranks_by_exposure_and_breaks_ties_by_name(self) -> None:
        obs = observation(exposure={"a": 0.5, "b": 0.5, "c": 0.9, "d": 0.5, "e": 0.0, "f": 0.0})
        chosen = select(obs, top_k=2)[BASELINE_TOP_K]
        # c is the most exposed; a, b and d tie, and the name decides.
        assert chosen == frozenset({"c", "a"})

    def test_the_matched_baseline_picks_as_many_as_the_method_called_viable(self) -> None:
        obs = observation(viable=frozenset({"b", "e", "f"}))
        assert len(select(obs, top_k=2)[BASELINE_MATCHED]) == 3

    def test_the_method_selections_follow_the_method(self) -> None:
        obs = observation(ranking=("d", "a", "c", "b", "e", "f"), viable=frozenset({"a"}))
        chosen = select(obs, top_k=2)
        assert chosen[SELECTION_TOP_K] == frozenset({"d", "a"})
        assert chosen[SELECTION_VIABLE] == frozenset({"a"})

    def test_a_missing_exposure_counts_as_unexposed(self) -> None:
        obs = observation(exposure={"a": 0.4})
        assert select(obs, top_k=1)[BASELINE_TOP_K] == frozenset({"a"})


class TestCollapse:
    def setup_method(self) -> None:
        self.obs = [
            observation(ligand="X", entry="1", chain="A"),
            observation(ligand="X", entry="1", chain="B"),
            observation(ligand="X", entry="2", chain="A"),
            observation(ligand="Y", entry="3", chain="A"),
        ]

    def test_copies_keeps_everything(self) -> None:
        assert len(collapse(self.obs, "copies")) == 4

    def test_entries_keeps_one_copy_per_crystal(self) -> None:
        kept = collapse(self.obs, "entries")
        assert [(o.ligand, o.entry, o.chain) for o in kept] == [
            ("X", "1", "A"),
            ("X", "2", "A"),
            ("Y", "3", "A"),
        ]

    def test_ligands_keeps_one_copy_per_molecule(self) -> None:
        assert [o.ligand for o in collapse(self.obs, "ligands")] == ["X", "Y"]

    def test_an_unknown_level_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="level"):
            collapse(self.obs, "galaxies")


class TestContingency:
    def test_the_method_table_by_hand(self) -> None:
        # known {a, b}; viable {a, c}; candidates a..f.
        #   known & viable   = {a}            -> 1
        #   known - viable   = {b}            -> 1
        #   viable - known   = {c}            -> 1
        #   everything else  = {d, e, f}      -> 3
        assert contingency([observation()], SELECTION_VIABLE, top_k=3) == (1, 1, 1, 3)

    def test_the_exposure_baseline_by_hand(self) -> None:
        # Exposure order a(.9) c(.8) d(.7) e(.2) b(.1) f(.1). Top 3 = {a, c, d}.
        #   known & chosen = {a} -> 1;  known - chosen = {b} -> 1
        #   chosen - known = {c, d} -> 2;  rest = {e, f} -> 2
        assert contingency([observation()], BASELINE_TOP_K, top_k=3) == (1, 1, 2, 2)

    def test_atoms_that_cannot_be_substituted_are_ignored(self) -> None:
        # 'ring_o' is part of the published group but has no hydrogen, so no rule
        # could ever choose it and it must not count as a miss.
        obs = observation(known=(frozenset({"a", "b", "ring_o"}),))
        assert contingency([obs], SELECTION_VIABLE, top_k=3) == (1, 1, 1, 3)

    def test_counts_add_across_observations(self) -> None:
        one = observation()
        two = observation(entry="E2")
        assert contingency([one, two], SELECTION_VIABLE, top_k=3) == (2, 2, 2, 6)

    def test_every_candidate_is_accounted_for_exactly_once(self) -> None:
        obs = observation()
        for selection in (SELECTION_VIABLE, SELECTION_TOP_K, BASELINE_MATCHED, BASELINE_TOP_K):
            assert sum(contingency([obs], selection, top_k=3)) == len(obs.candidates)

    def test_an_unknown_selection_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="selection"):
            contingency([observation()], "vibes", top_k=3)


class TestEnrichmentTable:
    def test_one_row_per_level_and_selection(self) -> None:
        table = enrichment_table([observation(), observation(entry="E2")], top_k=3)
        assert len(table) == len(LEVELS) * 4
        assert set(table["level"]) == set(LEVELS)

    def test_collapsing_reduces_the_units_and_weakens_the_evidence(self) -> None:
        # Four copies of one ligand, all perfect. Counting every copy makes the
        # result look far stronger than the single independent fact it is.
        copies = [observation(entry=f"E{i}", chain=c, viable=frozenset({"a", "b"}))
                  for i, c in enumerate("ABCD")]
        table = enrichment_table(copies, top_k=3)
        viable = table[table["selection"] == SELECTION_VIABLE].set_index("level")
        assert viable.loc["copies", "n_units"] == 4
        assert viable.loc["ligands", "n_units"] == 1
        assert viable.loc["copies", "p_value"] < viable.loc["ligands", "p_value"]

    def test_a_single_unit_matches_a_hand_computed_fisher_p(self) -> None:
        # Table (1,1,1,3): P(a >= 1) over margins (row 2/6 known, col 2/6 chosen).
        # = 1 - C(4,2)/C(6,2)... worked as a hypergeometric tail: 1 - 6/15 = 0.6.
        table = enrichment_table([observation()], top_k=3)
        row = table[(table["level"] == "ligands") & (table["selection"] == SELECTION_VIABLE)]
        assert float(row["p_value"].iloc[0]) == pytest.approx(0.6)


class TestConnectedGroupPermutation:
    NAMES: ClassVar[list[str]] = [f"n{i}" for i in range(10)]

    def _path_obs(self, selected: frozenset[str], group: frozenset[str]) -> Observation:
        return observation(
            candidates=tuple(self.NAMES),
            known=(group,),
            viable=selected,
            adjacency=path_graph(self.NAMES),
            exposure={name: 0.0 for name in self.NAMES},
        )

    def test_the_exact_probability_on_a_path_is_recovered(self) -> None:
        # A 3-atom group at one end of a 10-atom chain, selected exactly. A random
        # connected 3-group matches only when it is that same window.
        #   start n0: always grows to {n0,n1,n2}                -> 1
        #   start n1: n0 and n2 both added first or second      -> 3/4
        #   start n2: needs n1 then n0                          -> 1/4
        #   other starts cannot produce the window              -> 0
        # P = (1 + 3/4 + 1/4) / 10 = 0.2
        target = frozenset({"n0", "n1", "n2"})
        result = connected_group_permutation(
            [self._path_obs(target, target)],
            SELECTION_VIABLE,
            top_k=3,
            draws=20000,
            seed=1,
        )
        assert result.observed == 3
        assert result.p_value == pytest.approx(0.2, abs=0.015)

    def test_selecting_everything_can_never_be_significant(self) -> None:
        every = frozenset(self.NAMES)
        result = connected_group_permutation(
            [self._path_obs(every, frozenset({"n0", "n1", "n2"}))],
            SELECTION_VIABLE,
            top_k=3,
            draws=500,
            seed=2,
        )
        assert result.p_value == pytest.approx(1.0)

    def test_selecting_nothing_can_never_be_significant(self) -> None:
        result = connected_group_permutation(
            [self._path_obs(frozenset(), frozenset({"n0", "n1", "n2"}))],
            SELECTION_VIABLE,
            top_k=3,
            draws=500,
            seed=3,
        )
        assert result.observed == 0
        assert result.p_value == pytest.approx(1.0)

    def test_the_same_seed_gives_the_same_answer(self) -> None:
        target = frozenset({"n0", "n1", "n2"})
        args = ([self._path_obs(target, target)], SELECTION_VIABLE)
        first = connected_group_permutation(*args, top_k=3, draws=800, seed=9)
        second = connected_group_permutation(*args, top_k=3, draws=800, seed=9)
        assert first == second

    def test_the_p_value_is_never_zero(self) -> None:
        target = frozenset({"n0", "n1", "n2"})
        result = connected_group_permutation(
            [self._path_obs(target, target)], SELECTION_VIABLE, top_k=3, draws=200, seed=4
        )
        assert result.p_value >= 1.0 / 201.0

    def test_observed_counts_add_over_observations(self) -> None:
        target = frozenset({"n0", "n1", "n2"})
        both = [self._path_obs(target, target), self._path_obs(target, target)]
        result = connected_group_permutation(
            both, SELECTION_VIABLE, top_k=3, draws=200, seed=5
        )
        assert result.observed == 6
        assert result.n_known == 6

    def test_a_group_larger_than_the_molecule_is_an_error(self) -> None:
        # A published group of three atoms on a molecule that only has two.
        impossible = Observation(
            ligand="L",
            entry="E",
            chain="A",
            candidates=("a", "b"),
            known_groups=(frozenset({"a", "b", "c"}),),
            viable=frozenset({"a"}),
            ranking=("a", "b"),
            exposure={},
            adjacency=path_graph(["a", "b"]),
        )
        with pytest.raises(ValueError, match="connected group"):
            connected_group_permutation(
                [impossible], SELECTION_VIABLE, top_k=1, draws=100, seed=6
            )

    def test_no_published_group_is_an_error(self) -> None:
        empty = observation(known=())
        with pytest.raises(ValueError, match="published"):
            connected_group_permutation(
                [empty], SELECTION_VIABLE, top_k=1, draws=100, seed=7
            )

    def test_bad_arguments_are_rejected(self) -> None:
        obs = self._path_obs(frozenset({"n0"}), frozenset({"n0", "n1"}))
        with pytest.raises(ValueError, match="selection"):
            connected_group_permutation([obs], "nope", top_k=1, draws=100, seed=1)
        with pytest.raises(ValueError, match="draws"):
            connected_group_permutation(
                [obs], SELECTION_VIABLE, top_k=1, draws=0, seed=1
            )


class TestRediscovery:
    def test_a_known_atom_in_the_top_and_viable_passes(self) -> None:
        obs = observation(
            known=(frozenset({"c"}),),
            ranking=("a", "b", "c", "d", "e", "f"),
            viable=frozenset({"c"}),
        )
        row = rediscovery_table([obs], top_k=3).iloc[0]
        assert bool(row["passed"]) is True
        assert row["best_rank"] == 3.0
        # One marked atom, three drawn from six: the chance of hitting it is 3/6.
        assert row["p_chance"] == pytest.approx(0.5)

    def test_in_the_top_but_not_viable_does_not_pass(self) -> None:
        obs = observation(
            known=(frozenset({"c"}),),
            ranking=("c", "a", "b", "d", "e", "f"),
            viable=frozenset({"a"}),
        )
        assert bool(rediscovery_table([obs], top_k=3).iloc[0]["passed"]) is False

    def test_a_known_atom_outside_the_top_does_not_pass(self) -> None:
        obs = observation(
            known=(frozenset({"f"}),),
            ranking=("a", "b", "c", "d", "e", "f"),
            viable=frozenset({"f"}),
        )
        row = rediscovery_table([obs], top_k=3).iloc[0]
        assert bool(row["passed"]) is False
        assert row["best_rank"] == 6.0

    def test_the_joint_chance_multiplies_independent_entries_only(self) -> None:
        table = pd.DataFrame(
            {
                "ligand": ["X", "X", "Y"],
                "entry": ["1", "1", "2"],
                "p_chance": [0.5, 0.5, 0.4],
            }
        )
        # The two rows for entry 1 are one crystal, so counted once: 0.5 * 0.4.
        assert joint_chance_of_passing(table) == pytest.approx(0.2)

    def test_the_joint_chance_of_nothing_is_undefined(self) -> None:
        assert math.isnan(joint_chance_of_passing(pd.DataFrame()))


def summary_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "role": ["positive_control"] * 3 + ["negative_control", "test", "test"],
            "viable_fraction": [0.30, 0.35, 0.28, 0.10, 0.25, 0.32],
            "min_escape_atoms": [4.0, 5.0, 5.6, 7.0, 6.0, 4.5],
        }
    )


class TestCriteria:
    def test_thresholds_come_from_the_controls_and_nothing_else(self) -> None:
        by_metric = {c.metric: c for c in derive_criteria(summary_frame())}
        fraction = by_metric["viable_fraction"]
        escape = by_metric["min_escape_atoms"]
        # Parity: the weakest positive control. Separation: midway to the negative.
        assert fraction.parity == pytest.approx(0.28)
        assert fraction.separation == pytest.approx((0.28 + 0.10) / 2.0)
        assert escape.parity == pytest.approx(5.6)
        assert escape.separation == pytest.approx((5.6 + 7.0) / 2.0)

    def test_the_direction_decides_which_side_passes(self) -> None:
        higher = Criterion("m", "higher", parity=0.3, separation=0.2)
        lower = Criterion("m", "lower", parity=5.0, separation=6.0)
        assert higher.meets_parity(0.3) and not higher.meets_parity(0.29)
        assert lower.meets_parity(5.0) and not lower.meets_parity(5.1)
        assert higher.meets_separation(0.25) and not higher.meets_separation(0.19)

    def test_no_value_ever_meets_a_bar_when_it_is_missing_or_infinite(self) -> None:
        for criterion in (
            Criterion("m", "higher", 0.3, 0.2),
            Criterion("m", "lower", 5.0, 6.0),
        ):
            assert not criterion.meets_parity(float("nan"))
            assert not criterion.meets_separation(float("inf"))

    def test_evaluation_marks_each_test_copy(self) -> None:
        frame = summary_frame()
        evaluated = evaluate_criteria(
            frame[frame["role"] == "test"], derive_criteria(frame)
        )
        # Copy 1: fraction 0.25 < 0.28 parity but > 0.19 separation; escape 6.0
        # > 5.6 parity but < 6.3 separation. Copy 2 clears both bars throughout.
        assert evaluated["all_parity"].tolist() == [False, True]
        assert evaluated["all_separated"].tolist() == [True, True]

    def test_a_copy_with_no_viable_position_fails_everything(self) -> None:
        frame = pd.DataFrame(
            {
                "role": ["positive_control", "negative_control", "test"],
                "viable_fraction": [0.3, 0.1, 0.0],
                "min_escape_atoms": [5.0, 7.0, float("inf")],
            }
        )
        evaluated = evaluate_criteria(
            frame[frame["role"] == "test"], derive_criteria(frame)
        )
        assert not evaluated["all_parity"].iloc[0]
        assert not evaluated["all_separated"].iloc[0]

    def test_criteria_need_both_kinds_of_control(self) -> None:
        only_positive = summary_frame()[lambda f: f["role"] != "negative_control"]
        with pytest.raises(ValueError, match="positive and one negative"):
            derive_criteria(only_positive)

    def test_a_positive_control_with_no_finite_value_is_an_error(self) -> None:
        frame = pd.DataFrame(
            {
                "role": ["positive_control", "negative_control"],
                "viable_fraction": [np.nan, 0.1],
                "min_escape_atoms": [5.0, 7.0],
            }
        )
        with pytest.raises(ValueError, match="finite"):
            derive_criteria(frame)
