"""Statistics, against values that can be worked out by hand.

Every expectation here is a closed-form number, not a library's output, because
the whole reason these are implemented rather than imported is that the
experiment's conclusion rests on them.
"""

from __future__ import annotations

import math

import pytest

from exitscan.statistics import (
    best_rank_probability,
    bootstrap_mean_interval,
    fisher_combine,
    fisher_exact_2x2,
    hypergeometric_hit_probability,
    mann_whitney_exact,
)


class TestHypergeometricHit:
    def test_one_marked_position_in_a_single_draw(self) -> None:
        # One marked item out of ten, one draw: exactly one chance in ten.
        assert hypergeometric_hit_probability(10, 1, 1) == pytest.approx(0.1)

    def test_every_position_marked_is_certain(self) -> None:
        assert hypergeometric_hit_probability(10, 10, 3) == pytest.approx(1.0)

    def test_nothing_marked_or_nothing_drawn_is_impossible(self) -> None:
        assert hypergeometric_hit_probability(10, 0, 3) == 0.0
        assert hypergeometric_hit_probability(10, 3, 0) == 0.0

    def test_matches_the_complement_of_the_miss_probability(self) -> None:
        # Six marked of thirty-three, top three: 1 - C(27,3)/C(33,3).
        expected = 1.0 - math.comb(27, 3) / math.comb(33, 3)
        assert hypergeometric_hit_probability(33, 6, 3) == pytest.approx(expected)

    def test_more_draws_can_only_help(self) -> None:
        values = [hypergeometric_hit_probability(40, 5, k) for k in range(1, 20)]
        assert values == sorted(values)

    @pytest.mark.parametrize(
        ("n", "k", "top"), [(0, 1, 1), (10, 11, 1), (10, 2, 11), (10, -1, 1)]
    )
    def test_impossible_arguments_are_rejected(self, n: int, k: int, top: int) -> None:
        with pytest.raises(ValueError):
            hypergeometric_hit_probability(n, k, top)

    def test_best_rank_probability_agrees_at_the_same_cut(self) -> None:
        assert best_rank_probability(36, 6, 2) == pytest.approx(
            hypergeometric_hit_probability(36, 6, 2)
        )


class TestFisherCombine:
    def test_a_single_p_value_passes_through_unchanged(self) -> None:
        # With one test the chi-squared tail collapses back to the input, which
        # is the sharpest available check on the closed-form survival function.
        for value in (0.05, 0.3, 0.7, 0.999):
            assert fisher_combine([value]).p_value == pytest.approx(value, rel=1e-9)

    def test_two_independent_half_probabilities(self) -> None:
        # x = -2*ln(0.5)*2 = 2.7726, df = 4;
        # P = exp(-x/2) * (1 + x/2) = 0.5 * (1 + 1.3863).
        combined = fisher_combine([0.5, 0.5])
        assert combined.statistic == pytest.approx(-4.0 * math.log(0.5))
        half = combined.statistic / 2.0
        assert combined.p_value == pytest.approx(math.exp(-half) * (1.0 + half))

    def test_agreeing_evidence_compounds(self) -> None:
        assert fisher_combine([0.1, 0.1, 0.1]).p_value < 0.1

    def test_all_ones_cannot_reject(self) -> None:
        assert fisher_combine([1.0, 1.0, 1.0]).p_value == pytest.approx(1.0)

    @pytest.mark.parametrize("bad", [[], [0.0], [-0.1], [1.5]])
    def test_invalid_input_is_rejected(self, bad: list[float]) -> None:
        with pytest.raises(ValueError):
            fisher_combine(bad)


class TestFisherExact:
    def test_the_tea_tasting_table(self) -> None:
        # Fisher's original experiment: 3 of 4 identified correctly.
        # P(3 or 4 correct) = (16 + 1) / 70.
        outcome = fisher_exact_2x2(3, 1, 1, 3)
        assert outcome.p_value == pytest.approx(17.0 / 70.0)
        assert outcome.statistic == pytest.approx(9.0)

    def test_a_perfect_separation_gives_the_smallest_tail(self) -> None:
        outcome = fisher_exact_2x2(4, 0, 0, 4)
        assert outcome.p_value == pytest.approx(1.0 / 70.0)
        assert outcome.statistic == float("inf")

    def test_no_association_is_not_significant(self) -> None:
        assert fisher_exact_2x2(5, 5, 5, 5).p_value > 0.5

    def test_the_two_sided_tail_is_at_least_the_one_sided_one(self) -> None:
        one = fisher_exact_2x2(6, 17, 6, 112, alternative="greater")
        two = fisher_exact_2x2(6, 17, 6, 112, alternative="two-sided")
        assert two.p_value >= one.p_value

    def test_tails_are_complementary_about_the_observed_table(self) -> None:
        greater = fisher_exact_2x2(3, 1, 1, 3, alternative="greater")
        less = fisher_exact_2x2(3, 1, 1, 3, alternative="less")
        # Both tails include the observed table, so they sum to 1 plus its mass.
        assert greater.p_value + less.p_value > 1.0

    def test_negative_counts_and_unknown_alternatives_are_rejected(self) -> None:
        with pytest.raises(ValueError):
            fisher_exact_2x2(-1, 1, 1, 1)
        with pytest.raises(ValueError, match="alternative"):
            fisher_exact_2x2(1, 1, 1, 1, alternative="sideways")


class TestMannWhitney:
    def test_complete_separation_gives_the_smallest_attainable_p(self) -> None:
        outcome = mann_whitney_exact([1, 2, 3], [4, 5, 6])
        assert outcome.statistic == 0.0
        assert outcome.p_value == pytest.approx(2.0 / math.comb(6, 3))

    def test_identical_samples_cannot_be_distinguished(self) -> None:
        assert mann_whitney_exact([1, 2, 3], [1, 2, 3]).p_value == pytest.approx(1.0)

    def test_it_is_symmetric_in_its_arguments(self) -> None:
        first = mann_whitney_exact([1, 4, 6, 7], [2, 3, 5])
        second = mann_whitney_exact([2, 3, 5], [1, 4, 6, 7])
        assert first.p_value == pytest.approx(second.p_value)
        assert first.statistic == pytest.approx(second.statistic)

    def test_ties_are_handled_by_mid_ranks(self) -> None:
        outcome = mann_whitney_exact([1, 1, 1], [1, 1, 1])
        assert outcome.p_value == pytest.approx(1.0)

    def test_the_detail_states_the_resolution_limit(self) -> None:
        # The experiment leans on this: a "not significant" result with six
        # against four may simply be unresolvable, and the test says so itself.
        outcome = mann_whitney_exact([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [7.0, 8.0, 9.0, 10.0])
        assert "smallest two-sided p attainable without ties" in outcome.detail
        assert outcome.p_value == pytest.approx(2.0 / math.comb(10, 4))

    def test_ties_can_raise_the_attainable_floor(self) -> None:
        # Six tied low values against four tied high ones: the "six largest"
        # arrangement does not exist, because only four large values do, so one
        # of the two extreme tables is unreachable and the exact p is halved.
        outcome = mann_whitney_exact([1.0] * 6, [2.0] * 4)
        assert outcome.p_value == pytest.approx(1.0 / math.comb(10, 4))

    def test_empty_samples_are_rejected(self) -> None:
        with pytest.raises(ValueError):
            mann_whitney_exact([], [1, 2])


class TestBootstrap:
    def test_a_constant_sample_has_a_zero_width_interval(self) -> None:
        mean, low, high = bootstrap_mean_interval([5.0] * 8)
        assert (mean, low, high) == pytest.approx((5.0, 5.0, 5.0))

    def test_the_interval_brackets_the_mean(self) -> None:
        values = [0.646, 0.663, 0.765, 0.794, 0.645, 0.648]
        mean, low, high = bootstrap_mean_interval(values)
        assert low <= mean <= high
        assert mean == pytest.approx(sum(values) / len(values))

    def test_it_is_reproducible_from_the_recorded_seed(self) -> None:
        values = [1.0, 2.0, 3.0, 4.0]
        assert bootstrap_mean_interval(values) == bootstrap_mean_interval(values)

    def test_a_single_observation_gives_no_interval(self) -> None:
        assert bootstrap_mean_interval([3.0]) == pytest.approx((3.0, 3.0, 3.0))

    def test_infinities_are_dropped_rather_than_propagated(self) -> None:
        mean, _, _ = bootstrap_mean_interval([1.0, 2.0, float("inf")])
        assert mean == pytest.approx(1.5)
