"""The hand-written statistics, checked against SciPy.

The package implements its own exact tests so that every number in the write-up
can be traced to a few lines of arithmetic. That is only worth anything if the
arithmetic is right, so each function is compared with an independent,
widely used implementation on many inputs, including awkward ones.

SciPy is a test-time dependency only.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest

stats = pytest.importorskip("scipy.stats")

from exitscan.statistics import (  # noqa: E402
    fisher_combine,
    fisher_exact_2x2,
    hypergeometric_hit_probability,
    mann_whitney_exact,
)


def random_tables(n: int, seed: int) -> list[tuple[int, int, int, int]]:
    rng = np.random.default_rng(seed)
    return [tuple(int(x) for x in rng.integers(0, 40, size=4)) for _ in range(n)]  # type: ignore[misc]


class TestFisherExact:
    @pytest.mark.parametrize("alternative", ["greater", "less", "two-sided"])
    def test_matches_scipy_on_random_tables(self, alternative: str) -> None:
        for a, b, c, d in random_tables(300, seed=1):
            if a + b + c + d == 0:
                continue
            ours = fisher_exact_2x2(a, b, c, d, alternative=alternative).p_value
            theirs = stats.fisher_exact([[a, b], [c, d]], alternative=alternative).pvalue
            assert ours == pytest.approx(theirs, rel=1e-9, abs=1e-12), (a, b, c, d)

    def test_matches_scipy_on_the_tables_this_experiment_produces(self) -> None:
        # Sizes and imbalances of the real validation: few known atoms among
        # about a hundred candidates.
        for table in [(20, 3, 22, 96), (14, 3, 8, 87), (8, 3, 8, 61), (5, 1, 1, 5)]:
            a, b, c, d = table
            ours = fisher_exact_2x2(a, b, c, d).p_value
            theirs = stats.fisher_exact([[a, b], [c, d]], alternative="greater").pvalue
            assert ours == pytest.approx(theirs, rel=1e-9)

    def test_odds_ratio_matches_scipy_when_defined(self) -> None:
        ours = fisher_exact_2x2(20, 3, 22, 96).statistic
        theirs = (20 * 96) / (3 * 22)  # the sample odds ratio SciPy also reports
        assert ours == pytest.approx(theirs)


class TestHypergeometricHit:
    def test_matches_scipy_over_a_grid(self) -> None:
        for n in range(1, 25):
            for known in range(0, n + 1):
                for k in range(0, n + 1):
                    ours = hypergeometric_hit_probability(n, known, k)
                    theirs = 1.0 - stats.hypergeom.pmf(0, n, known, k)
                    assert ours == pytest.approx(theirs, abs=1e-12), (n, known, k)


class TestFisherCombine:
    def test_matches_scipy(self) -> None:
        rng = np.random.default_rng(2)
        for _ in range(200):
            values = rng.uniform(1e-6, 1.0, size=int(rng.integers(1, 12))).tolist()
            ours = fisher_combine(values)
            theirs = stats.combine_pvalues(values, method="fisher")
            assert ours.statistic == pytest.approx(theirs.statistic, rel=1e-9)
            assert ours.p_value == pytest.approx(theirs.pvalue, rel=1e-7)


class TestMannWhitney:
    def test_matches_scipy_exact_without_ties(self) -> None:
        rng = np.random.default_rng(3)
        for _ in range(150):
            n_a, n_b = (int(x) for x in rng.integers(2, 8, size=2))
            values = rng.permutation(n_a + n_b).astype(float) + rng.uniform(
                0, 0.1, size=n_a + n_b
            )
            first, second = values[:n_a].tolist(), values[n_a:].tolist()
            ours = mann_whitney_exact(first, second).p_value
            theirs = stats.mannwhitneyu(
                first, second, alternative="two-sided", method="exact"
            ).pvalue
            assert ours == pytest.approx(theirs, rel=1e-9), (first, second)

    def test_with_ties_matches_a_brute_force_enumeration(self) -> None:
        # SciPy's exact method does not handle ties, so for tied data the
        # reference is computed here directly: every way of assigning the pooled
        # values to the two groups, with the same mid-rank statistic.
        first = [1.0, 2.0, 2.0, 3.0]
        second = [2.0, 3.0, 4.0, 4.0, 5.0]
        pooled = np.array(first + second)
        ranks = stats.rankdata(pooled)

        def u_of(indices: tuple[int, ...]) -> float:
            n = len(indices)
            return float(ranks[list(indices)].sum()) - n * (n + 1) / 2.0

        observed = u_of(tuple(range(len(first))))
        mean = len(first) * len(second) / 2.0
        deviations = [
            abs(u_of(c) - mean)
            for c in itertools.combinations(range(len(pooled)), len(first))
        ]
        expected = sum(d >= abs(observed - mean) - 1e-9 for d in deviations) / len(
            deviations
        )
        assert mann_whitney_exact(first, second).p_value == pytest.approx(expected)
