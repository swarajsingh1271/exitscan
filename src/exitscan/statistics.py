"""The statistics the experiment needs, implemented exactly.

Three questions, three tests, no approximations and no extra dependencies:

* Could the method have hit the published attachment group by luck? That is a
  question about drawing k positions from a ranked list of N without
  replacement, so the answer is an exact hypergeometric tail, not a normal
  approximation to one.

* Do several controls passing mean more than one? Their p-values are combined
  with Fisher's method, and because two copies from one crystal are not
  independent evidence, the combination is also reported over independent
  entries alone.

* Is the test ligand distinguishable from the controls? With six copies against
  four, every asymptotic rank test is invalid, so the Mann-Whitney U is
  evaluated by enumerating all splits exactly.

All three are small enough to write out, and writing them out is cheaper than
defending a library's edge cases.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations

__all__ = [
    "TestResult",
    "bootstrap_mean_interval",
    "fisher_combine",
    "hypergeometric_hit_probability",
    "mann_whitney_exact",
]


@dataclass(frozen=True, slots=True)
class TestResult:
    """A test statistic with its p-value and what it was testing."""

    name: str
    statistic: float
    p_value: float
    detail: str = ""

    def __str__(self) -> str:
        return f"{self.name}: statistic={self.statistic:.4g}, p={self.p_value:.4g}"


def hypergeometric_hit_probability(
    n_positions: int, n_known: int, top_k: int
) -> float:
    """P(at least one of `n_known` marked positions lands in the top `top_k`).

    Under the null hypothesis that the ranking carries no information, the top
    k is a uniform random subset of the N positions. The chance of it missing
    every marked position entirely is C(N-K, k) / C(N, k), so the probability
    of at least one hit is one minus that.

    This is the right null for "did the method find the known answer", and it is
    deliberately unflattering: a ligand where the known group is a large share
    of all positions gets little credit for hitting it.
    """
    if n_positions <= 0:
        raise ValueError("n_positions must be positive")
    if not 0 <= n_known <= n_positions:
        raise ValueError("n_known must be between 0 and n_positions")
    if not 0 <= top_k <= n_positions:
        raise ValueError("top_k must be between 0 and n_positions")
    if n_known == 0 or top_k == 0:
        return 0.0
    misses = n_positions - n_known
    if misses < top_k:
        return 1.0
    return 1.0 - math.comb(misses, top_k) / math.comb(n_positions, top_k)


def fisher_combine(p_values: Sequence[float]) -> TestResult:
    """Combine independent p-values with Fisher's method.

    The statistic is -2 * sum(ln p), which is chi-squared with 2n degrees of
    freedom under the null. The survival function is evaluated in closed form,
    which is exact for even degrees of freedom and so needs no special
    functions.
    """
    values = [float(p) for p in p_values]
    if not values:
        raise ValueError("at least one p-value is required")
    if any(not 0.0 < p <= 1.0 for p in values):
        raise ValueError("p-values must lie in (0, 1]")

    statistic = -2.0 * math.fsum(math.log(p) for p in values)
    degrees = 2 * len(values)
    # For even degrees of freedom, P(X > x) = exp(-x/2) * sum_{i<k} (x/2)^i / i!
    half = statistic / 2.0
    terms = degrees // 2
    tail = math.fsum(half**i / math.factorial(i) for i in range(terms))
    p_value = min(1.0, math.exp(-half) * tail)
    return TestResult(
        name="Fisher combined",
        statistic=statistic,
        p_value=p_value,
        detail=f"{len(values)} independent tests, {degrees} degrees of freedom",
    )


def mann_whitney_exact(
    first: Sequence[float], second: Sequence[float]
) -> TestResult:
    """Two-sided Mann-Whitney U, by exact enumeration.

    Every way of choosing which ranks belong to the smaller group is counted, so
    the p-value is exact for the sample sizes this experiment produces. Ties are
    handled by the mid-rank convention, which is standard and conservative.

    Note the floor on what this test can deliver: with six against four the
    smallest attainable two-sided p-value is 2 / C(10, 4) = 0.0095, so a result
    reported as "not significant" may simply be a sample too small to resolve,
    which is why the experiment leans on effect sizes and ranges as well.
    """
    sample_a = [float(value) for value in first]
    sample_b = [float(value) for value in second]
    if not sample_a or not sample_b:
        raise ValueError("both samples must be non-empty")

    n_a, n_b = len(sample_a), len(sample_b)
    combined = sample_a + sample_b
    order = sorted(range(len(combined)), key=lambda i: combined[i])

    # Mid-ranks, so tied values share the average of the ranks they span.
    ranks = [0.0] * len(combined)
    position = 0
    while position < len(order):
        stop = position
        while (
            stop + 1 < len(order)
            and combined[order[stop + 1]] == combined[order[position]]
        ):
            stop += 1
        shared = (position + stop) / 2.0 + 1.0
        for index in range(position, stop + 1):
            ranks[order[index]] = shared
        position = stop + 1

    rank_sum_a = math.fsum(ranks[:n_a])
    u_a = rank_sum_a - n_a * (n_a + 1) / 2.0
    u_b = n_a * n_b - u_a
    observed = min(u_a, u_b)

    # Exact null: enumerate every assignment of ranks to the first group.
    all_ranks = sorted(ranks)
    total = 0
    at_least_as_extreme = 0
    for picked in combinations(range(len(all_ranks)), n_a):
        total += 1
        candidate_sum = math.fsum(all_ranks[i] for i in picked)
        candidate_u = candidate_sum - n_a * (n_a + 1) / 2.0
        if min(candidate_u, n_a * n_b - candidate_u) <= observed + 1e-9:
            at_least_as_extreme += 1

    p_value = min(1.0, at_least_as_extreme / total)
    return TestResult(
        name="Mann-Whitney U (exact)",
        statistic=observed,
        p_value=p_value,
        detail=(
            f"n={n_a} vs {n_b}; smallest two-sided p attainable without ties "
            f"is {2 / math.comb(n_a + n_b, n_a):.4g}"
        ),
    )


def bootstrap_mean_interval(
    values: Sequence[float],
    *,
    confidence: float = 0.95,
    resamples: int = 10000,
    seed: int = 20261217,
) -> tuple[float, float, float]:
    """Mean and a percentile bootstrap interval, from a seeded generator.

    The seed is fixed and recorded so the interval is reproducible. With a
    handful of crystal structures the interval is wide, and reporting it wide
    is the honest option.
    """
    import numpy as np

    sample = np.asarray([float(value) for value in values], dtype=np.float64)
    finite = sample[np.isfinite(sample)]
    if finite.size == 0:
        return (float("nan"), float("nan"), float("nan"))
    if finite.size == 1:
        single = float(finite[0])
        return (single, single, single)

    generator = np.random.default_rng(seed)
    draws = generator.choice(finite, size=(resamples, finite.size), replace=True)
    means = draws.mean(axis=1)
    lower = float(np.percentile(means, 100.0 * (1.0 - confidence) / 2.0))
    upper = float(np.percentile(means, 100.0 * (1.0 + confidence) / 2.0))
    return (float(finite.mean()), lower, upper)


def fisher_exact_2x2(
    a: int, b: int, c: int, d: int, *, alternative: str = "greater"
) -> TestResult:
    """Fisher's exact test on a 2x2 table, computed exactly.

    The table is

        [[a, b],
         [c, d]]

    read as (marked, unmarked) x (selected, not selected). The one-sided
    "greater" tail is the probability of a table at least as enriched in the
    top-left cell, summed over the hypergeometric distribution with the margins
    held fixed.

    This is the test to use when several small experiments ask the same
    question: pooling the counts uses every observation, where combining a
    handful of per-experiment indicator outcomes throws most of the information
    away and cannot reach significance however clean the result is.
    """
    if min(a, b, c, d) < 0:
        raise ValueError("counts must not be negative")
    row_one, row_two = a + b, c + d
    column_one = a + c
    total = row_one + row_two
    if total == 0:
        raise ValueError("the table must contain at least one observation")

    def probability(value: int) -> float:
        return (
            math.comb(row_one, value)
            * math.comb(row_two, column_one - value)
            / math.comb(total, column_one)
        )

    low = max(0, column_one - row_two)
    high = min(row_one, column_one)

    if alternative == "greater":
        p_value = math.fsum(probability(v) for v in range(a, high + 1))
    elif alternative == "less":
        p_value = math.fsum(probability(v) for v in range(low, a + 1))
    elif alternative == "two-sided":
        observed = probability(a)
        p_value = math.fsum(
            probability(v)
            for v in range(low, high + 1)
            if probability(v) <= observed * (1.0 + 1e-9)
        )
    else:
        raise ValueError(f"unknown alternative {alternative!r}")

    odds = float("inf") if b * c == 0 else (a * d) / (b * c)
    return TestResult(
        name=f"Fisher exact ({alternative})",
        statistic=odds,
        p_value=min(1.0, p_value),
        detail=f"table [[{a}, {b}], [{c}, {d}]]; odds ratio {odds:.3g}",
    )


def best_rank_probability(n_positions: int, n_marked: int, best_rank: int) -> float:
    """P(the best-ranked marked position lands at rank `best_rank` or better).

    Uses the observed rank itself rather than a pass/fail indicator, so a method
    that ranks the known answer first is credited more than one that scrapes in
    at the threshold.
    """
    if best_rank < 1:
        raise ValueError("best_rank is 1-based")
    return hypergeometric_hit_probability(
        n_positions, n_marked, min(best_rank, n_positions)
    )
