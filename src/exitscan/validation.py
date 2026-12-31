"""Judging the method: validation against known answers, without fooling ourselves.

Everything here works on plain data (`Observation`), not on structure objects, so
each function can be checked against an answer worked out by hand.

Four things are guarded against, each of which was a real defect in an earlier
version of this analysis:

**Pseudoreplication.** Several copies of one ligand, or of one crystal, are not
independent evidence. Pooling every atom of every copy treats them as if they
were, and shrinks the p-value by orders of magnitude. Every enrichment is
therefore reported at three levels of independence, and the most conservative,
one copy per ligand, is the one that carries the conclusion.

**Atoms are not independent either.** The atoms of a published attachment group
are neighbours on one molecule, and their viability is correlated. A Fisher
exact test on atoms ignores that. The connected-group permutation test does not:
its null hypothesis is "a connected group of the same size, placed anywhere on
the same molecule", which keeps the spatial correlation and asks only whether the
published group is special.

**No baseline.** "The method finds the known attachment points" means little if
solvent exposure alone finds them just as well. The same tests are applied to an
exposure-only selection of the same size, so the method's advantage, if any, is
measured instead of assumed.

**Absence of difference is not equivalence.** A large p-value from a test of
"are these different" does not show two things are the same. The acceptance
criteria here are explicit thresholds, taken from the data of the controls, and a
copy either meets them or does not.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .statistics import fisher_exact_2x2, hypergeometric_hit_probability

__all__ = [
    "BASELINE_MATCHED",
    "BASELINE_TOP_K",
    "LEVELS",
    "SELECTIONS",
    "SELECTION_TOP_K",
    "SELECTION_VIABLE",
    "Criterion",
    "Observation",
    "PermutationResult",
    "collapse",
    "connected_components",
    "connected_group_permutation",
    "contingency",
    "derive_criteria",
    "enrichment_table",
    "evaluate_criteria",
    "joint_chance_of_passing",
    "rediscovery_table",
    "select",
]

SELECTION_VIABLE = "method: viable"
SELECTION_TOP_K = "method: top-k"
BASELINE_MATCHED = "exposure only: same count as viable"
BASELINE_TOP_K = "exposure only: top-k"
SELECTIONS = (SELECTION_VIABLE, SELECTION_TOP_K, BASELINE_MATCHED, BASELINE_TOP_K)

# Levels of independence, from least to most conservative.
LEVELS = ("copies", "entries", "ligands")

# The acceptance metrics. Both are properties of a whole molecule that do not
# scale with its size: a fraction, and a length expressed in linker atoms.
# Absolute counts are left out because a larger ligand has more positions to
# offer, and the best score and best exposure are bounded at 1 and reached by
# the best copy of every ligand, so they cannot separate anything at the top.
CRITERION_METRICS = (("viable_fraction", "higher"), ("min_escape_atoms", "lower"))


@dataclass(frozen=True, slots=True)
class Observation:
    """One control copy reduced to the facts the statistics need."""

    ligand: str
    entry: str
    chain: str
    # Substitutable atoms: the only positions a linker could replace.
    candidates: tuple[str, ...]
    # The published attachment group as connected pieces of the molecule.
    known_groups: tuple[frozenset[str], ...]
    # Candidates the method calls viable.
    viable: frozenset[str]
    # Candidates, best first.
    ranking: tuple[str, ...]
    exposure: Mapping[str, float]
    # The heavy-atom bond graph of the whole ligand.
    adjacency: Mapping[str, tuple[str, ...]]

    @property
    def known(self) -> frozenset[str]:
        return frozenset().union(*self.known_groups) if self.known_groups else frozenset()

    @property
    def known_candidates(self) -> frozenset[str]:
        return self.known & frozenset(self.candidates)


def connected_components(
    nodes: Iterable[str], adjacency: Mapping[str, Sequence[str]]
) -> tuple[frozenset[str], ...]:
    """The connected pieces of the subgraph induced by `nodes`, largest first."""
    remaining = set(nodes)
    pieces: list[frozenset[str]] = []
    while remaining:
        start = min(remaining)
        piece = {start}
        stack = [start]
        while stack:
            current = stack.pop()
            for neighbour in adjacency.get(current, ()):
                if neighbour in remaining and neighbour not in piece:
                    piece.add(neighbour)
                    stack.append(neighbour)
        remaining -= piece
        pieces.append(frozenset(piece))
    return tuple(sorted(pieces, key=lambda group: (-len(group), min(group))))


# ---------------------------------------------------------------------------
# what is selected
# ---------------------------------------------------------------------------


def select(observation: Observation, top_k: int) -> dict[str, frozenset[str]]:
    """The positions each selection rule picks out, for one copy.

    The exposure-only rules rank by exposed fraction alone, ties broken by atom
    name so the answer never depends on iteration order. The same-count rule
    picks exactly as many positions as the method called viable, so that the two
    are compared at equal selectivity and neither is rewarded for selecting more.
    """
    by_exposure = sorted(
        observation.candidates,
        key=lambda name: (-observation.exposure.get(name, 0.0), name),
    )
    return {
        SELECTION_VIABLE: observation.viable,
        SELECTION_TOP_K: frozenset(observation.ranking[:top_k]),
        BASELINE_MATCHED: frozenset(by_exposure[: len(observation.viable)]),
        BASELINE_TOP_K: frozenset(by_exposure[:top_k]),
    }


def collapse(observations: Sequence[Observation], level: str) -> list[Observation]:
    """Keep one copy per independent unit, the first in input order.

    "copies" keeps everything, "entries" one copy per (ligand, crystal), and
    "ligands" one per ligand. Which copy is kept is arbitrary but deterministic.
    """
    if level == "copies":
        return list(observations)
    if level == "entries":
        key = lambda o: (o.ligand, o.entry)  # noqa: E731
    elif level == "ligands":
        key = lambda o: o.ligand  # noqa: E731
    else:
        raise ValueError(f"level must be one of {LEVELS}, got {level!r}")
    seen: set[object] = set()
    kept: list[Observation] = []
    for observation in observations:
        identity = key(observation)
        if identity not in seen:
            seen.add(identity)
            kept.append(observation)
    return kept


def contingency(
    observations: Iterable[Observation], selection: str, top_k: int
) -> tuple[int, int, int, int]:
    """Pooled 2x2 counts: (known, other) by (selected, not selected).

    Only substitutable atoms are counted, because those are the only positions
    any rule is choosing between.
    """
    if selection not in SELECTIONS:
        raise ValueError(f"unknown selection {selection!r}")
    a = b = c = d = 0
    for observation in observations:
        candidates = frozenset(observation.candidates)
        known = observation.known & candidates
        chosen = select(observation, top_k)[selection] & candidates
        a += len(known & chosen)
        b += len(known - chosen)
        c += len(chosen - known)
        d += len(candidates - known - chosen)
    return a, b, c, d


def enrichment_table(observations: Sequence[Observation], top_k: int) -> pd.DataFrame:
    """Fisher exact enrichment of the published atoms, at every level of independence."""
    rows: list[dict[str, object]] = []
    for level in LEVELS:
        kept = collapse(observations, level)
        for selection in SELECTIONS:
            a, b, c, d = contingency(kept, selection, top_k)
            test = fisher_exact_2x2(a, b, c, d)
            rows.append(
                {
                    "level": level,
                    "n_units": len(kept),
                    "selection": selection,
                    "known_selected": a,
                    "known_total": a + b,
                    "n_selected": a + c,
                    "odds_ratio": test.statistic,
                    "p_value": test.p_value,
                }
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# the connected-group permutation test
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PermutationResult:
    """Outcome of the connected-group permutation test."""

    selection: str
    observed: int
    n_known: int
    null_mean: float
    null_sd: float
    p_value: float
    draws: int

    def __str__(self) -> str:
        return (
            f"{self.selection}: {self.observed} of {self.n_known} published atoms "
            f"selected (null mean {self.null_mean:.2f} +/- {self.null_sd:.2f}), "
            f"p = {self.p_value:.4g} from {self.draws} draws"
        )


def _random_connected_subset(
    adjacency: Mapping[str, Sequence[str]],
    nodes: Sequence[str],
    size: int,
    rng: np.random.Generator,
) -> frozenset[str]:
    """A random connected set of `size` atoms, grown outwards from a random start.

    The frontier holds one entry per bond to the chosen set, so an atom bonded to
    several chosen atoms is slightly more likely to be added, which favours the
    compact groups that real rings and substituents are. A start that cannot
    grow to `size` is discarded and redrawn.
    """
    for _ in range(1000):
        start = nodes[int(rng.integers(len(nodes)))]
        chosen = {start}
        frontier = list(adjacency.get(start, ()))
        while len(chosen) < size and frontier:
            picked = frontier.pop(int(rng.integers(len(frontier))))
            if picked in chosen:
                continue
            chosen.add(picked)
            frontier.extend(n for n in adjacency.get(picked, ()) if n not in chosen)
        if len(chosen) == size:
            return frozenset(chosen)
    raise ValueError(f"no connected group of {size} atoms exists in this molecule")


# One observation, ready for the permutation draws: the positions selected, the
# size of each published piece, the molecule's atoms, and its bond graph.
_Prepared = tuple[frozenset[str], tuple[int, ...], list[str], Mapping[str, Sequence[str]]]


def connected_group_permutation(
    observations: Sequence[Observation],
    selection: str,
    *,
    top_k: int,
    draws: int,
    seed: int,
) -> PermutationResult:
    """Is the published group selected more than a random group of its shape?

    For every observation, each published piece (a ring, say) is replaced by a
    random connected group of the same size drawn from the same molecule, and the
    number of selected atoms in the replacement groups is counted. The count is
    summed over the observations, which should already be one per independent
    unit. The p-value is the fraction of draws that match or beat the observed
    count, with the observed arrangement counted as one of the draws so that it
    can never be exactly zero.
    """
    if selection not in SELECTIONS:
        raise ValueError(f"unknown selection {selection!r}")
    if draws < 1:
        raise ValueError("draws must be at least 1")

    prepared: list[_Prepared] = []
    observed = 0
    n_known = 0
    for observation in observations:
        if not observation.known_groups:
            continue
        chosen = select(observation, top_k)[selection]
        sizes = tuple(len(group) for group in observation.known_groups)
        observed += len(observation.known & chosen)
        n_known += len(observation.known)
        prepared.append(
            (chosen, sizes, sorted(observation.adjacency), observation.adjacency)
        )
    if not prepared:
        raise ValueError("no observation carries a published attachment group")

    rng = np.random.default_rng(seed)
    null = np.zeros(draws, dtype=np.int64)
    for draw in range(draws):
        total = 0
        for chosen, sizes, nodes, adjacency in prepared:
            replacement: set[str] = set()
            for size in sizes:
                replacement |= _random_connected_subset(adjacency, nodes, size, rng)
            total += len(replacement & chosen)
        null[draw] = total

    at_least = int(np.count_nonzero(null >= observed))
    return PermutationResult(
        selection=selection,
        observed=observed,
        n_known=n_known,
        null_mean=float(null.mean()),
        null_sd=float(null.std(ddof=1)) if draws > 1 else 0.0,
        p_value=(1 + at_least) / (draws + 1),
        draws=draws,
    )


# ---------------------------------------------------------------------------
# the pre-specified pass/fail check, and how strong a test it is
# ---------------------------------------------------------------------------


def rediscovery_table(observations: Sequence[Observation], top_k: int) -> pd.DataFrame:
    """Did the method find a published atom in its top `top_k`, and viable?

    `p_chance` is how likely a ranking with no information would be to do the
    same, which is the number that says how much a pass is worth. With about 35
    candidates and about 6 marked it is around 0.4, so a pass is weak evidence.
    """
    rows: list[dict[str, object]] = []
    for observation in observations:
        candidates = frozenset(observation.candidates)
        known = observation.known & candidates
        top = frozenset(observation.ranking[:top_k])
        ranks = [
            rank
            for rank, name in enumerate(observation.ranking, start=1)
            if name in known
        ]
        n_known = len(known)
        rows.append(
            {
                "ligand": observation.ligand,
                "entry": observation.entry,
                "chain": observation.chain,
                "n_candidates": len(candidates),
                "n_known": n_known,
                "best_rank": float(min(ranks)) if ranks else float("nan"),
                "passed": bool(known & top & observation.viable),
                "p_chance": (
                    hypergeometric_hit_probability(
                        len(candidates), n_known, min(top_k, len(candidates))
                    )
                    if n_known and candidates
                    else float("nan")
                ),
            }
        )
    return pd.DataFrame(rows)


def joint_chance_of_passing(table: pd.DataFrame) -> float:
    """Chance that every independent entry passes by luck alone.

    The product of the per-entry chances, over one copy per (ligand, entry), since
    two copies in one crystal are not two independent tries. This is the honest
    strength of "every control passed".
    """
    if table.empty:
        return float("nan")
    independent = table.drop_duplicates(subset=["ligand", "entry"])
    return float(math.prod(independent["p_chance"].dropna().tolist()))


# ---------------------------------------------------------------------------
# acceptance criteria
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Criterion:
    """A threshold on one metric, with the two bars it can be held to.

    parity      the weakest verified positive control: meeting it means the copy
                is at least as good as the least favourable warhead known to
                work. This is a strict bar, because it asks to match the worst of
                the references, not the typical one.
    separation  the midpoint between that and the negative control: meeting it
                means the copy sits clearly on the working side of the gap
                between a ligand that works and one that cannot.
    """

    metric: str
    direction: str
    parity: float
    separation: float

    def meets_parity(self, value: float) -> bool:
        return self._meets(value, self.parity)

    def meets_separation(self, value: float) -> bool:
        return self._meets(value, self.separation)

    def _meets(self, value: float, bar: float) -> bool:
        if not np.isfinite(value):
            return False
        return value >= bar if self.direction == "higher" else value <= bar


def derive_criteria(summary: pd.DataFrame) -> list[Criterion]:
    """Thresholds taken from the controls in a per-copy summary table.

    The positive controls must be only those with a verified attachment
    position; the panel assigns that role accordingly. Nothing here is chosen by
    hand: the numbers are whatever the controls produced.
    """
    positives = summary[summary["role"] == "positive_control"]
    negatives = summary[summary["role"] == "negative_control"]
    if positives.empty or negatives.empty:
        raise ValueError(
            "criteria need at least one positive and one negative control"
        )
    criteria: list[Criterion] = []
    for metric, direction in CRITERION_METRICS:
        finite = positives[metric].replace([np.inf, -np.inf], np.nan).dropna()
        if finite.empty:
            raise ValueError(f"no positive control has a finite {metric}")
        if direction == "higher":
            parity = float(finite.min())
            negative = float(negatives[metric].max())
        else:
            parity = float(finite.max())
            negative = float(negatives[metric].min())
        criteria.append(
            Criterion(
                metric=metric,
                direction=direction,
                parity=parity,
                separation=(parity + negative) / 2.0,
            )
        )
    return criteria


def evaluate_criteria(frame: pd.DataFrame, criteria: Sequence[Criterion]) -> pd.DataFrame:
    """Per copy, which bars it clears. Adds `<metric>_parity`, `<metric>_separated`,
    and `all_parity` / `all_separated` over the criteria."""
    result = frame.copy()
    for criterion in criteria:
        values = result[criterion.metric].astype(float)
        result[f"{criterion.metric}_parity"] = [
            criterion.meets_parity(value) for value in values
        ]
        result[f"{criterion.metric}_separated"] = [
            criterion.meets_separation(value) for value in values
        ]
    result["all_parity"] = result[[f"{c.metric}_parity" for c in criteria]].all(axis=1)
    result["all_separated"] = result[
        [f"{c.metric}_separated" for c in criteria]
    ].all(axis=1)
    return result
