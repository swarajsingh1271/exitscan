"""Cutting the ligand into chemically meaningful pieces, automatically.

Per-atom numbers are precise and hard to act on: a medicinal chemist replaces a
group, not an atom. The grouping used here is the one the molecule's own graph
dictates:

1. find the smallest set of smallest rings;
2. merge any two rings that share at least one atom, which collapses fused
   systems and spiro centres into single units;
3. give every acyclic atom to whichever ring system it is fewest bonds from.

No group is named or defined by hand, so the same code gives the same answer
for a ligand nobody has looked at yet. A molecule with no rings at all falls
back to its connected components, so the acyclic case is handled rather than
crashing.

Each fragment is then labelled from what it is made of - ring sizes, how many
of its ring atoms are aromatic, which heteroatoms it contains - so the output
is readable without anyone having to map index numbers back to chemistry.
"""

from __future__ import annotations

import logging
from collections import Counter, deque
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from rdkit import Chem

from .chemistry import LigandGraph

__all__ = ["Fragment", "FragmentSet", "assign_fragments"]

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class Fragment:
    """One group of atoms, with a label derived from its own composition."""

    index: int
    label: str
    core_indices: tuple[int, ...]
    atom_indices: tuple[int, ...]
    ring_sizes: tuple[int, ...]
    n_aromatic_core_atoms: int
    heteroatoms: tuple[str, ...]

    @property
    def n_atoms(self) -> int:
        return len(self.atom_indices)

    @property
    def is_ring_system(self) -> bool:
        return bool(self.ring_sizes)

    def to_dict(self, names: Sequence[str]) -> dict[str, object]:
        return {
            "index": self.index,
            "label": self.label,
            "n_atoms": self.n_atoms,
            "ring_sizes": list(self.ring_sizes),
            "n_aromatic_core_atoms": self.n_aromatic_core_atoms,
            "heteroatoms": list(self.heteroatoms),
            "core_atoms": [names[i] for i in self.core_indices],
            "atoms": [names[i] for i in self.atom_indices],
        }


@dataclass(slots=True)
class FragmentSet:
    """Every fragment of one ligand, plus the atom-to-fragment mapping."""

    fragments: tuple[Fragment, ...]
    assignment: Mapping[int, int]
    ties: tuple[tuple[int, tuple[int, ...]], ...]

    def __len__(self) -> int:
        return len(self.fragments)

    def __iter__(self) -> Iterator[Fragment]:
        return iter(self.fragments)

    def label_of(self, atom_index: int) -> str:
        return self.fragments[self.assignment[atom_index]].label

    def to_dict(self, names: Sequence[str]) -> dict[str, object]:
        return {
            "n_fragments": len(self.fragments),
            "fragments": [fragment.to_dict(names) for fragment in self.fragments],
            "ties": [
                {"atom": names[atom], "between": [i for i in options]}
                for atom, options in self.ties
            ],
        }


def _merge_overlapping(rings: Sequence[frozenset[int]]) -> list[set[int]]:
    """Union-find over rings that share atoms, in near-linear time.

    The straightforward version of this is a nested loop over ring pairs that
    restarts whenever two merge. Union-find does it in one pass, which matters
    for ligands with many fused rings and costs nothing for small ones.
    """
    parent: dict[int, int] = {}

    def find(item: int) -> int:
        root = item
        while parent[root] != root:
            root = parent[root]
        while parent[item] != root:  # path compression
            parent[item], item = root, parent[item]
        return root

    def union(a: int, b: int) -> None:
        root_a, root_b = find(a), find(b)
        if root_a != root_b:
            parent[root_b] = root_a

    first_ring_of_atom: dict[int, int] = {}
    for ring_number, ring in enumerate(rings):
        parent.setdefault(ring_number, ring_number)
        for atom in ring:
            if atom in first_ring_of_atom:
                union(first_ring_of_atom[atom], ring_number)
            else:
                first_ring_of_atom[atom] = ring_number

    grouped: dict[int, set[int]] = {}
    for ring_number, ring in enumerate(rings):
        grouped.setdefault(find(ring_number), set()).update(ring)
    return list(grouped.values())


def _connected_components(mol: Chem.Mol) -> list[set[int]]:
    """Atom sets of each disconnected piece, for ligands with no rings."""
    remaining = set(range(mol.GetNumAtoms()))
    components: list[set[int]] = []
    while remaining:
        start = min(remaining)
        queue = deque([start])
        component: set[int] = set()
        while queue:
            current = queue.popleft()
            if current in component:
                continue
            component.add(current)
            for neighbour in mol.GetAtomWithIdx(current).GetNeighbors():
                index = neighbour.GetIdx()
                if index not in component:
                    queue.append(index)
        remaining -= component
        components.append(component)
    return components


def _label_fragment(
    mol: Chem.Mol,
    core: Sequence[int],
    ring_sizes: Sequence[int],
    n_aromatic: int,
    heteroatoms: Sequence[str],
) -> str:
    """A short, human-readable description built only from graph facts."""
    if not ring_sizes:
        return f"acyclic chain ({len(core)} atoms)"

    sizes = "+".join(str(size) for size in sorted(ring_sizes, reverse=True))
    shape = f"{sizes}-ring" if len(ring_sizes) == 1 else f"fused {sizes}-ring system"

    if n_aromatic == len(core):
        aromatic = "aromatic"
    elif n_aromatic:
        aromatic = "part-aromatic"
    else:
        aromatic = "saturated"

    if heteroatoms:
        hetero = " with " + "".join(
            f"{element}{count if count > 1 else ''}"
            for element, count in Counter(heteroatoms).most_common()
        )
    else:
        hetero = " carbocyclic" if ring_sizes else ""

    return f"{aromatic} {shape}{hetero}"


def assign_fragments(graph: LigandGraph) -> FragmentSet:
    """Group a ligand's heavy atoms into ring systems and their substituents."""
    mol = graph.mol
    n_atoms = mol.GetNumAtoms()

    rings = [frozenset(ring) for ring in Chem.GetSymmSSSR(mol)]
    if rings:
        cores = _merge_overlapping(rings)
    else:
        LOGGER.info(
            "%s has no rings; falling back to connected components as fragments",
            graph.definition.code,
        )
        cores = _connected_components(mol)

    # A deterministic order: by lowest atom index, so two runs on the same
    # molecule always number the fragments the same way.
    cores.sort(key=min)

    # One all-pairs topological distance matrix replaces a shortest-path call
    # per (atom, core atom) pair. RDKit computes it once in C and caches it.
    distances = np.asarray(Chem.GetDistanceMatrix(mol), dtype=np.float64)
    core_masks = np.zeros((len(cores), n_atoms), dtype=bool)
    for number, core in enumerate(cores):
        core_masks[number, sorted(core)] = True

    # distance_to_core[c, a] = fewest bonds from atom a to any atom of core c.
    distance_to_core = np.array(
        [np.min(distances[:, mask], axis=1) for mask in core_masks],
        dtype=np.float64,
    )

    core_of_atom = np.full(n_atoms, -1, dtype=np.int64)
    for number, core in enumerate(cores):
        core_of_atom[sorted(core)] = number

    assignment: dict[int, int] = {}
    ties: list[tuple[int, tuple[int, ...]]] = []
    for atom_index in range(n_atoms):
        if core_of_atom[atom_index] >= 0:
            assignment[atom_index] = int(core_of_atom[atom_index])
            continue
        column = distance_to_core[:, atom_index]
        best = float(np.min(column))
        if not np.isfinite(best):
            # Disconnected from every ring system: its own component is the
            # fragment it belongs to, which only happens for broken definitions.
            assignment[atom_index] = int(np.argmin(column))
            continue
        winners = np.flatnonzero(column == best)
        assignment[atom_index] = int(winners[0])
        if winners.size > 1:
            ties.append((atom_index, tuple(int(w) for w in winners)))

    members: list[list[int]] = [[] for _ in cores]
    for atom_index, fragment_number in assignment.items():
        members[fragment_number].append(atom_index)

    fragments: list[Fragment] = []
    for number, core in enumerate(cores):
        core_sorted = tuple(sorted(core))
        ring_sizes = tuple(
            sorted((len(ring) for ring in rings if ring & core), reverse=True)
        )
        n_aromatic = sum(
            1 for index in core_sorted if mol.GetAtomWithIdx(index).GetIsAromatic()
        )
        heteroatoms = tuple(
            sorted(
                mol.GetAtomWithIdx(index).GetSymbol()
                for index in core_sorted
                if mol.GetAtomWithIdx(index).GetSymbol() != "C"
            )
        )
        fragments.append(
            Fragment(
                index=number,
                label=_label_fragment(
                    mol, core_sorted, ring_sizes, n_aromatic, heteroatoms
                ),
                core_indices=core_sorted,
                atom_indices=tuple(sorted(members[number])),
                ring_sizes=ring_sizes,
                n_aromatic_core_atoms=n_aromatic,
                heteroatoms=heteroatoms,
            )
        )

    if ties:
        LOGGER.info(
            "%d acyclic atom(s) are equally close to more than one fragment and "
            "were given to the lowest-numbered one: %s",
            len(ties),
            ", ".join(graph.name(atom) for atom, _ in ties),
        )

    LOGGER.info(
        "%s split into %d fragment(s): %s",
        graph.definition.code,
        len(fragments),
        "; ".join(f"F{f.index + 1} {f.label} ({f.n_atoms} atoms)" for f in fragments),
    )
    return FragmentSet(
        fragments=tuple(fragments), assignment=assignment, ties=tuple(ties)
    )


def summarise_fragments(
    fragment_set: FragmentSet, atom_table: pd.DataFrame, graph: LigandGraph
) -> pd.DataFrame:
    """Aggregate a per-atom table up to one row per fragment.

    Surface areas are summed, because area is additive; fractions are then
    recomputed from the summed areas rather than averaged over atoms, since the
    mean of per-atom fractions weights a buried methyl the same as an exposed
    ring face.
    """
    fragment_of_name = {
        graph.name(index): fragment_set.fragments[number].index
        for index, number in fragment_set.assignment.items()
    }
    labels = {fragment.index: fragment.label for fragment in fragment_set}

    table = atom_table.copy()
    table["fragment"] = table["atom_name"].map(fragment_of_name)
    known = table.dropna(subset=["fragment"]).astype({"fragment": int})

    grouped = known.groupby("fragment", sort=True)
    summary = grouped.agg(
        n_atoms=("atom_name", "size"),
        sasa_free=("sasa_free", "sum"),
        sasa_bound=("sasa_bound", "sum"),
    )
    summary["sasa_buried"] = summary["sasa_free"] - summary["sasa_bound"]
    with np.errstate(divide="ignore", invalid="ignore"):
        summary["exposed_fraction"] = np.where(
            summary["sasa_free"] > 0.0,
            summary["sasa_bound"] / summary["sasa_free"].where(
                summary["sasa_free"] > 0.0, 1.0
            ),
            np.nan,
        )
    summary["buried_fraction"] = 1.0 - summary["exposed_fraction"]

    if "exit_score" in known.columns:
        summary["best_exit_score"] = grouped["exit_score"].max()
        best_atom = known.loc[grouped["exit_score"].idxmax().dropna().astype(int)]
        summary["best_exit_atom"] = best_atom.set_index("fragment")["atom_name"]

    summary.insert(0, "label", summary.index.map(labels))
    summary.index = summary.index.map(lambda number: f"F{number + 1}")
    summary.index.name = "fragment"
    return summary.reset_index()
