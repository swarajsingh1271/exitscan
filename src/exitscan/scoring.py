"""Combining the evidence into one ranking.

Three measurements are made independently and none of them is sufficient alone:

    exposure  surface still reachable by water in the complex (from SASA)
    depth     straight-line room for a linker (from the probe walk)
    openness  width of the escape route (from the cone sample)

All three are already on [0, 1] by construction, so no fitting or rescaling is
involved: the score is a weighted mean, and the weights are an explicit input
rather than a tuned constant. A position that any one of the three rules out
scores poorly no matter how good the others are, which is the behaviour wanted
- a wide open face that water cannot reach is inside a cavity, and a fully
exposed atom with a wall 1 A away is still a dead end.

Positions with no hydrogen are not candidates at all: there is nothing there to
replace. They stay in the table, with a score of NaN and a stated reason, so
the output accounts for every atom of the ligand rather than quietly dropping
most of it.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from .chemistry import LigandGraph
from .config import ScoreWeights
from .escape import EscapeResult
from .fragments import FragmentSet
from .sasa import SasaResult
from .vectors import VectorScan

__all__ = ["NOT_SUBSTITUTABLE", "build_atom_table", "rank_exit_positions"]

LOGGER = logging.getLogger(__name__)

NOT_SUBSTITUTABLE = "no hydrogen to replace"
_NO_COORDINATES = "not modelled in the structure"
_UNSANITIZED = "hydrogen positions unavailable"


def build_atom_table(
    graph: LigandGraph,
    sasa: SasaResult,
    scan: VectorScan,
    fragment_set: FragmentSet,
    contacts: pd.DataFrame,
    weights: ScoreWeights | None = None,
    *,
    escape: EscapeResult | None = None,
) -> pd.DataFrame:
    """One row per heavy atom, carrying every measurement and the score.

    The join is on atom name throughout, which is the only identifier the
    co-ordinate file and the chemical definition agree on. Atoms present in one
    source and not the other are kept with NaN in the missing columns, never
    dropped, so the row count always equals the ligand's heavy-atom count.
    """
    scoring = weights or ScoreWeights()

    graph_rows = pd.DataFrame(
        {
            "atom_name": list(graph.names),
            "atom_index": range(graph.n_heavy_atoms),
            "element": [
                atom.GetSymbol() for atom in graph.mol.GetAtoms()
            ],
            "n_hydrogens": [
                atom.GetTotalNumHs() if graph.sanitized else 0
                for atom in graph.mol.GetAtoms()
            ],
            "in_ring": [atom.IsInRing() for atom in graph.mol.GetAtoms()],
            "aromatic": [atom.GetIsAromatic() for atom in graph.mol.GetAtoms()],
            "has_coordinates": graph.has_coords,
        }
    )
    graph_rows["fragment"] = [
        f"F{fragment_set.assignment[index] + 1}"
        for index in graph_rows["atom_index"]
    ]
    graph_rows["fragment_label"] = [
        fragment_set.label_of(index) for index in graph_rows["atom_index"]
    ]

    table = graph_rows.merge(
        sasa.table.drop(columns=["element"]), on="atom_name", how="left"
    )
    table = table.merge(
        scan.table.drop(columns=["element"]), on="atom_name", how="left"
    )
    table = table.merge(contacts, on="atom_name", how="left")
    if escape is not None and not escape.table.empty:
        table = table.merge(escape.table, on="atom_name", how="left")
    else:
        for column, default in (
            ("straight_depth", np.nan),
            ("geodesic_to_bulk", np.nan),
            ("escape_path", np.nan),
            ("escape_atoms", np.nan),
            ("escapes", False),
        ):
            table[column] = default
    table["escapes"] = table["escapes"].fillna(False).astype(bool)

    table["n_vectors"] = table["n_vectors"].fillna(0).astype(int)
    table["n_vectors_clear"] = table["n_vectors_clear"].fillna(0).astype(int)

    # Why a row cannot be a candidate, stated once, in one column.
    reason = pd.Series("", index=table.index, dtype=object)
    if not graph.sanitized:
        reason[:] = _UNSANITIZED
    reason = reason.mask(~table["has_coordinates"], _NO_COORDINATES)
    reason = reason.mask(
        reason.eq("") & (table["n_vectors"] == 0), NOT_SUBSTITUTABLE
    )
    table["excluded_because"] = reason
    table["is_candidate"] = reason.eq("")

    exposure = table["exposed_fraction"].to_numpy(dtype=np.float64, na_value=np.nan)
    depth = table["depth_fraction"].to_numpy(dtype=np.float64, na_value=np.nan)
    openness = table["openness"].to_numpy(dtype=np.float64, na_value=np.nan)

    components = np.vstack([exposure, depth, openness])
    weight_vector = np.array(
        [scoring.exposure, scoring.depth, scoring.openness], dtype=np.float64
    )
    # A component that is undefined for an atom (a self-buried atom has no
    # exposure) must not drag the score to NaN, so the mean is taken over the
    # components that exist and the weights are renormalised per atom.
    valid = np.isfinite(components)
    effective = np.where(valid, weight_vector[:, None], 0.0)
    total_weight = effective.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        score = np.where(
            total_weight > 0.0,
            np.nansum(np.where(valid, components, 0.0) * effective, axis=0)
            / np.where(total_weight > 0.0, total_weight, 1.0),
            np.nan,
        )

    table["exit_score"] = np.where(table["is_candidate"], score, np.nan)
    # Reaching bulk solvent is a gate, not a score component: a position a
    # linker cannot leave the protein from is not a worse candidate, it is not
    # a candidate. Keeping it separate also keeps the score comparable with
    # runs made before the path search existed.
    table["is_viable"] = table["is_candidate"] & table["escapes"]
    table["score_components_used"] = valid.sum(axis=0)

    ordered_columns = [
        "atom_name",
        "element",
        "fragment",
        "fragment_label",
        "in_ring",
        "aromatic",
        "n_hydrogens",
        "is_candidate",
        "excluded_because",
        "exit_score",
        "is_viable",
        "escapes",
        "escape_path",
        "escape_atoms",
        "exposed_fraction",
        "buried_fraction",
        "depth",
        "depth_fraction",
        "openness",
        "n_vectors",
        "n_vectors_clear",
        "sasa_free",
        "sasa_bound",
        "sasa_buried",
        "nearest_residue",
        "nearest_distance",
        "n_contact_residues",
        "blocked_by",
        "contact_residues",
        "direction_x",
        "direction_y",
        "direction_z",
        "self_buried",
        "has_coordinates",
        "score_components_used",
        "atom_index",
    ]
    present = [column for column in ordered_columns if column in table.columns]
    return table[present]


def rank_exit_positions(
    atom_table: pd.DataFrame, *, top: int | None = None, min_depth: float = 0.0
) -> pd.DataFrame:
    """Candidate positions, best first.

    Sorted by score, then by depth, then by name. The last key is there only to
    make ties deterministic: two chemically equivalent positions (the two
    methyls of a gem-dimethyl, say) can score identically to the last decimal,
    and a stable order keeps the output diffable between runs.
    """
    if atom_table.empty:
        return atom_table.copy()

    candidates = atom_table[atom_table["is_candidate"]].copy()
    if min_depth > 0.0:
        before = len(candidates)
        candidates = candidates[candidates["depth"] >= min_depth]
        LOGGER.info(
            "%d of %d candidate position(s) have at least %.2f A of clash-free "
            "depth",
            len(candidates),
            before,
            min_depth,
        )

    ranked = candidates.sort_values(
        by=["exit_score", "depth", "atom_name"],
        ascending=[False, False, True],
        kind="mergesort",
        ignore_index=True,
    )
    ranked.insert(0, "rank", np.arange(1, len(ranked) + 1))
    return ranked.head(top) if top else ranked
