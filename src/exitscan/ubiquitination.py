"""Is there anything on the target for the ligase to actually tag?

A degrader has two structural requirements, not one. The first is an exit
vector, which the rest of this package measures. The second is that the target
present a lysine the E2 enzyme can reach once the ternary complex has formed,
because ubiquitin is transferred to a lysine side-chain amine and nowhere else.
A warhead with a perfect exit vector on a target with no accessible lysine in
the neighbourhood is still not a degrader.

This module measures the second requirement the same way as the first: from the
structure, with a stated threshold, reporting every residue rather than a
summary. For each lysine it gives the solvent accessible surface of its
terminal amine and the distance from that amine to the attachment point under
consideration. The distance matters because the E2 active site sits a bounded
distance from wherever the ligase is anchored, so a lysine on the far side of
the target is not a realistic acceptor even if it is fully exposed.

The thresholds here are not sharp physical limits and are not treated as such.
They are reporting bands, and the raw distances are in the output so anyone can
apply their own.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from Bio.PDB.NeighborSearch import NeighborSearch
from Bio.PDB.SASA import ShrakeRupley
from Bio.PDB.Structure import Structure

from .config import LysineParams, SasaParams
from .structure import LigandSite, heavy_atoms, is_polymer, ligand_residue

__all__ = ["LysineSurvey", "survey_lysines", "target_chain"]

LOGGER = logging.getLogger(__name__)

# The terminal amine of a lysine side chain: the atom ubiquitin is conjugated
# to. Reading accessibility at this atom rather than over the whole residue is
# the point, since a lysine can be anchored at its base and still present its
# tip.
ACCEPTOR_ATOM = "NZ"
ACCEPTOR_RESIDUE = "LYS"


def target_chain(bound: Structure, site: LigandSite, *, cutoff: float = 5.0) -> str:
    """The protein chain this ligand copy is actually bound to.

    The chain with the most protein atoms within `cutoff` of the ligand. Several
    chains are normally present in the bound system because neighbouring copies
    in the crystal touch the ligand too, but only one of them is the target the
    warhead engages. Counting lysines over all of them counts the same residues
    once per copy and inflates the answer, so the survey is restricted to this
    chain.
    """
    polymer_atoms = [
        atom
        for residue in bound.get_residues()
        if is_polymer(residue)
        for atom in residue.get_atoms()
    ]
    if not polymer_atoms:
        raise ValueError("the bound system contains no protein atoms")
    search = NeighborSearch(polymer_atoms)
    tally: dict[str, int] = {}
    for atom in heavy_atoms(ligand_residue(bound, site)):
        for neighbour in search.search(atom.coord, cutoff, level="A"):
            parent = neighbour.get_parent().get_parent()
            tally[parent.id] = tally.get(parent.id, 0) + 1
    if not tally:
        raise ValueError(f"no protein atom lies within {cutoff} A of the ligand")
    # Ties broken by chain id so the answer never depends on iteration order.
    return min(tally, key=lambda chain: (-tally[chain], chain))


@dataclass(slots=True)
class LysineSurvey:
    """Every lysine on the target, with accessibility and reach."""

    table: pd.DataFrame
    exposed_area_threshold: float

    @property
    def n_total(self) -> int:
        return len(self.table)

    @property
    def n_exposed(self) -> int:
        return int(self.table["is_exposed"].sum()) if self.n_total else 0

    def within(self, distance: float) -> int:
        """Exposed lysines whose amine is within `distance` of the exit point."""
        if not self.n_total or "distance_to_exit" not in self.table:
            return 0
        reachable = self.table["is_exposed"] & (
            self.table["distance_to_exit"] <= distance
        )
        return int(reachable.sum())

    def to_dict(self) -> dict[str, object]:
        return {
            "exposed_area_threshold": self.exposed_area_threshold,
            "n_lysines": self.n_total,
            "n_exposed": self.n_exposed,
            "n_exposed_within_15A": self.within(15.0),
            "n_exposed_within_25A": self.within(25.0),
            "nearest_exposed_distance": (
                float(
                    self.table.loc[self.table["is_exposed"], "distance_to_exit"].min()
                )
                if self.n_exposed
                else None
            ),
        }


def survey_lysines(
    bound: Structure,
    *,
    target: str | None = None,
    exit_point: np.ndarray | None = None,
    sasa: SasaParams | None = None,
    params: LysineParams | None = None,
) -> LysineSurvey:
    """Accessibility of every lysine amine, and its distance from the exit point.

    The surface area is computed on the complex as it stands, with every chain
    present and the ligand included, because a lysine the warhead itself covers
    is not available either and a neighbouring copy can shield one. Only the
    lysines of chain `target` are then reported; `None` reports every chain,
    which is right for a structure with a single protein chain.
    """
    settings = sasa or SasaParams()
    exposed_area = (params or LysineParams()).exposed_area
    ShrakeRupley(
        probe_radius=settings.probe_radius, n_points=settings.n_points
    ).compute(bound, level="A")

    rows: list[dict[str, object]] = []
    for residue in bound.get_residues():
        if not is_polymer(residue):
            continue
        if residue.get_resname().strip().upper() != ACCEPTOR_RESIDUE:
            continue
        parent = residue.get_parent()
        if target is not None and (parent is None or parent.id != target):
            continue
        if ACCEPTOR_ATOM not in residue:
            # A lysine whose side chain was not resolved. Recorded rather than
            # skipped: an unmodelled side chain usually means a mobile, and so
            # probably accessible, one, and dropping it would bias the count
            # downwards.
            rows.append(
                {
                    "residue": f"{residue.get_resname().strip()}"
                    f"{residue.id[1]}{str(residue.id[2]).strip()}",
                    "chain": residue.get_parent().id
                    if residue.get_parent() is not None
                    else "?",
                    "seq_id": int(residue.id[1]),
                    "nz_sasa": np.nan,
                    "is_exposed": False,
                    "side_chain_modelled": False,
                    "distance_to_exit": np.nan,
                }
            )
            continue

        amine = residue[ACCEPTOR_ATOM]
        area = float(amine.sasa)
        distance = (
            float(np.linalg.norm(np.asarray(amine.coord, dtype=np.float64) - exit_point))
            if exit_point is not None
            else np.nan
        )
        rows.append(
            {
                "residue": f"{residue.get_resname().strip()}"
                f"{residue.id[1]}{str(residue.id[2]).strip()}",
                "chain": residue.get_parent().id
                if residue.get_parent() is not None
                else "?",
                "seq_id": int(residue.id[1]),
                "nz_sasa": area,
                "is_exposed": area >= exposed_area,
                "side_chain_modelled": True,
                "distance_to_exit": distance,
            }
        )

    table = pd.DataFrame(rows)
    if not table.empty:
        table = table.sort_values("distance_to_exit", na_position="last").reset_index(
            drop=True
        )

    survey = LysineSurvey(table=table, exposed_area_threshold=exposed_area)
    LOGGER.info(
        "target carries %d lysine(s), %d of them exposed above %.0f A^2; "
        "%d exposed within 15 A of the exit point",
        survey.n_total,
        survey.n_exposed,
        exposed_area,
        survey.within(15.0),
    )
    return survey
