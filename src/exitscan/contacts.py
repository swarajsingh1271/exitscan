"""Which residues each ligand atom touches.

This adds no new criterion to the ranking. It exists so that every number in
the final table can be read against the structure: an atom reported as buried
should have residues listed next to it, and an atom reported as exposed should
have few or none. When those two disagree, the chain selection or the ligand
choice is usually wrong, and this column is how that shows up.
"""

from __future__ import annotations

import logging
from collections import defaultdict

import numpy as np
import pandas as pd
from Bio.PDB.Atom import Atom
from Bio.PDB.Residue import Residue
from Bio.PDB.Structure import Structure

from .config import ContactParams
from .structure import (
    LigandSite,
    atom_coordinates,
    heavy_atoms,
    is_polymer,
    ligand_residue,
)

__all__ = ["compute_contacts"]

LOGGER = logging.getLogger(__name__)


def _residue_label(residue: Residue) -> str:
    chain = residue.get_parent()
    chain_id = chain.id if chain is not None else "?"
    insertion = str(residue.id[2]).strip()
    return f"{residue.get_resname().strip()} {chain_id}{residue.id[1]}{insertion}"


def compute_contacts(
    bound: Structure,
    site: LigandSite,
    params: ContactParams | None = None,
) -> pd.DataFrame:
    """Per ligand atom: its nearest residue, that distance, and its neighbours.

    Returns columns ``atom_name``, ``nearest_residue``, ``nearest_distance`` and
    ``contact_residues`` (a semicolon-separated list within the cutoff, ordered
    by distance so the closest is first).
    """
    settings = params or ContactParams()

    ligand = ligand_residue(bound, site)
    ligand_atoms = heavy_atoms(ligand)
    ligand_coords = atom_coordinates(ligand_atoms)

    # Iterating residues rather than atoms keeps each atom's residue in hand,
    # which is both the filter and the label, with no reverse lookup.
    protein_atoms: list[Atom] = []
    atom_labels: list[str] = []
    for residue in bound.get_residues():
        if not is_polymer(residue):
            continue
        label = _residue_label(residue)
        for atom in heavy_atoms(residue):
            protein_atoms.append(atom)
            atom_labels.append(label)

    if not protein_atoms or ligand_coords.size == 0:
        LOGGER.warning(
            "no polymer atoms in the bound system; contact columns will be empty"
        )
        return pd.DataFrame(
            {
                "atom_name": [atom.get_name().strip() for atom in ligand_atoms],
                "nearest_residue": "",
                "nearest_distance": np.nan,
                "contact_residues": "",
                "n_contact_residues": 0,
            }
        )

    protein_coords = atom_coordinates(protein_atoms)

    # One (ligand x protein) distance matrix. For a drug-sized ligand against a
    # single domain this is on the order of 10^5 entries, which numpy handles in
    # a few milliseconds and which keeps the code far simpler than a tree.
    deltas = ligand_coords[:, None, :] - protein_coords[None, :, :]
    distances = np.sqrt(np.einsum("ijk,ijk->ij", deltas, deltas))

    labels = np.array(atom_labels)

    nearest_index = np.argmin(distances, axis=1)
    nearest_distance = distances[np.arange(len(ligand_atoms)), nearest_index]

    within = distances <= settings.cutoff
    contact_lists: list[str] = []
    counts: list[int] = []
    for row in range(len(ligand_atoms)):
        hits = np.flatnonzero(within[row])
        if hits.size == 0:
            contact_lists.append("")
            counts.append(0)
            continue
        # Closest atom per residue decides that residue's rank.
        best: dict[str, float] = defaultdict(lambda: np.inf)
        for column in hits:
            label = labels[column]
            best[label] = min(best[label], float(distances[row, column]))
        ordered = sorted(best.items(), key=lambda item: item[1])
        contact_lists.append("; ".join(label for label, _ in ordered))
        counts.append(len(ordered))

    return pd.DataFrame(
        {
            "atom_name": [atom.get_name().strip() for atom in ligand_atoms],
            "nearest_residue": labels[nearest_index],
            "nearest_distance": nearest_distance,
            "contact_residues": contact_lists,
            "n_contact_residues": counts,
        }
    )
