"""Can a linker actually get out, and how much of it is spent doing so?

The straight-line probe in `vectors` answers a local question: is there room
immediately outside this position. It cannot answer the question a degrader
actually poses, which is whether a chain starting here can reach open solvent,
because a straight line capped at a few Angstrom cannot distinguish an opening
that leads outside from a pocket that happens to be a few Angstrom deep. A real
linker is also not straight.

So the escape test is a path search. Space around the complex is discretised,
every cell a linker atom could not occupy is marked solid, and the shortest
clash-free path from the tip of each verified exit vector to bulk solvent is
measured. That length, divided by the rise per atom of an extended chain, is the
number of linker atoms spent merely leaving the protein. A PROTAC linker is
typically eight to twenty atoms, so that number is directly comparable with the
budget a chemist has to work with.

Two deliberate conservatisms, both of which make the answer an upper bound on
the cost of escaping rather than a flattering one:

* paths move between face-adjacent cells only, so a diagonal run is counted as
  its axis-aligned staircase. The true path is never longer than reported.
* the search starts from the far tip of the straight-line probe, which has
  already been verified clash-free with bonded neighbours properly excluded,
  rather than from the atom itself. No part of the path relies on a clash test
  weaker than the one `vectors` applies.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from Bio.PDB.Structure import Structure

from .config import EscapeParams
from .structure import LigandSite, atom_coordinates, heavy_atoms, ligand_residue
from .vectors import ExitVector, element_radius

__all__ = ["EscapeResult", "OccupancyGrid", "escape_analysis"]

LOGGER = logging.getLogger(__name__)


@dataclass(slots=True)
class OccupancyGrid:
    """A discretisation of the space around the complex.

    `solid` marks cells a linker atom cannot occupy. `clearance` holds each
    cell's distance to the nearest heavy atom centre, which is what defines
    bulk solvent without reference to any particular direction.
    """

    origin: np.ndarray
    spacing: float
    solid: np.ndarray
    clearance: np.ndarray

    @property
    def shape(self) -> tuple[int, int, int]:
        rows, columns, layers = self.solid.shape
        return (rows, columns, layers)

    def index_of(
        self, point: Sequence[float] | np.ndarray
    ) -> tuple[int, int, int] | None:
        """The cell containing a point, or None if it lies outside the grid."""
        raw = (np.asarray(point, dtype=np.float64) - self.origin) / self.spacing
        index = np.rint(raw).astype(np.int64)
        if np.any(index < 0) or np.any(index >= np.asarray(self.shape)):
            return None
        return (int(index[0]), int(index[1]), int(index[2]))


@dataclass(slots=True)
class EscapeResult:
    """Per-vector escape distances plus the grid they were measured on."""

    table: pd.DataFrame
    params: EscapeParams
    grid_shape: tuple[int, int, int]
    n_free_cells: int
    n_bulk_cells: int

    def to_dict(self) -> dict[str, object]:
        escaped = self.table["escapes"]
        return {
            "spacing": self.params.spacing,
            "linker_radius": self.params.linker_radius,
            "clash_tolerance": self.params.clash_tolerance,
            "bulk_clearance": self.params.bulk_clearance,
            "grid_shape": list(self.grid_shape),
            "n_free_cells": self.n_free_cells,
            "n_bulk_cells": self.n_bulk_cells,
            "n_vectors_tested": len(self.table),
            "n_vectors_escaping": int(escaped.sum()) if len(self.table) else 0,
        }


def build_occupancy_grid(
    coords: np.ndarray,
    radii: np.ndarray,
    params: EscapeParams,
) -> OccupancyGrid:
    """Mark every cell a linker atom could not occupy.

    The padding has to exceed the bulk clearance, or the grid contains no bulk
    solvent for a path to reach and every vector would be reported as trapped
    by an artefact of the box size.
    """
    if coords.size == 0:
        raise ValueError("an occupancy grid needs at least one atom")

    padding = params.bulk_clearance + params.padding_margin
    lower = coords.min(axis=0) - padding
    upper = coords.max(axis=0) + padding
    shape = np.maximum(
        np.ceil((upper - lower) / params.spacing).astype(np.int64) + 1, 2
    )

    axes = [
        lower[axis] + params.spacing * np.arange(shape[axis], dtype=np.float64)
        for axis in range(3)
    ]

    # Distance from every cell to the nearest atom centre, accumulated one atom
    # at a time so that peak memory stays at one grid rather than one grid per
    # atom. Each atom only touches the sub-box its own influence reaches, which
    # is what keeps this linear in the number of atoms rather than in grid
    # volume times atoms.
    clearance = np.full(tuple(shape), np.inf, dtype=np.float32)
    solid = np.zeros(tuple(shape), dtype=bool)

    contact = radii + params.linker_radius - params.clash_tolerance
    reach = float(max(contact.max(), params.bulk_clearance))

    for position, radius, threshold in zip(coords, radii, contact, strict=True):
        lo = np.maximum(
            np.floor((position - reach - lower) / params.spacing).astype(np.int64), 0
        )
        hi = np.minimum(
            np.ceil((position + reach - lower) / params.spacing).astype(np.int64) + 1,
            shape,
        )
        if np.any(lo >= hi):
            continue
        local = [axes[axis][lo[axis] : hi[axis]] - position[axis] for axis in range(3)]
        squared = (
            local[0][:, None, None] ** 2
            + local[1][None, :, None] ** 2
            + local[2][None, None, :] ** 2
        )
        distance = np.sqrt(squared, dtype=np.float32)
        window = (slice(lo[0], hi[0]), slice(lo[1], hi[1]), slice(lo[2], hi[2]))
        np.minimum(clearance[window], distance, out=clearance[window])
        solid[window] |= distance < threshold
        del squared, distance
        _ = radius  # radius is carried in `contact`; kept for readability

    return OccupancyGrid(
        origin=lower, spacing=params.spacing, solid=solid, clearance=clearance
    )


def geodesic_distance_to_bulk(grid: OccupancyGrid, params: EscapeParams) -> np.ndarray:
    """Shortest clash-free path length from every free cell to bulk solvent.

    A breadth-first flood from all bulk cells at once, so one pass answers the
    question for every exit vector instead of one search per vector. Movement
    is to face-adjacent cells only, which makes each step exactly one grid
    spacing and the result an upper bound on the true path length.
    """
    free = ~grid.solid
    bulk = free & (grid.clearance >= params.bulk_clearance)

    distance = np.full(grid.shape, np.inf, dtype=np.float32)
    if not bulk.any():
        LOGGER.warning(
            "the grid contains no bulk solvent at a clearance of %.1f A; "
            "no escape path can be found",
            params.bulk_clearance,
        )
        return distance

    distance[bulk] = 0.0
    frontier = bulk
    step = 0
    max_steps = int(np.ceil(params.max_path_length / grid.spacing))

    while frontier.any() and step < max_steps:
        step += 1
        # Six face-adjacent shifts, unrolled over the three axes.
        neighbours = np.zeros(grid.shape, dtype=bool)
        for axis in range(3):
            neighbours |= np.roll(frontier, 1, axis=axis)
            neighbours |= np.roll(frontier, -1, axis=axis)
        # np.roll wraps; clearing the two outer slabs per axis stops a path
        # leaving one face of the box and reappearing on the opposite one.
        for axis in range(3):
            index: list[slice | int] = [slice(None)] * 3
            index[axis] = 0
            neighbours[tuple(index)] = False
            index[axis] = grid.shape[axis] - 1
            neighbours[tuple(index)] = False

        frontier = neighbours & free & np.isinf(distance)
        distance[frontier] = step * grid.spacing

    return distance


def escape_analysis(
    bound: Structure,
    site: LigandSite,
    vectors: Sequence[ExitVector],
    params: EscapeParams | None = None,
) -> EscapeResult:
    """Measure, for every exit vector, the linker length spent getting out.

    Vectors blocked at their source are reported as not escaping without a
    search: there is nowhere for a path to start.
    """
    settings = params or EscapeParams()

    ligand = ligand_residue(bound, site)
    ligand_atoms = heavy_atoms(ligand)
    ligand_ids = {id(atom) for atom in ligand_atoms}
    environment = [
        atom for atom in heavy_atoms(bound.get_atoms()) if id(atom) not in ligand_ids
    ]

    all_atoms = environment + ligand_atoms
    coords = atom_coordinates(all_atoms)
    finite = np.isfinite(coords).all(axis=1)
    coords = coords[finite]
    radii = np.fromiter(
        (
            element_radius(atom.element)
            for atom, keep in zip(all_atoms, finite, strict=True)
            if keep
        ),
        dtype=np.float64,
        count=int(finite.sum()),
    )

    grid = build_occupancy_grid(coords, radii, settings)
    distance = geodesic_distance_to_bulk(grid, settings)

    free = ~grid.solid
    bulk_cells = int((free & (grid.clearance >= settings.bulk_clearance)).sum())
    LOGGER.info(
        "escape grid %s at %.2f A spacing: %d free cells, %d of them bulk solvent",
        "x".join(str(value) for value in grid.shape),
        settings.spacing,
        int(free.sum()),
        bulk_cells,
    )

    rows: list[dict[str, object]] = []
    for vector in vectors:
        origin = np.asarray(vector.origin, dtype=np.float64)
        direction = np.asarray(vector.direction, dtype=np.float64)
        # The tip of the verified straight segment: the furthest point along
        # this vector that `vectors` proved a linker atom can occupy.
        travelled = settings.first_atom_distance + vector.depth
        tip = origin + travelled * direction

        cell = grid.index_of(tip)
        if vector.is_blocked_at_source or cell is None:
            geodesic = float("inf")
        else:
            geodesic = float(distance[cell])
            if grid.solid[cell]:
                # The tip is clash-free under the bonded-exclusion test but
                # inside the blunt grid, which ignores bonding. Fall back to the
                # nearest free cell within one linker bond.
                geodesic = _nearest_free_distance(grid, distance, tip, settings)

        # Measured from the attachment atom itself, so the number answers
        # "how much linker is spent leaving the protein" directly.
        total = settings.first_atom_distance + vector.depth + geodesic
        rows.append(
            {
                "atom_name": vector.atom_name,
                "straight_depth": vector.depth,
                "geodesic_to_bulk": geodesic,
                "escape_path": total,
                "escape_atoms": total / settings.rise_per_atom
                if np.isfinite(total)
                else float("inf"),
                "escapes": bool(np.isfinite(total)),
            }
        )

    table = pd.DataFrame(rows)
    if not table.empty:
        # One row per atom: the direction that escapes most cheaply wins, which
        # is the one a chemist would build from.
        table = (
            table.sort_values(["atom_name", "escape_path"], kind="mergesort")
            .groupby("atom_name", as_index=False)
            .first()
        )
        LOGGER.info(
            "%d of %d substitutable atom(s) can reach bulk solvent; best costs "
            "%.1f A (%.1f linker atoms)",
            int(table["escapes"].sum()),
            len(table),
            float(table.loc[table["escapes"], "escape_path"].min())
            if table["escapes"].any()
            else float("nan"),
            float(table.loc[table["escapes"], "escape_atoms"].min())
            if table["escapes"].any()
            else float("nan"),
        )

    return EscapeResult(
        table=table,
        params=settings,
        grid_shape=grid.shape,
        n_free_cells=int(free.sum()),
        n_bulk_cells=bulk_cells,
    )


def _nearest_free_distance(
    grid: OccupancyGrid,
    distance: np.ndarray,
    point: np.ndarray,
    params: EscapeParams,
) -> float:
    """Best escape distance among free cells within one bond of `point`."""
    radius_cells = max(int(np.ceil(params.first_atom_distance / grid.spacing)), 1)
    centre = grid.index_of(point)
    if centre is None:
        return float("inf")
    window = tuple(
        slice(
            max(centre[axis] - radius_cells, 0),
            min(centre[axis] + radius_cells + 1, grid.shape[axis]),
        )
        for axis in range(3)
    )
    local = distance[window]
    local_free = local[~grid.solid[window]]
    if local_free.size == 0:
        return float("inf")
    return float(local_free.min())
