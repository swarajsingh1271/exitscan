"""Does a linker actually fit here?

Exposure says a position is on the outside of the complex. It does not say
there is room to build from it: an atom can sit in a shallow dimple, show a
little surface to water, and still have a wall of protein 2 A further out.
Surface area cannot tell the two apart, because area is a property of the
surface and a linker is an object with length.

So each substitutable position is tested directly. A hydrogen on the bound
ligand marks a position a linker could replace, and the direction from its
parent atom to that hydrogen is the direction the linker would leave in. Along
that direction a sphere the size of a carbon atom is walked outwards until it
touches something, and two numbers come back:

    depth     - how far it got, in Angstrom, before the first clash;
    openness  - what fraction of directions in a cone about that axis are
                clear at a fixed distance, which distinguishes a narrow
                tunnel from an open face.

Both are purely geometric, both come from the crystal co-ordinates with nothing
moved, and both are reported alongside the identity of whatever blocked the
path, so a short depth can always be traced back to the residue responsible.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from Bio.PDB.Atom import Atom
from Bio.PDB.SASA import ATOMIC_RADII
from Bio.PDB.Structure import Structure
from rdkit import Chem

from .chemistry import LigandGraph
from .config import ProbeParams
from .structure import LigandSite, atom_coordinates, heavy_atoms, ligand_residue

__all__ = [
    "ExitVector",
    "VectorScan",
    "cone_directions",
    "element_radius",
    "march_positions",
    "scan_exit_vectors",
]

LOGGER = logging.getLogger(__name__)

# Radius used for any element with no tabulated value. Deliberately on the
# large side: an unknown atom should block a path rather than wave it through.
_FALLBACK_RADIUS = 1.80



def element_radius(element: str) -> float:
    """Van der Waals radius in Angstrom, with a cautious default for the unknown.

    The one place in the package that turns an element symbol into a radius, so
    the straight-line probe and the escape search can never disagree about how
    big an atom is.
    """
    return ATOMIC_RADII.get(element.strip().upper(), _FALLBACK_RADIUS)


@dataclass(frozen=True, slots=True)
class ExitVector:
    """One candidate direction out of the pocket from one ligand atom."""

    atom_index: int
    atom_name: str
    element: str
    origin: tuple[float, float, float]
    direction: tuple[float, float, float]
    depth: float
    openness: float
    blocked_by: str
    blocked_distance: float

    @property
    def is_blocked_at_source(self) -> bool:
        """True when even the first linker atom cannot be placed."""
        return self.depth <= 0.0


@dataclass(slots=True)
class VectorScan:
    """Every exit vector found, per vector and collapsed per atom."""

    vectors: tuple[ExitVector, ...]
    params: ProbeParams
    table: pd.DataFrame
    n_environment_atoms: int
    hydrogens_available: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "n_vectors": len(self.vectors),
            "n_substitutable_atoms": int(self.table.shape[0]),
            "n_environment_atoms": self.n_environment_atoms,
            "hydrogens_available": self.hydrogens_available,
            "max_length": self.params.max_length,
            "first_atom_distance": self.params.first_atom_distance,
            "probe_radius": self.params.probe_radius,
            "clash_tolerance": self.params.clash_tolerance,
            "cone_half_angle_deg": self.params.cone_half_angle_deg,
            "cone_directions": self.params.cone_directions,
            "cone_test_length": self.params.cone_test_length,
        }


def march_positions(params: ProbeParams) -> np.ndarray:
    """Distances from the parent atom at which the probe is tested.

    One definition, used both to walk the vector and to normalise the depth,
    so a fully clear vector scores exactly 1.0 rather than 1.0 minus a rounding
    step. The half-step added to the stop value keeps the final point in the
    grid when max_length lands exactly on a multiple of step, which floating
    point otherwise decides either way.
    """
    return np.arange(
        params.first_atom_distance,
        params.max_length + 0.5 * params.step,
        params.step,
        dtype=np.float64,
    )


def cone_directions(axis: np.ndarray, half_angle_deg: float, count: int) -> np.ndarray:
    """`count` unit vectors spread evenly over a cone about `axis`.

    Even coverage of a spherical cap needs the polar angle to be spaced in
    cos(theta), not in theta, or the samples bunch up at the tip. The azimuth
    uses the golden angle, which gives a deterministic, well-spread spiral with
    no random number generator and therefore no seed to record.
    """
    if count < 1:
        raise ValueError("count must be at least 1")

    axis = np.asarray(axis, dtype=np.float64)
    norm = np.linalg.norm(axis)
    if norm == 0.0:
        raise ValueError("axis must not be the zero vector")
    axis = axis / norm

    # An orthonormal frame around the axis, built from whichever cardinal
    # direction is least aligned with it, so the cross product never vanishes.
    helper = np.zeros(3)
    helper[int(np.argmin(np.abs(axis)))] = 1.0
    first = np.cross(axis, helper)
    first /= np.linalg.norm(first)
    second = np.cross(axis, first)

    cos_max = float(np.cos(np.radians(half_angle_deg)))
    # Midpoint sampling in cos(theta): k = 0 gives the axis itself only when
    # count == 1, otherwise the samples tile the cap without duplicating its tip.
    k = np.arange(count, dtype=np.float64)
    cos_theta = 1.0 - (k + 0.5) / count * (1.0 - cos_max)
    sin_theta = np.sqrt(np.clip(1.0 - cos_theta**2, 0.0, 1.0))
    golden_angle = np.pi * (3.0 - np.sqrt(5.0))
    phi = k * golden_angle

    return (
        cos_theta[:, None] * axis
        + (sin_theta * np.cos(phi))[:, None] * first
        + (sin_theta * np.sin(phi))[:, None] * second
    )


def _environment(
    bound: Structure,
    site: LigandSite,
    ligand_coords: np.ndarray,
    *,
    reach: float,
) -> tuple[np.ndarray, np.ndarray, list[Atom]]:
    """Protein heavy atoms close enough to matter, with their radii.

    Everything further than `reach` from every ligand atom cannot be touched by
    a probe that starts on the ligand and travels at most `max_length`, so it
    is dropped once instead of being tested thousands of times. For a typical
    entry this takes a few thousand atoms down to a few hundred.
    """
    ligand_residue_obj = ligand_residue(bound, site)
    ligand_atom_ids = {id(atom) for atom in ligand_residue_obj}

    candidates = [
        atom
        for atom in heavy_atoms(bound.get_atoms())
        if id(atom) not in ligand_atom_ids
    ]
    if not candidates:
        return (
            np.empty((0, 3), dtype=np.float64),
            np.empty(0, dtype=np.float64),
            [],
        )

    coords = atom_coordinates(candidates)
    finite_ligand = ligand_coords[np.isfinite(ligand_coords).all(axis=1)]
    if finite_ligand.size == 0:
        raise ValueError("the ligand has no modelled co-ordinates")

    # Nearest-ligand-atom distance for every candidate, in one pass.
    deltas = coords[:, None, :] - finite_ligand[None, :, :]
    nearest = np.sqrt(np.einsum("ijk,ijk->ij", deltas, deltas).min(axis=1))
    keep = nearest <= reach

    kept = [atom for atom, flag in zip(candidates, keep, strict=True) if flag]
    radii = np.fromiter(
        (element_radius(atom.element) for atom in kept), dtype=np.float64, count=len(kept)
    )
    LOGGER.debug(
        "environment reduced from %d to %d heavy atoms within %.1f A",
        len(candidates),
        len(kept),
        reach,
    )
    return coords[keep], radii, kept


def _describe(atom: Atom) -> str:
    """A residue-level label such as ``ARG A146:CZ`` for a blocking atom."""
    residue = atom.get_parent()
    if residue is None:  # pragma: no cover - parsed atoms always have a parent
        return atom.get_name().strip()
    chain = residue.get_parent()
    chain_id = chain.id if chain is not None else "?"
    insertion = str(residue.id[2]).strip()
    return (
        f"{residue.get_resname().strip()} {chain_id}{residue.id[1]}{insertion}"
        f":{atom.get_name().strip()}"
    )


def _first_contact(
    points: np.ndarray,
    env_coords: np.ndarray,
    thresholds: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Per point: whether it clashes, and which environment atom is nearest.

    `thresholds` is the per-environment-atom centre-to-centre distance at which
    the probe is considered to clash, so the comparison is done on squared
    distances and never takes a square root.
    """
    if env_coords.size == 0:
        return (
            np.zeros(len(points), dtype=bool),
            np.full(len(points), -1, dtype=np.int64),
        )
    deltas = points[:, None, :] - env_coords[None, :, :]
    squared = np.einsum("ijk,ijk->ij", deltas, deltas)
    violation = squared - (thresholds**2)[None, :]
    worst = np.argmin(violation, axis=1)
    clashing = violation[np.arange(len(points)), worst] < 0.0
    return clashing, worst


def scan_exit_vectors(
    graph: LigandGraph,
    bound: Structure,
    site: LigandSite,
    params: ProbeParams | None = None,
) -> VectorScan:
    """Measure every substitutable position's room to grow a linker."""
    settings = params or ProbeParams()

    if not graph.sanitized:
        LOGGER.warning(
            "%s could not be fully sanitised, so hydrogen positions are not "
            "available and no exit vector can be measured",
            graph.definition.code,
        )

    mol_h = graph.mol_with_hs
    heavy_count = graph.n_heavy_atoms
    conformer = mol_h.GetConformer()
    positions = np.asarray(conformer.GetPositions(), dtype=np.float64)

    ligand_coords = positions[:heavy_count]
    reach = settings.max_length + settings.probe_radius + settings.environment_margin
    env_coords, env_radii, env_atoms = _environment(
        bound, site, ligand_coords, reach=reach
    )
    env_thresholds = env_radii + settings.probe_radius - settings.clash_tolerance

    # Topological distances are used to exclude an atom's own neighbourhood from
    # the clash test; computed once for the heavy-atom graph.
    topology = np.asarray(Chem.GetDistanceMatrix(graph.mol), dtype=np.float64)
    ligand_radii = np.fromiter(
        (element_radius(atom.GetSymbol()) for atom in graph.mol.GetAtoms()),
        dtype=np.float64,
        count=heavy_count,
    )
    ligand_thresholds = ligand_radii + settings.probe_radius - settings.clash_tolerance

    march = march_positions(settings)
    cone_distance = max(settings.cone_test_length, settings.first_atom_distance)

    vectors: list[ExitVector] = []
    for hydrogen in mol_h.GetAtoms():
        if hydrogen.GetAtomicNum() != 1:
            continue
        neighbours = hydrogen.GetNeighbors()
        if len(neighbours) != 1:
            continue  # a bridging hydrogen is not a substitution point
        parent = neighbours[0]
        parent_index = parent.GetIdx()
        if parent_index >= heavy_count:
            continue
        if not graph.has_coords[parent_index]:
            continue

        origin = positions[parent_index]
        direction = positions[hydrogen.GetIdx()] - origin
        norm = float(np.linalg.norm(direction))
        if not np.isfinite(norm) or norm < 1e-6:
            LOGGER.debug(
                "skipping %s: its hydrogen has no usable position",
                graph.name(parent_index),
            )
            continue
        direction = direction / norm

        # Ligand atoms a real substituent would be bonded or geminal to are not
        # obstacles (within `bonded_exclusion_depth` bonds); everything else on
        # the ligand is.
        far_enough = topology[parent_index] > settings.bonded_exclusion_depth
        self_mask = far_enough & graph.has_coords
        self_coords = ligand_coords[self_mask]
        self_thresholds = ligand_thresholds[self_mask]

        march_points = origin + march[:, None] * direction
        env_clash, env_which = _first_contact(march_points, env_coords, env_thresholds)
        self_clash, _ = _first_contact(march_points, self_coords, self_thresholds)
        clashing = env_clash | self_clash

        blocked_at = int(np.argmax(clashing)) if clashing.any() else len(march)
        if blocked_at == 0:
            depth = 0.0
        else:
            depth = float(march[blocked_at - 1] - settings.first_atom_distance)

        if blocked_at < len(march) and env_clash[blocked_at]:
            blocker = _describe(env_atoms[int(env_which[blocked_at])])
        elif blocked_at < len(march):
            blocker = f"ligand:{graph.definition.code}"
        else:
            blocker = ""
        blocked_distance = (
            float(march[blocked_at]) if blocked_at < len(march) else float("inf")
        )

        cone = cone_directions(
            direction, settings.cone_half_angle_deg, settings.cone_directions
        )
        cone_points = origin + cone_distance * cone
        cone_env_clash, _ = _first_contact(cone_points, env_coords, env_thresholds)
        cone_self_clash, _ = _first_contact(cone_points, self_coords, self_thresholds)
        openness = float(np.mean(~(cone_env_clash | cone_self_clash)))

        vectors.append(
            ExitVector(
                atom_index=parent_index,
                atom_name=graph.name(parent_index),
                element=parent.GetSymbol(),
                origin=(float(origin[0]), float(origin[1]), float(origin[2])),
                direction=(
                    float(direction[0]),
                    float(direction[1]),
                    float(direction[2]),
                ),
                depth=depth,
                openness=openness,
                blocked_by=blocker,
                blocked_distance=blocked_distance,
            )
        )

    table = _collapse_per_atom(vectors, settings)
    LOGGER.info(
        "scanned %d exit vector(s) on %d substitutable atom(s) against %d "
        "environment atoms",
        len(vectors),
        len(table),
        len(env_atoms),
    )
    return VectorScan(
        vectors=tuple(vectors),
        params=settings,
        table=table,
        n_environment_atoms=len(env_atoms),
        hydrogens_available=graph.sanitized,
    )


def _collapse_per_atom(
    vectors: Sequence[ExitVector], params: ProbeParams
) -> pd.DataFrame:
    """One row per substitutable atom, keeping its best direction.

    A methyl group has three hydrogens pointing three different ways and a
    linker only needs one of them, so the atom is represented by whichever of
    its vectors travels furthest. The count of directions tried is kept, since
    an atom with one viable direction out of three is a tighter proposition
    than one with three out of three.
    """
    columns = [
        "atom_name",
        "element",
        "n_vectors",
        "n_vectors_clear",
        "depth",
        "openness",
        "depth_fraction",
        "blocked_by",
        "direction_x",
        "direction_y",
        "direction_z",
    ]
    if not vectors:
        return pd.DataFrame(columns=columns)

    march = march_positions(params)
    span = max(float(march[-1] - params.first_atom_distance), 1e-9)
    rows: dict[str, dict[str, Any]] = {}
    for vector in vectors:
        current = rows.get(vector.atom_name)
        if current is None:
            current = {
                "atom_name": vector.atom_name,
                "element": vector.element,
                "n_vectors": 0,
                "n_vectors_clear": 0,
                "depth": -1.0,
                "openness": 0.0,
                "blocked_by": "",
                "direction_x": 0.0,
                "direction_y": 0.0,
                "direction_z": 0.0,
            }
            rows[vector.atom_name] = current
        current["n_vectors"] += 1
        if not vector.is_blocked_at_source:
            current["n_vectors_clear"] += 1
        if vector.depth > current["depth"]:
            current.update(
                depth=vector.depth,
                openness=vector.openness,
                blocked_by=vector.blocked_by,
                direction_x=vector.direction[0],
                direction_y=vector.direction[1],
                direction_z=vector.direction[2],
            )

    table = pd.DataFrame(list(rows.values()))
    table["depth_fraction"] = (table["depth"] / span).clip(0.0, 1.0)
    return table[columns].sort_values("atom_name", ignore_index=True)
