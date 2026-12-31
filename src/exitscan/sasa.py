"""Per-atom solvent accessible surface area, free and bound.

The measurement is Shrake-Rupley: roll a water-sized sphere over the van der
Waals surface and count how much of each atom's sphere it can touch. Run it
once on the ligand alone and once on the ligand inside the protein, and the
difference per atom is the surface the protein covers.

Two details decide whether the numbers mean anything:

* the ligand must not move between the two runs, which is guaranteed by
  building both systems from the same co-ordinates;
* atoms must be matched between the two runs by name, not by order, because
  nothing guarantees the two structures iterate their atoms the same way.

An atom whose free area is zero is buried inside the ligand itself. Its buried
fraction is undefined rather than 0% or 100%, and is reported as such.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from Bio.PDB.SASA import ShrakeRupley
from Bio.PDB.Structure import Structure

from .config import SasaParams
from .structure import (
    LigandSite,
    heavy_atoms,
    ligand_residue,
    unsupported_elements,
)

__all__ = ["SasaError", "SasaResult", "compute_ligand_sasa"]

LOGGER = logging.getLogger(__name__)

class SasaError(RuntimeError):
    """Raised when the surface calculation cannot be carried out."""


@dataclass(slots=True)
class SasaResult:
    """Per-atom areas plus the whole-ligand totals derived from them."""

    table: pd.DataFrame
    params: SasaParams
    free_total: float
    bound_total: float

    @property
    def buried_total(self) -> float:
        return self.free_total - self.bound_total

    @property
    def buried_fraction(self) -> float:
        if self.free_total <= 0.0:
            return float("nan")
        return self.buried_total / self.free_total

    def to_dict(self) -> dict[str, object]:
        return {
            "probe_radius": self.params.probe_radius,
            "n_points": self.params.n_points,
            "free_total_A2": round(self.free_total, 2),
            "bound_total_A2": round(self.bound_total, 2),
            "buried_total_A2": round(self.buried_total, 2),
            "buried_fraction": round(self.buried_fraction, 4),
            "n_atoms": len(self.table),
        }


def _assert_sasa_ready(structure: Structure, label: str) -> None:
    unsupported = unsupported_elements(structure)
    if unsupported:
        raise SasaError(
            f"the {label} system contains element(s) with no Shrake-Rupley "
            f"radius: {', '.join(sorted(unsupported))}. Remove or substitute "
            "them before running the surface calculation."
        )


def _areas_by_name(
    structure: Structure,
    site: LigandSite,
    calculator: ShrakeRupley,
    label: str,
) -> dict[str, float]:
    """Run the calculation on one system and read the ligand's atoms back out.

    `compute` writes a `.sasa` attribute on to every atom of the structure it
    is given, so it has to be run on the whole system and the ligand's atoms
    picked out afterwards; computing it on the ligand in isolation while it is
    part of a complex would silently give the free value.
    """
    _assert_sasa_ready(structure, label)
    calculator.compute(structure, level="A")
    residue = ligand_residue(structure, site)
    areas: dict[str, float] = {}
    for atom in heavy_atoms(residue):
        name = atom.get_name().strip()
        if name in areas:
            raise SasaError(
                f"atom name {name!r} occurs twice in {site.label}; per-atom "
                "areas cannot be matched between the two systems"
            )
        # ShrakeRupley.compute attaches .sasa to each atom at run time.
        areas[name] = float(atom.sasa)  # type: ignore[attr-defined]
    if not areas:
        raise SasaError(f"{site.label} has no heavy atoms in the {label} system")
    return areas


def compute_ligand_sasa(
    bound: Structure,
    free: Structure,
    site: LigandSite,
    params: SasaParams | None = None,
) -> SasaResult:
    """Surface area of every heavy ligand atom, alone and in the complex.

    Returns a table with one row per heavy atom and the columns

        atom_name, element, sasa_free, sasa_bound, sasa_buried,
        exposed_fraction, buried_fraction, self_buried

    where the fractions are NaN for an atom that has no exposed surface even in
    isolation, and `self_buried` flags exactly those atoms.
    """
    settings = params or SasaParams()
    calculator = ShrakeRupley(
        probe_radius=settings.probe_radius, n_points=settings.n_points
    )

    LOGGER.info(
        "computing SASA with probe radius %.2f A and %d sphere points",
        settings.probe_radius,
        settings.n_points,
    )
    free_areas = _areas_by_name(free, site, calculator, "free")
    bound_areas = _areas_by_name(bound, site, calculator, "bound")

    only_free = sorted(set(free_areas) - set(bound_areas))
    only_bound = sorted(set(bound_areas) - set(free_areas))
    if only_free or only_bound:
        raise SasaError(
            "the free and bound ligands do not contain the same atoms "
            f"(free only: {only_free}; bound only: {only_bound})"
        )

    elements = {
        atom.get_name().strip(): atom.element.strip().upper()
        for atom in heavy_atoms(ligand_residue(bound, site))
    }

    names = list(free_areas)
    free_values = np.fromiter(
        (free_areas[name] for name in names), dtype=np.float64, count=len(names)
    )
    bound_values = np.fromiter(
        (bound_areas[name] for name in names), dtype=np.float64, count=len(names)
    )

    # A bound area above its free area is physically impossible; adding atoms
    # can only occlude surface. Small positive differences are quantisation of
    # the sphere sampling, so they are clamped and counted rather than hidden.
    overshoot = bound_values - free_values
    n_overshoot = int(np.count_nonzero(overshoot > 1e-9))
    if n_overshoot:
        worst = float(np.max(overshoot))
        LOGGER.debug(
            "%d atom(s) gained up to %.3f A^2 on binding, which is sphere "
            "sampling noise; clamped to the free value",
            n_overshoot,
            worst,
        )
        bound_values = np.minimum(bound_values, free_values)

    self_buried = free_values < settings.min_free_area
    with np.errstate(divide="ignore", invalid="ignore"):
        exposed_fraction = np.where(
            self_buried, np.nan, bound_values / np.where(self_buried, 1.0, free_values)
        )

    table = pd.DataFrame(
        {
            "atom_name": names,
            "element": [elements.get(name, "") for name in names],
            "sasa_free": free_values,
            "sasa_bound": bound_values,
            "sasa_buried": free_values - bound_values,
            "exposed_fraction": exposed_fraction,
            "buried_fraction": 1.0 - exposed_fraction,
            "self_buried": self_buried,
        }
    )

    if self_buried.any():
        LOGGER.info(
            "%d atom(s) have no solvent accessible surface even in isolation "
            "and have no defined exposure: %s",
            int(self_buried.sum()),
            " ".join(table.loc[self_buried, "atom_name"]),
        )

    result = SasaResult(
        table=table,
        params=settings,
        free_total=float(free_values.sum()),
        bound_total=float(bound_values.sum()),
    )
    LOGGER.info(
        "ligand surface: %.1f A^2 free, %.1f A^2 bound, %.1f%% buried by the "
        "protein",
        result.free_total,
        result.bound_total,
        100.0 * result.buried_fraction,
    )
    return result
