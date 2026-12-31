"""Reading a co-ordinate file and cutting it into the two systems we measure.

The whole analysis rests on comparing one thing in two states:

    bound - the ligand with the protein around it
    free  - the same ligand, same co-ordinates, with nothing around it

Both are built here from the same parsed model, so the only difference between
them is the presence of the protein. No co-ordinate is ever moved, and the
ligand is never re-posed, which is what makes the difference in surface area
attributable to the protein and to nothing else.

Nothing in this module knows what a particular entry contains. Which component
is the ligand, which chains are included and what counts as solvent are all
decided from the file itself and reported, never assumed.
"""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from Bio.PDB import MMCIFParser, NeighborSearch
from Bio.PDB.Atom import Atom
from Bio.PDB.Chain import Chain
from Bio.PDB.Model import Model
from Bio.PDB.Residue import Residue
from Bio.PDB.SASA import ATOMIC_RADII
from Bio.PDB.Structure import Structure

from .config import NoiseParams

__all__ = [
    "LigandSite",
    "StructureError",
    "SystemPair",
    "atom_coordinates",
    "build_systems",
    "find_ligand_sites",
    "heavy_atoms",
    "ligand_residue",
    "load_model",
    "perturb_environment",
    "select_site",
]

LOGGER = logging.getLogger(__name__)

# The PDB's reserved component codes for ordered solvent. This is a property of
# the file format, not a chemical judgement, which is why it is allowed to be a
# literal here while nothing else is.
SOLVENT_CODES = frozenset({"HOH", "DOD", "WAT"})

# A residue whose hetero flag is a single space is part of a polymer chain.
_POLYMER_HETFLAG = " "


class StructureError(RuntimeError):
    """Raised when the file does not contain what the run asked for."""


@dataclass(frozen=True, slots=True)
class LigandSite:
    """One copy of one non-solvent component, located exactly.

    `residue_id` is Biopython's full residue identifier, which carries the
    hetero flag and the insertion code as well as the sequence number. Keeping
    the whole tuple means a site stays unambiguous in entries where two
    components share a sequence number.
    """

    chain_id: str
    residue_id: tuple[str, int, str]
    resname: str
    n_atoms: int
    n_heavy_atoms: int
    elements: tuple[str, ...]

    @property
    def seq_id(self) -> int:
        return self.residue_id[1]

    @property
    def label(self) -> str:
        insertion = self.residue_id[2].strip()
        return f"{self.resname} {self.chain_id}{self.seq_id}{insertion}"

    def to_dict(self) -> dict[str, object]:
        return {
            "chain_id": self.chain_id,
            "residue_id": list(self.residue_id),
            "resname": self.resname,
            "n_atoms": self.n_atoms,
            "n_heavy_atoms": self.n_heavy_atoms,
            "label": self.label,
        }


@dataclass(slots=True)
class SystemPair:
    """The bound and free systems, with a record of how they were built."""

    bound: Structure
    free: Structure
    site: LigandSite
    chains_included: tuple[str, ...]
    polymer_residues: int
    removed_solvent: int
    removed_components: tuple[str, ...] = field(default_factory=tuple)
    partial_occupancy_atoms: int = 0

    def to_dict(self) -> dict[str, object]:
        return {
            "site": self.site.to_dict(),
            "chains_included": list(self.chains_included),
            "polymer_residues": self.polymer_residues,
            "removed_solvent": self.removed_solvent,
            "removed_components": list(self.removed_components),
            "partial_occupancy_atoms": self.partial_occupancy_atoms,
        }


# ---------------------------------------------------------------------------
# reading
# ---------------------------------------------------------------------------


def load_model(path: Path | str, entry_id: str, *, model_index: int = 0) -> Model:
    """Parse an mmCIF file and return one model from it.

    X-ray entries carry a single model; NMR ensembles carry many, and picking
    one silently would hide that choice, so the index is explicit and the count
    is logged.
    """
    parser = MMCIFParser(QUIET=True)
    structure = parser.get_structure(entry_id, str(path))
    models = list(structure)
    if not models:
        raise StructureError(f"{path} contains no models")
    if model_index >= len(models):
        raise StructureError(
            f"{path} contains {len(models)} model(s); model_index "
            f"{model_index} is out of range"
        )
    if len(models) > 1:
        LOGGER.info(
            "%s contains %d models; analysing model index %d",
            entry_id,
            len(models),
            model_index,
        )
    return models[model_index]


def is_solvent(residue: Residue) -> bool:
    return residue.get_resname().strip().upper() in SOLVENT_CODES


def is_polymer(residue: Residue) -> bool:
    return residue.id[0] == _POLYMER_HETFLAG


def heavy_atoms(atoms: Iterable[Atom]) -> list[Atom]:
    """Atoms that are not hydrogen.

    Hydrogens are dropped everywhere in this pipeline. Most X-ray entries do
    not refine them, so including them where they happen to exist would make
    two structures incomparable for a reason that has nothing to do with the
    binding site.
    """
    return [atom for atom in atoms if atom.element.strip().upper() not in ("H", "D")]


def atom_coordinates(atoms: Sequence[Atom]) -> np.ndarray:
    """An (n, 3) float64 array of co-ordinates, in input order."""
    if not atoms:
        return np.empty((0, 3), dtype=np.float64)
    return np.asarray([atom.coord for atom in atoms], dtype=np.float64)


# ---------------------------------------------------------------------------
# finding the ligand
# ---------------------------------------------------------------------------


def find_ligand_sites(model: Model) -> list[LigandSite]:
    """Every non-polymer, non-solvent component in the model.

    Returned largest first, by heavy-atom count, because that ordering is what
    makes "the biggest thing bound to this protein" a usable default.
    """
    sites: list[LigandSite] = []
    for chain in model:
        for residue in chain:
            if is_polymer(residue) or is_solvent(residue):
                continue
            atoms = list(residue)
            heavy = heavy_atoms(atoms)
            sites.append(
                LigandSite(
                    chain_id=chain.id,
                    residue_id=tuple(residue.id),
                    resname=residue.get_resname().strip().upper(),
                    n_atoms=len(atoms),
                    n_heavy_atoms=len(heavy),
                    elements=tuple(
                        sorted({atom.element.strip().upper() for atom in heavy})
                    ),
                )
            )
    sites.sort(key=lambda site: (-site.n_heavy_atoms, site.chain_id, site.seq_id))
    return sites


def select_site(
    sites: Sequence[LigandSite],
    *,
    ligand_code: str | None = None,
    chain_id: str | None = None,
) -> LigandSite:
    """Pick the one site to analyse, or explain precisely why it cannot.

    With no ligand code the largest component wins, which for a drug-bound
    entry is the drug and for an apo entry is an ion or a buffer molecule. That
    failure mode is loud rather than silent: the caller logs the full candidate
    list either way.
    """
    if not sites:
        raise StructureError(
            "the model contains no non-solvent heteroatom components, so there "
            "is no ligand to analyse"
        )

    candidates = list(sites)
    if ligand_code is not None:
        wanted = ligand_code.strip().upper()
        candidates = [site for site in candidates if site.resname == wanted]
        if not candidates:
            available = ", ".join(sorted({site.resname for site in sites}))
            raise StructureError(
                f"component {wanted} is not in this model. Components present: "
                f"{available}"
            )
    if chain_id is not None:
        wanted_chain = chain_id.strip()
        narrowed = [site for site in candidates if site.chain_id == wanted_chain]
        if not narrowed:
            available = ", ".join(sorted({site.chain_id for site in candidates}))
            raise StructureError(
                f"no copy of the selected component is in chain {wanted_chain!r}. "
                f"Copies are in chain(s): {available}"
            )
        candidates = narrowed

    chosen = candidates[0]
    if len(candidates) > 1:
        others = ", ".join(site.label for site in candidates[1:])
        LOGGER.info(
            "%d copies of %s are present; analysing %s (others: %s)",
            len(candidates),
            chosen.resname,
            chosen.label,
            others,
        )
    return chosen


def ligand_residue(structure: Structure | Model, site: LigandSite) -> Residue:
    """The residue a site refers to, inside a structure built from that model."""
    model = structure if isinstance(structure, Model) else next(iter(structure))
    try:
        return model[site.chain_id][site.residue_id]
    except KeyError as error:  # pragma: no cover - guarded by build_systems
        raise StructureError(
            f"{site.label} is not present in this structure"
        ) from error


# ---------------------------------------------------------------------------
# building the bound and free systems
# ---------------------------------------------------------------------------


def _iter_residues(model: Model) -> Iterator[tuple[Chain, Residue]]:
    for chain in model:
        for residue in chain:
            yield chain, residue


def _contacting_chain_ids(
    model: Model, site: LigandSite, *, cutoff: float
) -> set[str]:
    """Chain ids with at least one heavy atom within `cutoff` of the ligand.

    A ligand at a crystallographic interface is genuinely covered by more than
    one chain, and scoring it against only its own chain would call buried
    atoms exposed. The search is over heavy atoms only and uses Biopython's
    KD-tree, so it stays linear in practice rather than quadratic.
    """
    ligand = model[site.chain_id][site.residue_id]
    ligand_atom_ids = {id(atom) for atom in ligand}

    searchable = [
        atom
        for chain, residue in _iter_residues(model)
        if is_polymer(residue)
        for atom in heavy_atoms(residue)
    ]
    if not searchable:
        return {site.chain_id}

    search = NeighborSearch(searchable)
    found: set[str] = {site.chain_id}
    for atom in heavy_atoms(ligand):
        if id(atom) in ligand_atom_ids:
            for neighbour in search.search(atom.coord, cutoff, level="A"):
                chain = neighbour.get_parent().get_parent()
                found.add(chain.id)
    return found


def build_systems(
    model: Model,
    site: LigandSite,
    *,
    assembly_chains: str = "contacting",
    contact_cutoff: float = 5.0,
) -> SystemPair:
    """Assemble the bound and free systems for one ligand site.

    assembly_chains
        ``selected``   only the chain the ligand sits in.
        ``contacting`` that chain plus any polymer chain with a heavy atom
                       within ``contact_cutoff`` of the ligand. The default,
                       because it is the physically correct bound state.
        ``all``        every polymer chain in the model.

    Solvent is removed from both systems: ordered water is not part of the
    protein's surface, and leaving it in would let a water molecule stand in
    for the protein and inflate the buried fraction. Every other non-polymer
    component other than the ligand itself is also removed, and each one is
    named in the returned record rather than being dropped quietly.
    """
    if assembly_chains == "selected":
        wanted_chains = {site.chain_id}
    elif assembly_chains == "all":
        wanted_chains = {chain.id for chain in model}
    elif assembly_chains == "contacting":
        wanted_chains = _contacting_chain_ids(model, site, cutoff=contact_cutoff)
    else:
        raise ValueError(f"unknown assembly_chains option {assembly_chains!r}")

    bound = Structure("bound")
    bound_model = Model(0)
    bound.add(bound_model)

    removed_solvent = 0
    removed_components: Counter[str] = Counter()
    polymer_residues = 0
    partial_occupancy = 0

    for chain, residue in _iter_residues(model):
        is_the_ligand = (
            chain.id == site.chain_id and tuple(residue.id) == site.residue_id
        )
        if not is_the_ligand:
            if chain.id not in wanted_chains:
                continue
            if is_solvent(residue):
                removed_solvent += 1
                continue
            if not is_polymer(residue):
                removed_components[residue.get_resname().strip().upper()] += 1
                continue

        if chain.id not in bound_model:
            bound_model.add(Chain(chain.id))
        bound_model[chain.id].add(residue.copy())

        if is_polymer(residue):
            polymer_residues += 1
        partial_occupancy += sum(
            1 for atom in residue if float(atom.get_occupancy() or 1.0) < 1.0
        )

    if site.chain_id not in bound_model:
        raise StructureError(f"{site.label} could not be placed in the bound system")

    # The free system is the same ligand in the same place, alone.
    free = Structure("free")
    free_model = Model(0)
    free.add(free_model)
    free_model.add(Chain(site.chain_id))
    free_model[site.chain_id].add(
        bound_model[site.chain_id][site.residue_id].copy()
    )

    LOGGER.info(
        "bound system: chain(s) %s, %d polymer residues, ligand %s",
        "+".join(sorted(wanted_chains)),
        polymer_residues,
        site.label,
    )
    if removed_components:
        LOGGER.info(
            "removed %d non-solvent component(s) other than the ligand: %s",
            sum(removed_components.values()),
            ", ".join(
                f"{name} x{count}" for name, count in sorted(removed_components.items())
            ),
        )
    LOGGER.info("removed %d solvent molecule(s)", removed_solvent)
    if partial_occupancy:
        LOGGER.warning(
            "%d atom(s) in the bound system have occupancy below 1.0; the "
            "parser keeps the first alternate location of each",
            partial_occupancy,
        )

    return SystemPair(
        bound=bound,
        free=free,
        site=site,
        chains_included=tuple(sorted(wanted_chains)),
        polymer_residues=polymer_residues,
        removed_solvent=removed_solvent,
        removed_components=tuple(
            f"{name} x{count}" for name, count in sorted(removed_components.items())
        ),
        partial_occupancy_atoms=partial_occupancy,
    )


def perturb_environment(systems: SystemPair, noise: NoiseParams) -> dict[str, float]:
    """Displace every protein atom of the bound system by its own B-factor.

    Each atom moves by an independent normal draw per axis with standard
    deviation ``noise.scale * sqrt(B / (8 pi^2))``, the root-mean-square
    displacement its B-factor reports. The ligand is not touched, and neither is
    the free system, which holds the ligand alone. The change is made in place
    on `systems.bound`, which `build_systems` already copied, so the parsed
    model is never altered. The draw is a pure function of `noise.seed`, so a
    trial can be repeated exactly.

    Returns what was done, for the provenance record: how many atoms moved and
    the root-mean-square displacement actually applied.
    """
    if not noise.enabled:
        return {"atoms_displaced": 0, "rms_displacement": 0.0}

    rng = np.random.default_rng(noise.seed)
    atoms = [
        atom
        for residue in systems.bound.get_residues()
        if is_polymer(residue)
        for atom in residue.get_atoms()
    ]
    b_values = np.array([atom.get_bfactor() for atom in atoms], dtype=np.float64)
    sigma = noise.scale * np.sqrt(np.clip(b_values, 0.0, None) / (8.0 * np.pi**2))
    shifts = rng.normal(size=(len(atoms), 3)) * sigma[:, None]
    for atom, shift in zip(atoms, shifts, strict=True):
        atom.set_coord(np.asarray(atom.coord, dtype=np.float64) + shift)

    rms = float(np.sqrt(np.mean(np.sum(shifts**2, axis=1)))) if len(atoms) else 0.0
    return {"atoms_displaced": len(atoms), "rms_displacement": rms}


def unsupported_elements(structure: Structure) -> set[str]:
    """Elements with no Shrake-Rupley radius, which would break the SASA step.

    Checked up front so the failure is one clear message naming the element,
    rather than a KeyError from inside Biopython halfway through a run.
    """
    present = {
        atom.element.strip().upper()
        for atom in structure.get_atoms()
        if atom.element and atom.element.strip()
    }
    return {element for element in present if element not in ATOMIC_RADII}
