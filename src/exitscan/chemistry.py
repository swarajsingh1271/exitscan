"""Turning a chemical component definition into a molecule with real geometry.

An mmCIF co-ordinate file lists atoms and positions but no bonds, so ring
membership, substitution state and free valences cannot be read from it. The
PDB publishes a separate chemical component definition for every ligand which
does list bonds, and it uses the same atom names as the co-ordinate file. That
shared naming is the join key for this whole pipeline.

What comes out of this module is one RDKit molecule whose connectivity is the
PDB's, whose co-ordinates are the crystal's, and whose hydrogens have been
placed geometrically from both. The hydrogens matter: a position that carries
a hydrogen is a position a linker can replace, and the direction the hydrogen
points in is the direction that linker would leave in.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from Bio.PDB.Residue import Residue
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolTransforms  # noqa: F401  (imported for RDKit init)
from rdkit.Geometry import Point3D

from .structure import heavy_atoms

__all__ = [
    "ChemistryError",
    "ComponentDefinition",
    "LigandGraph",
    "build_ligand_graph",
    "read_component",
]

LOGGER = logging.getLogger(__name__)

# RDKit writes its own warnings straight to stderr. They are useful while
# debugging a definition and noise in a pipeline run, so they are routed off
# by default and can be switched back on by the caller.
RDLogger.DisableLog("rdApp.*")  # type: ignore[attr-defined]

_BOND_ORDERS: Mapping[str, Chem.BondType] = {
    "SING": Chem.BondType.SINGLE,
    "DOUB": Chem.BondType.DOUBLE,
    "TRIP": Chem.BondType.TRIPLE,
    "QUAD": Chem.BondType.QUADRUPLE,
    "AROM": Chem.BondType.AROMATIC,
}

_NULL_VALUES = frozenset({"?", ".", "", "None"})

_NAME_PROP = "pdb_atom_name"


class ChemistryError(RuntimeError):
    """Raised when a component definition cannot be turned into a molecule."""


def _as_int(value: str, default: int = 0) -> int:
    text = str(value).strip()
    if text in _NULL_VALUES:
        return default
    try:
        return int(float(text))
    except ValueError:
        return default


def _as_text(value: object) -> str:
    if isinstance(value, (list, tuple)):
        return str(value[0]).strip() if value else ""
    return str(value).strip()


@dataclass(frozen=True, slots=True)
class ComponentDefinition:
    """The parsed contents of one ``<code>.cif`` chemical component file."""

    code: str
    name: str
    formula: str
    formula_weight: float
    atom_names: tuple[str, ...]
    atom_elements: tuple[str, ...]
    atom_charges: tuple[int, ...]
    bonds: tuple[tuple[str, str, str], ...]

    @property
    def heavy_atom_names(self) -> tuple[str, ...]:
        return tuple(
            name
            for name, element in zip(
                self.atom_names, self.atom_elements, strict=True
            )
            if element.upper() not in ("H", "D")
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "code": self.code,
            "name": self.name,
            "formula": self.formula,
            "formula_weight": self.formula_weight,
            "n_atoms_defined": len(self.atom_names),
            "n_heavy_atoms_defined": len(self.heavy_atom_names),
            "n_bonds_defined": len(self.bonds),
        }


def read_component(path: Path | str) -> ComponentDefinition:
    """Read a chemical component definition.

    Both the atom and the bond loop are required: without bonds there is no
    connectivity, and connectivity is the entire reason this file is fetched.
    """
    raw = MMCIF2Dict(str(path))

    try:
        atom_names = [str(value).strip() for value in raw["_chem_comp_atom.atom_id"]]
        atom_elements = [
            str(value).strip().upper() for value in raw["_chem_comp_atom.type_symbol"]
        ]
    except KeyError as error:
        raise ChemistryError(
            f"{path} has no _chem_comp_atom loop, so it is not a usable "
            "component definition"
        ) from error

    charges_raw = raw.get("_chem_comp_atom.charge", ["0"] * len(atom_names))
    atom_charges = [_as_int(value) for value in charges_raw]

    try:
        bond_a = [str(value).strip() for value in raw["_chem_comp_bond.atom_id_1"]]
        bond_b = [str(value).strip() for value in raw["_chem_comp_bond.atom_id_2"]]
        bond_order = [
            str(value).strip().upper() for value in raw["_chem_comp_bond.value_order"]
        ]
    except KeyError as error:
        raise ChemistryError(
            f"{path} has no _chem_comp_bond loop. Single-atom components (ions) "
            "have no bonds and cannot be analysed for exit vectors."
        ) from error

    if not bond_a:
        # An empty loop and an absent loop mean the same thing here, and only
        # one of them raises KeyError above.
        raise ChemistryError(
            f"{path} has no _chem_comp_bond rows. Single-atom components (ions) "
            "have no bonds and cannot be analysed for exit vectors."
        )

    if not (len(atom_names) == len(atom_elements) == len(atom_charges)):
        raise ChemistryError(f"{path} has a ragged atom loop")
    if not (len(bond_a) == len(bond_b) == len(bond_order)):
        raise ChemistryError(f"{path} has a ragged bond loop")

    duplicates = {name for name in atom_names if atom_names.count(name) > 1}
    if duplicates:
        raise ChemistryError(
            f"{path} repeats atom name(s) {sorted(duplicates)}; names must be "
            "unique for the definition to be joined to co-ordinates"
        )

    return ComponentDefinition(
        code=_as_text(raw.get("_chem_comp.id", Path(path).stem)).upper(),
        name=_as_text(raw.get("_chem_comp.name", "")),
        formula=_as_text(raw.get("_chem_comp.formula", "")),
        formula_weight=float(
            _as_text(raw.get("_chem_comp.formula_weight", "nan")) or "nan"
        ),
        atom_names=tuple(atom_names),
        atom_elements=tuple(atom_elements),
        atom_charges=tuple(atom_charges),
        bonds=tuple(zip(bond_a, bond_b, bond_order, strict=True)),
    )


@dataclass(slots=True)
class LigandGraph:
    """A ligand as both a chemical graph and a set of crystal co-ordinates.

    Attributes
    ----------
    mol:
        Heavy atoms only, with one conformer holding the crystal positions.
    mol_with_hs:
        The same molecule after RDKit has added the hydrogens the valence model
        requires and placed them geometrically. Index 0..n-1 of this molecule
        are the same atoms, in the same order, as `mol`.
    names:
        Atom name per heavy-atom index, in index order.
    index_of:
        The reverse lookup.
    has_coords:
        True where the co-ordinate file actually modelled that atom. Atoms a
        crystallographer could not see are kept in the graph, so the topology
        stays whole, but are excluded from every geometric measurement.
    sanitized:
        Whether RDKit's full sanitisation succeeded. If it did, aromaticity and
        implicit valences are trustworthy; if it did not, only ring perception
        is, and the pipeline says so in its output.
    """

    mol: Chem.Mol
    mol_with_hs: Chem.Mol
    definition: ComponentDefinition
    names: tuple[str, ...]
    index_of: Mapping[str, int]
    has_coords: np.ndarray
    sanitized: bool
    missing_from_structure: tuple[str, ...]
    extra_in_structure: tuple[str, ...]

    @property
    def n_heavy_atoms(self) -> int:
        return self.mol.GetNumAtoms()

    def coords(self) -> np.ndarray:
        """Heavy-atom co-ordinates as an (n, 3) array; NaN where unmodelled."""
        conformer = self.mol.GetConformer()
        return np.asarray(conformer.GetPositions(), dtype=np.float64)

    def name(self, index: int) -> str:
        return self.names[index]

    def to_dict(self) -> dict[str, object]:
        return {
            "definition": self.definition.to_dict(),
            "n_heavy_atoms_in_graph": self.n_heavy_atoms,
            "n_heavy_atoms_with_coordinates": int(self.has_coords.sum()),
            "sanitized": self.sanitized,
            "missing_from_structure": list(self.missing_from_structure),
            "extra_in_structure": list(self.extra_in_structure),
        }


def _build_heavy_mol(
    definition: ComponentDefinition,
) -> tuple[Chem.RWMol, dict[str, int]]:
    builder = Chem.RWMol()
    index_of: dict[str, int] = {}

    for name, element, charge in zip(
        definition.atom_names,
        definition.atom_elements,
        definition.atom_charges,
        strict=True,
    ):
        if element in ("H", "D"):
            continue
        atom = Chem.Atom(element.capitalize())
        atom.SetFormalCharge(charge)
        atom.SetProp(_NAME_PROP, name)
        # The definition's own hydrogen count is discarded in favour of the one
        # RDKit derives from valence, so that a position's substitutability is
        # decided by chemistry rather than by the file's bookkeeping.
        index_of[name] = builder.AddAtom(atom)

    if not index_of:
        raise ChemistryError(
            f"component {definition.code} has no heavy atoms"
        )

    seen: set[frozenset[int]] = set()
    for first, second, order in definition.bonds:
        if first not in index_of or second not in index_of:
            continue  # a bond to a hydrogen, which we are not representing
        key = frozenset((index_of[first], index_of[second]))
        if key in seen:
            LOGGER.warning(
                "component %s lists the %s-%s bond more than once; keeping the "
                "first",
                definition.code,
                first,
                second,
            )
            continue
        seen.add(key)
        builder.AddBond(
            index_of[first],
            index_of[second],
            _BOND_ORDERS.get(order, Chem.BondType.SINGLE),
        )
    return builder, index_of


def _sanitize(mol: Chem.Mol, code: str) -> bool:
    """Full sanitisation if possible, ring perception at minimum.

    Returns whether the full pass succeeded. A definition that fails it is
    usually one with an unusual valence or a metal, and the analysis can still
    proceed on rings and geometry alone, so this degrades rather than aborts.
    """
    try:
        Chem.SanitizeMol(mol)
        return True
    except (Chem.AtomValenceException, Chem.KekulizeException, ValueError) as error:
        LOGGER.warning(
            "full sanitisation of %s failed (%s); falling back to ring "
            "perception only, so aromaticity and implicit hydrogen counts are "
            "not reported",
            code,
            str(error).splitlines()[0],
        )
        Chem.SanitizeMol(
            mol,
            sanitizeOps=Chem.SanitizeFlags.SANITIZE_SYMMRINGS
            | Chem.SanitizeFlags.SANITIZE_SETCONJUGATION
            | Chem.SanitizeFlags.SANITIZE_ADJUSTHS,
            catchErrors=True,
        )
        return False


def build_ligand_graph(
    definition: ComponentDefinition,
    residue: Residue,
    *,
    add_hydrogens: bool = True,
) -> LigandGraph:
    """Join a component definition to the co-ordinates of one bound copy.

    The two sources are checked against each other and any disagreement is
    reported by name: atoms the definition lists but the crystallographer could
    not place, and atoms in the co-ordinate file the definition does not know
    about. Neither is fatal, and neither is hidden.
    """
    builder, index_of = _build_heavy_mol(definition)
    mol = builder.GetMol()
    sanitized = _sanitize(mol, definition.code)

    observed = {
        atom.get_name().strip(): np.asarray(atom.coord, dtype=np.float64)
        for atom in heavy_atoms(residue)
    }

    missing = tuple(sorted(set(index_of) - set(observed)))
    extra = tuple(sorted(set(observed) - set(index_of)))
    if missing:
        LOGGER.warning(
            "%d atom(s) of %s are in the definition but not modelled in the "
            "structure and are excluded from geometry: %s",
            len(missing),
            definition.code,
            " ".join(missing),
        )
    if extra:
        LOGGER.warning(
            "%d atom(s) in the structure are not in the definition of %s and "
            "are ignored: %s",
            len(extra),
            definition.code,
            " ".join(extra),
        )
    if len(observed) and not set(observed) & set(index_of):
        raise ChemistryError(
            f"no atom name is shared between component {definition.code} and the "
            "co-ordinate file; the two cannot be joined"
        )

    n_atoms = mol.GetNumAtoms()
    conformer = Chem.Conformer(n_atoms)
    has_coords = np.zeros(n_atoms, dtype=bool)
    for name, index in index_of.items():
        position = observed.get(name)
        if position is None:
            conformer.SetAtomPosition(index, Point3D(np.nan, np.nan, np.nan))
            continue
        conformer.SetAtomPosition(
            index, Point3D(float(position[0]), float(position[1]), float(position[2]))
        )
        has_coords[index] = True
    conformer.Set3D(True)
    mol.RemoveAllConformers()
    mol.AddConformer(conformer, assignId=True)

    if add_hydrogens and sanitized:
        # addCoords places each hydrogen where the valence geometry says it
        # belongs, using the crystal positions of its heavy neighbours. Those
        # positions are the candidate exit directions.
        mol_with_hs = Chem.AddHs(mol, addCoords=True)
    else:
        mol_with_hs = Chem.Mol(mol)

    names = tuple(
        mol.GetAtomWithIdx(index).GetProp(_NAME_PROP) for index in range(n_atoms)
    )

    return LigandGraph(
        mol=mol,
        mol_with_hs=mol_with_hs,
        definition=definition,
        names=names,
        index_of=dict(index_of),
        has_coords=has_coords,
        sanitized=sanitized,
        missing_from_structure=missing,
        extra_in_structure=extra,
    )


def atom_names(mol: Chem.Mol) -> Sequence[str]:
    """Atom names of a molecule built by this module, in index order."""
    return [
        atom.GetProp(_NAME_PROP) if atom.HasProp(_NAME_PROP) else f"#{atom.GetIdx()}"
        for atom in mol.GetAtoms()
    ]
