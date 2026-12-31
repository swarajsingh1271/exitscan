"""Builders for synthetic test inputs.

The unit tests do not use real PDB entries. A real entry is 200 kB of data
whose correct answer nobody knows independently, which makes it useless for
checking arithmetic: if the number changes you cannot tell whether the code
broke or the structure was revised.

Instead the tests are run against molecules built here from closed-form
geometry, where the right answer can be worked out on paper. A flat ring of
known radius has a known plane; a wall of atoms at a known distance blocks a
probe at a distance that follows from two van der Waals radii and a tolerance.
Those are the assertions that catch real regressions.

The real entry is still tested, in `test_regression_8hog.py`, but as a
separately marked end-to-end check rather than as the basis of the suite.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

__all__ = [
    "AtomRecord",
    "cage_atoms",
    "graph_from_smiles",
    "planar_ring",
    "toluene_component",
    "toluene_coordinates",
    "wall_atoms",
    "write_component_cif",
    "write_structure_cif",
]


@dataclass(slots=True)
class AtomRecord:
    """One row of an ``_atom_site`` loop."""

    name: str
    element: str
    resname: str
    chain: str
    seq_id: int
    position: Sequence[float]
    hetatm: bool = False
    occupancy: float = 1.00
    b_factor: float = 20.00


_ATOM_SITE_FIELDS = (
    "group_PDB",
    "id",
    "type_symbol",
    "label_atom_id",
    "label_alt_id",
    "label_comp_id",
    "label_asym_id",
    "label_entity_id",
    "label_seq_id",
    "pdbx_PDB_ins_code",
    "Cartn_x",
    "Cartn_y",
    "Cartn_z",
    "occupancy",
    "B_iso_or_equiv",
    "auth_seq_id",
    "auth_comp_id",
    "auth_asym_id",
    "auth_atom_id",
    "pdbx_PDB_model_num",
)


def write_structure_cif(
    path: Path, atoms: Iterable[AtomRecord], *, entry_id: str = "TEST"
) -> Path:
    """Write a minimal but valid mmCIF co-ordinate file."""
    rows: list[str] = []
    for serial, atom in enumerate(atoms, start=1):
        x, y, z = (float(value) for value in atom.position)
        rows.append(
            " ".join(
                [
                    "HETATM" if atom.hetatm else "ATOM",
                    str(serial),
                    atom.element,
                    atom.name,
                    ".",
                    atom.resname,
                    atom.chain,
                    "1",
                    str(atom.seq_id),
                    "?",
                    f"{x:.3f}",
                    f"{y:.3f}",
                    f"{z:.3f}",
                    f"{atom.occupancy:.2f}",
                    f"{atom.b_factor:.2f}",
                    str(atom.seq_id),
                    atom.resname,
                    atom.chain,
                    atom.name,
                    "1",
                ]
            )
        )

    body = "\n".join(
        [
            f"data_{entry_id}",
            "#",
            f"_entry.id   {entry_id}",
            "#",
            "loop_",
            *(f"_atom_site.{field_name}" for field_name in _ATOM_SITE_FIELDS),
            *rows,
            "#",
            "",
        ]
    )
    path.write_text(body, encoding="utf-8")
    return path


@dataclass(slots=True)
class ComponentSpec:
    """Atoms and bonds of a synthetic chemical component."""

    code: str
    name: str
    formula: str
    formula_weight: float
    atoms: list[tuple[str, str, int]] = field(default_factory=list)
    bonds: list[tuple[str, str, str]] = field(default_factory=list)


def write_component_cif(path: Path, spec: ComponentSpec) -> Path:
    """Write a chemical component definition with the loops this code reads."""
    atom_rows = [
        f"{spec.code} {name} {name} {element} {charge} 1 N N N N N N"
        for name, element, charge in spec.atoms
    ]
    bond_rows = [
        f"{spec.code} {first} {second} {order} N N"
        for first, second, order in spec.bonds
    ]
    body = "\n".join(
        [
            f"data_{spec.code}",
            "#",
            f"_chem_comp.id                  {spec.code}",
            f'_chem_comp.name                "{spec.name}"',
            f'_chem_comp.formula             "{spec.formula}"',
            f"_chem_comp.formula_weight      {spec.formula_weight}",
            "_chem_comp.pdbx_formal_charge   0",
            "#",
            "loop_",
            "_chem_comp_atom.comp_id",
            "_chem_comp_atom.atom_id",
            "_chem_comp_atom.alt_atom_id",
            "_chem_comp_atom.type_symbol",
            "_chem_comp_atom.charge",
            "_chem_comp_atom.pdbx_align",
            "_chem_comp_atom.pdbx_aromatic_flag",
            "_chem_comp_atom.pdbx_leaving_atom_flag",
            "_chem_comp_atom.pdbx_stereo_config",
            "_chem_comp_atom.pdbx_backbone_atom_flag",
            "_chem_comp_atom.pdbx_n_terminal_atom_flag",
            "_chem_comp_atom.pdbx_c_terminal_atom_flag",
            *atom_rows,
            "#",
            # A component with no bonds has no bond loop at all, as the real
            # definition of an ion does.
            *(
                [
                    "loop_",
                    "_chem_comp_bond.comp_id",
                    "_chem_comp_bond.atom_id_1",
                    "_chem_comp_bond.atom_id_2",
                    "_chem_comp_bond.value_order",
                    "_chem_comp_bond.pdbx_aromatic_flag",
                    "_chem_comp_bond.pdbx_stereo_config",
                    *bond_rows,
                    "#",
                ]
                if bond_rows
                else []
            ),
            "",
        ]
    )
    path.write_text(body, encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# geometry, from closed form rather than from a conformer generator
# ---------------------------------------------------------------------------


def planar_ring(n: int, radius: float, *, start_angle: float = 0.0) -> np.ndarray:
    """`n` points evenly spaced on a circle of `radius` in the z = 0 plane.

    Exact by construction, so any test that measures planarity or ring geometry
    has an analytic expectation rather than a recorded one.
    """
    angles = start_angle + 2.0 * math.pi * np.arange(n) / n
    return np.column_stack(
        [radius * np.cos(angles), radius * np.sin(angles), np.zeros(n)]
    )


# Aromatic C-C in a six-membered ring, and a C(sp2)-C(sp3) single bond.
RING_RADIUS = 1.39
METHYL_BOND = 1.50


def toluene_coordinates() -> dict[str, np.ndarray]:
    """Heavy-atom positions of a flat toluene, methyl along +x.

    C1 carries the methyl and sits at +x; C4 is opposite it at -x. Putting an
    obstacle on the +x side therefore blocks the methyl's exit vectors while
    leaving C4's completely clear, which is the contrast the geometry tests
    rely on.
    """
    ring = planar_ring(6, RING_RADIUS)
    coordinates = {f"C{index + 1}": ring[index] for index in range(6)}
    coordinates["C7"] = np.array([RING_RADIUS + METHYL_BOND, 0.0, 0.0])
    return coordinates


def toluene_component(code: str = "TOL") -> ComponentSpec:
    """A toluene component definition, hydrogens included as a real one has."""
    atoms: list[tuple[str, str, int]] = [
        *((f"C{index}", "C", 0) for index in range(1, 8)),
        *((f"H{index}", "H", 0) for index in (2, 3, 4, 5, 6)),
        ("H71", "H", 0),
        ("H72", "H", 0),
        ("H73", "H", 0),
    ]
    ring_bonds = [(f"C{i}", f"C{i % 6 + 1}", "AROM") for i in range(1, 7)]
    bonds: list[tuple[str, str, str]] = [
        *ring_bonds,
        ("C1", "C7", "SING"),
        *((f"C{index}", f"H{index}", "SING") for index in (2, 3, 4, 5, 6)),
        ("C7", "H71", "SING"),
        ("C7", "H72", "SING"),
        ("C7", "H73", "SING"),
    ]
    return ComponentSpec(
        code=code,
        name="toluene, a synthetic test component",
        formula="C7 H8",
        formula_weight=92.141,
        atoms=atoms,
        bonds=bonds,
    )


def wall_atoms(
    x: float,
    *,
    resname: str = "ALA",
    chain: str = "A",
    extent: float = 6.0,
    spacing: float = 2.0,
    first_seq_id: int = 1,
) -> list[AtomRecord]:
    """A flat sheet of carbon atoms in the plane ``X = x``.

    Spacing is tight enough relative to the probe that a path cannot thread
    between two of them, so "blocked by the wall" is a property of the plane
    and not of where the sample points happen to land.
    """
    offsets = np.arange(-extent, extent + spacing / 2.0, spacing)
    records: list[AtomRecord] = []
    serial = 0
    for seq_offset, y in enumerate(offsets):
        for z in offsets:
            serial += 1
            records.append(
                AtomRecord(
                    name=f"C{serial}",
                    element="C",
                    resname=resname,
                    chain=chain,
                    seq_id=first_seq_id + seq_offset,
                    position=(x, float(y), float(z)),
                )
            )
    return records


def graph_from_smiles(smiles: str, code: str = "SMI") -> object:
    """A LigandGraph built from SMILES, for tests that only need topology.

    Fragment assignment and scoring depend on the chemical graph and not on
    where the atoms are, so those tests are written against SMILES, where the
    expected ring systems are obvious from the string itself. Coordinates are a
    placeholder grid, which keeps the object valid without implying geometry
    that the test is not checking.
    """
    from rdkit import Chem
    from rdkit.Geometry import Point3D

    from exitscan.chemistry import _NAME_PROP, ComponentDefinition, LigandGraph

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"{smiles!r} is not valid SMILES")

    names = []
    for index, atom in enumerate(mol.GetAtoms(), start=1):
        name = f"{atom.GetSymbol()}{index}"
        atom.SetProp(_NAME_PROP, name)
        names.append(name)

    conformer = Chem.Conformer(mol.GetNumAtoms())
    for index in range(mol.GetNumAtoms()):
        conformer.SetAtomPosition(index, Point3D(float(index), 0.0, 0.0))
    conformer.Set3D(True)
    mol.AddConformer(conformer, assignId=True)
    # Hydrogens are added without coordinates: the placeholder positions are
    # collinear, which has no geometry to place them against, and these tests
    # assert nothing about where they are.

    definition = ComponentDefinition(
        code=code,
        name=smiles,
        formula="",
        formula_weight=float("nan"),
        atom_names=tuple(names),
        atom_elements=tuple(atom.GetSymbol().upper() for atom in mol.GetAtoms()),
        atom_charges=tuple(atom.GetFormalCharge() for atom in mol.GetAtoms()),
        bonds=(),
    )
    return LigandGraph(
        mol=mol,
        mol_with_hs=Chem.AddHs(mol),
        definition=definition,
        names=tuple(names),
        index_of={name: index for index, name in enumerate(names)},
        has_coords=np.ones(mol.GetNumAtoms(), dtype=bool),
        sanitized=True,
        missing_from_structure=(),
        extra_in_structure=(),
    )


def cage_atoms(
    radius: float,
    *,
    resname: str = "ALA",
    chain: str = "A",
    spacing: float = 1.8,
    first_seq_id: int = 1,
) -> list[AtomRecord]:
    """A closed shell of carbon atoms at `radius` from the origin.

    The geometric opposite of `wall_atoms`: a ligand inside this is enclosed in
    every direction, so no escape path can exist. Points are placed on a
    Fibonacci sphere, which spaces them evenly without a random generator, at a
    density fine enough that a probe cannot slip between neighbours.
    """
    area_per_point = spacing**2
    count = max(int(4.0 * math.pi * radius**2 / area_per_point), 12)
    indices = np.arange(count, dtype=np.float64) + 0.5
    cos_theta = 1.0 - 2.0 * indices / count
    sin_theta = np.sqrt(np.clip(1.0 - cos_theta**2, 0.0, 1.0))
    phi = indices * math.pi * (3.0 - math.sqrt(5.0))
    points = radius * np.column_stack(
        [sin_theta * np.cos(phi), sin_theta * np.sin(phi), cos_theta]
    )
    return [
        AtomRecord(
            name=f"C{serial}",
            element="C",
            resname=resname,
            chain=chain,
            seq_id=first_seq_id + serial // 8,
            position=tuple(float(value) for value in point),
        )
        for serial, point in enumerate(points, start=1)
    ]
