"""Shared fixtures.

The toy system is one flat toluene with a wall of carbon atoms on the +x side,
at a distance the test chooses. Every geometric expectation in the suite is
derived from that distance and from the van der Waals radii in use, so the
tests state the physics rather than recording last week's output.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pytest

from exitscan.chemistry import LigandGraph, build_ligand_graph, read_component
from exitscan.config import PipelineConfig, ProbeParams, SasaParams
from exitscan.structure import (
    LigandSite,
    SystemPair,
    build_systems,
    find_ligand_sites,
    ligand_residue,
    load_model,
    select_site,
)

from .helpers import (
    AtomRecord,
    cage_atoms,
    toluene_component,
    toluene_coordinates,
    wall_atoms,
    write_component_cif,
    write_structure_cif,
)

LIGAND_CODE = "TOL"
LIGAND_CHAIN = "B"
LIGAND_SEQ = 900

# The wall sits on the -x side, which is the side C4's hydrogen points at, so
# C4's exit vector runs straight into it while C2 and C6 point away and stay
# clear. The distance is far enough that the vector travels several steps
# first, and far enough that the chain is NOT within contact range: the toy is
# therefore assembled with every chain, and the contacting selection gets its
# own test.
DEFAULT_WALL_X = -9.0


@dataclass(slots=True)
class ToySystem:
    """Everything a test needs to run the pipeline on the synthetic entry."""

    entry_path: Path
    component_path: Path
    wall_x: float
    site: LigandSite
    systems: SystemPair
    graph: LigandGraph

    @property
    def coordinates(self) -> dict:
        return toluene_coordinates()


def _build_toy(
    directory: Path,
    wall_x: float,
    *,
    with_wall: bool = True,
    cage_radius: float | None = None,
) -> ToySystem:
    coordinates = toluene_coordinates()
    ligand_atoms = [
        AtomRecord(
            name=name,
            element="C",
            resname=LIGAND_CODE,
            chain=LIGAND_CHAIN,
            seq_id=LIGAND_SEQ,
            position=position,
            hetatm=True,
        )
        for name, position in coordinates.items()
    ]
    if cage_radius is not None:
        protein = cage_atoms(cage_radius)
    elif with_wall:
        protein = wall_atoms(wall_x)
    else:
        protein = []
    # One ordered water and one buffer molecule, so the tests cover the code
    # that strips them and reports what it stripped.
    solvent = [
        AtomRecord("O", "O", "HOH", "A", 2001, (0.0, 0.0, 8.0), hetatm=True),
        AtomRecord("C1", "C", "EDO", "A", 3001, (0.0, 8.0, 0.0), hetatm=True),
    ]

    entry_path = write_structure_cif(
        directory / "TOY.cif", [*protein, *ligand_atoms, *solvent], entry_id="TOY"
    )
    component_path = write_component_cif(
        directory / f"component_{LIGAND_CODE}.cif", toluene_component(LIGAND_CODE)
    )

    model = load_model(entry_path, "TOY")
    site = select_site(find_ligand_sites(model), ligand_code=LIGAND_CODE)
    systems = build_systems(model, site, assembly_chains="all")
    graph = build_ligand_graph(
        read_component(component_path), ligand_residue(systems.bound, site)
    )
    return ToySystem(
        entry_path=entry_path,
        component_path=component_path,
        wall_x=wall_x,
        site=site,
        systems=systems,
        graph=graph,
    )


@pytest.fixture(scope="session")
def toy_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("toy")


@pytest.fixture(scope="session")
def toy(toy_dir: Path) -> ToySystem:
    """The default toy system: toluene with a wall 9 A out along +x."""
    return _build_toy(toy_dir, DEFAULT_WALL_X)


@pytest.fixture(scope="session")
def toy_free(tmp_path_factory: pytest.TempPathFactory) -> ToySystem:
    """The same ligand with no protein at all, for free-state comparisons."""
    directory = tmp_path_factory.mktemp("toy_free")
    return _build_toy(directory, DEFAULT_WALL_X, with_wall=False)


@pytest.fixture
def toy_builder(tmp_path: Path):
    """Build a toy system with the wall at a distance the test chooses."""

    def build(
        wall_x: float,
        *,
        with_wall: bool = True,
        cage_radius: float | None = None,
    ) -> ToySystem:
        label = f"cage_{cage_radius:g}" if cage_radius else f"wall_{wall_x:g}"
        directory = tmp_path / label
        directory.mkdir(parents=True, exist_ok=True)
        return _build_toy(
            directory, wall_x, with_wall=with_wall, cage_radius=cage_radius
        )

    return build


@pytest.fixture
def toy_config(toy: ToySystem, tmp_path: Path) -> PipelineConfig:
    return PipelineConfig(
        entry_id="TOY",
        ligand_code=LIGAND_CODE,
        cache_dir=tmp_path / "cache",
        output_dir=tmp_path / "results",
        assembly_chains="all",
        # 192 points is coarse but ample for a seven-atom molecule and keeps
        # the suite fast; the accuracy of the sampling is checked separately.
        sasa=SasaParams(n_points=192),
        probe=ProbeParams(),
    )
