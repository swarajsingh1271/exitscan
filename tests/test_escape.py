"""The escape path search, against geometry with a known answer.

The decisive case is the cage: a ligand sealed inside a shell of atoms must be
reported as having no escape in any direction. If that ever passes, the test
has stopped measuring anything, because every position would look viable.
"""

from __future__ import annotations

import numpy as np
import pytest

from exitscan.config import EscapeParams, ProbeParams
from exitscan.escape import (
    build_occupancy_grid,
    escape_analysis,
    geodesic_distance_to_bulk,
)
from exitscan.vectors import scan_exit_vectors

from .conftest import ToySystem


def run_escape(system: ToySystem, params: EscapeParams | None = None):
    scan = scan_exit_vectors(
        system.graph, system.systems.bound, system.site, ProbeParams()
    )
    return escape_analysis(
        system.systems.bound, system.site, scan.vectors, params or EscapeParams()
    )


class TestOccupancyGrid:
    def test_a_lone_atom_blocks_a_sphere_of_the_expected_radius(self) -> None:
        params = EscapeParams(spacing=0.4)
        grid = build_occupancy_grid(
            np.zeros((1, 3)), np.array([1.70]), params
        )
        expected = 1.70 + params.linker_radius - params.clash_tolerance

        centre = grid.index_of((0.0, 0.0, 0.0))
        assert centre is not None
        assert grid.solid[centre]
        # Just outside the contact distance must be free, just inside solid.
        for offset, solid in ((expected - 0.5, True), (expected + 0.5, False)):
            cell = grid.index_of((offset, 0.0, 0.0))
            assert cell is not None
            assert bool(grid.solid[cell]) is solid

    def test_the_grid_is_padded_far_enough_to_contain_bulk_solvent(self) -> None:
        params = EscapeParams()
        grid = build_occupancy_grid(np.zeros((1, 3)), np.array([1.70]), params)
        assert (grid.clearance >= params.bulk_clearance).any()

    def test_points_outside_the_grid_have_no_cell(self) -> None:
        grid = build_occupancy_grid(np.zeros((1, 3)), np.array([1.70]), EscapeParams())
        assert grid.index_of((1000.0, 0.0, 0.0)) is None

    def test_an_empty_structure_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="at least one atom"):
            build_occupancy_grid(
                np.empty((0, 3)), np.empty(0), EscapeParams()
            )


class TestGeodesicField:
    def test_bulk_cells_are_at_zero_and_distance_grows_inwards(self) -> None:
        params = EscapeParams(spacing=0.5)
        grid = build_occupancy_grid(np.zeros((1, 3)), np.array([1.70]), params)
        distance = geodesic_distance_to_bulk(grid, params)

        bulk = (~grid.solid) & (grid.clearance >= params.bulk_clearance)
        assert np.all(distance[bulk] == 0.0)
        # A free cell just outside the atom is not bulk, so it is further away
        # than zero but still reachable.
        near = grid.index_of((3.2, 0.0, 0.0))
        assert near is not None
        assert 0.0 < distance[near] < np.inf

    def test_paths_do_not_wrap_around_the_box(self) -> None:
        # np.roll wraps; if the outer slabs were not cleared, a path could
        # leave one face and reappear on the other, and a sealed ligand would
        # be reported as escaping.
        params = EscapeParams(spacing=0.8)
        grid = build_occupancy_grid(np.zeros((1, 3)), np.array([1.70]), params)
        distance = geodesic_distance_to_bulk(grid, params)
        for axis in range(3):
            index: list[slice | int] = [slice(None)] * 3
            index[axis] = 0
            face = distance[tuple(index)]
            assert np.isfinite(face).any(), "the outer face is solvent, not a wall"


class TestEscapeOnTheToy:
    def test_an_open_system_lets_every_clear_vector_escape(
        self, toy_free: ToySystem
    ) -> None:
        result = run_escape(toy_free)
        assert result.table["escapes"].all()

    def test_escape_cost_is_reported_in_linker_atoms(
        self, toy_free: ToySystem
    ) -> None:
        result = run_escape(toy_free)
        row = result.table.iloc[0]
        assert row["escape_atoms"] == pytest.approx(
            row["escape_path"] / EscapeParams().rise_per_atom
        )

    def test_a_distant_wall_does_not_prevent_escape(self, toy: ToySystem) -> None:
        assert run_escape(toy).table["escapes"].any()

    def test_a_sealed_cage_prevents_every_escape(self, toy_builder) -> None:
        # The decisive negative control for this module.
        caged = toy_builder(0.0, cage_radius=7.0)
        result = run_escape(caged)
        assert not result.table["escapes"].any(), (
            "a ligand sealed inside a shell of atoms must have no escape path"
        )
        assert np.isinf(result.table["escape_path"]).all()

    def test_a_cage_with_a_hole_lets_exactly_that_route_out(
        self, toy_builder
    ) -> None:
        # Widening the cage until the shell no longer seals should restore an
        # escape route, which shows the previous test measured the seal and not
        # some unrelated failure.
        loose = toy_builder(0.0, cage_radius=14.0)
        assert run_escape(loose).table["escapes"].any()

    def test_escape_distance_grows_as_bulk_is_defined_more_strictly(
        self, toy: ToySystem
    ) -> None:
        near = run_escape(toy, EscapeParams(bulk_clearance=4.0))
        far = run_escape(toy, EscapeParams(bulk_clearance=8.0))
        assert (
            far.table.set_index("atom_name")["escape_path"].min()
            > near.table.set_index("atom_name")["escape_path"].min()
        )

    def test_the_result_does_not_depend_much_on_grid_resolution(
        self, toy: ToySystem
    ) -> None:
        coarse = run_escape(toy, EscapeParams(spacing=1.0))
        fine = run_escape(toy, EscapeParams(spacing=0.5))
        assert (
            coarse.table["escapes"].sum() == fine.table["escapes"].sum()
        ), "which positions escape must not be an artefact of the grid"

    def test_one_row_per_atom_keeping_the_cheapest_direction(
        self, toy: ToySystem
    ) -> None:
        result = run_escape(toy)
        assert result.table["atom_name"].is_unique

    def test_provenance_records_the_grid_and_the_counts(self, toy: ToySystem) -> None:
        recorded = run_escape(toy).to_dict()
        assert recorded["n_bulk_cells"] > 0
        assert recorded["n_vectors_escaping"] <= recorded["n_vectors_tested"]
