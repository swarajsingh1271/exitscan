"""Exit vector geometry, against distances worked out on paper.

The toy system is a flat toluene with a wall of carbon atoms in a plane at a
chosen x. C4's hydrogen points along -x, straight at that wall, so the distance
at which its probe is stopped follows from two van der Waals radii and the
clash tolerance and nothing else. Every expectation below is computed from the
parameters in force rather than recorded from a previous run.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from Bio.PDB.SASA import ATOMIC_RADII

from exitscan.config import ProbeParams
from exitscan.vectors import cone_directions, march_positions, scan_exit_vectors

from .conftest import ToySystem
from .helpers import RING_RADIUS


def clash_threshold(params: ProbeParams) -> float:
    """Centre-to-centre distance at which probe and wall carbon are touching."""
    return ATOMIC_RADII["C"] + params.probe_radius - params.clash_tolerance


def expected_depth_towards_wall(wall_x: float, params: ProbeParams) -> float:
    """Depth of C4's exit vector, derived from the geometry.

    C4 sits at x = -RING_RADIUS and its probe travels along -x, so the probe
    centre is at x = -RING_RADIUS - t. It clashes once that is within the
    threshold distance of the wall plane at x = wall_x. The depth is measured
    from the first linker atom, and the walk is sampled on a grid, so the answer
    is the last grid point before the clash.
    """
    t_clash = -RING_RADIUS - wall_x - clash_threshold(params)
    march = march_positions(params)
    clear = march[march <= t_clash]
    if clear.size == 0:
        return 0.0
    return float(clear[-1] - params.first_atom_distance)


class TestConeDirections:
    @pytest.mark.parametrize("half_angle", [5.0, 30.0, 60.0, 90.0])
    @pytest.mark.parametrize("count", [1, 7, 64, 257])
    def test_directions_are_unit_vectors_inside_the_cone(
        self, half_angle: float, count: int
    ) -> None:
        axis = np.array([0.3, -0.5, 0.81])
        axis /= np.linalg.norm(axis)

        directions = cone_directions(axis, half_angle, count)

        assert directions.shape == (count, 3)
        np.testing.assert_allclose(
            np.linalg.norm(directions, axis=1), 1.0, rtol=0, atol=1e-12
        )
        angles = np.degrees(np.arccos(np.clip(directions @ axis, -1.0, 1.0)))
        assert angles.max() <= half_angle + 1e-9

    def test_a_single_direction_is_close_to_the_axis(self) -> None:
        axis = np.array([0.0, 0.0, 1.0])
        direction = cone_directions(axis, 30.0, 1)[0]
        angle = math.degrees(math.acos(float(direction @ axis)))
        assert angle < 30.0

    def test_sampling_is_even_over_the_cap(self) -> None:
        # Even coverage of a spherical cap needs cos(theta) uniform, not theta.
        # If the spacing were linear in theta the mean of cos(theta) would be
        # noticeably higher than the analytic value below.
        half_angle = 60.0
        cos_max = math.cos(math.radians(half_angle))
        directions = cone_directions(np.array([1.0, 0.0, 0.0]), half_angle, 4096)
        mean_cos = float(directions[:, 0].mean())
        assert mean_cos == pytest.approx(0.5 * (1.0 + cos_max), abs=1e-3)

    def test_it_is_deterministic(self) -> None:
        axis = np.array([1.0, 1.0, 0.0])
        np.testing.assert_array_equal(
            cone_directions(axis, 25.0, 32), cone_directions(axis, 25.0, 32)
        )

    def test_the_axis_may_be_aligned_with_a_cardinal_direction(self) -> None:
        # The orthonormal frame is built with a cross product, which degenerates
        # if the helper vector is parallel to the axis.
        for axis in np.eye(3):
            directions = cone_directions(axis, 30.0, 16)
            assert np.isfinite(directions).all()

    @pytest.mark.parametrize("bad", [np.zeros(3)])
    def test_a_zero_axis_is_rejected(self, bad: np.ndarray) -> None:
        with pytest.raises(ValueError, match="zero vector"):
            cone_directions(bad, 30.0, 8)

    def test_a_non_positive_count_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="at least 1"):
            cone_directions(np.array([1.0, 0.0, 0.0]), 30.0, 0)


class TestMarchGrid:
    def test_the_grid_starts_at_the_first_atom_and_stays_inside_the_limit(
        self,
    ) -> None:
        params = ProbeParams(first_atom_distance=1.45, step=0.25, max_length=8.0)
        march = march_positions(params)
        assert march[0] == pytest.approx(params.first_atom_distance)
        assert march[-1] <= params.max_length + 1e-12
        np.testing.assert_allclose(np.diff(march), params.step, rtol=0, atol=1e-12)


class TestVectorsFound:
    def test_one_vector_per_hydrogen_and_none_for_substituted_carbons(
        self, toy: ToySystem
    ) -> None:
        scan = scan_exit_vectors(toy.graph, toy.systems.bound, toy.site, ProbeParams())

        per_atom = scan.table.set_index("atom_name")["n_vectors"].to_dict()
        assert "C1" not in per_atom, "the substituted ring carbon is not a candidate"
        assert per_atom["C7"] == 3, "the methyl offers three directions"
        assert all(per_atom[f"C{index}"] == 1 for index in range(2, 7))
        assert len(scan.vectors) == 8

    def test_directions_are_unit_vectors(self, toy: ToySystem) -> None:
        scan = scan_exit_vectors(toy.graph, toy.systems.bound, toy.site, ProbeParams())
        for vector in scan.vectors:
            assert np.linalg.norm(vector.direction) == pytest.approx(1.0, abs=1e-9)

    def test_ring_vectors_lie_in_the_ring_plane_and_point_outwards(
        self, toy: ToySystem
    ) -> None:
        scan = scan_exit_vectors(toy.graph, toy.systems.bound, toy.site, ProbeParams())
        for vector in scan.vectors:
            if vector.atom_name == "C7":
                continue
            assert abs(vector.direction[2]) < 0.02
            outward = np.asarray(vector.origin) / np.linalg.norm(vector.origin)
            assert float(np.dot(vector.direction, outward)) > 0.95


class TestDepthAgainstGeometry:
    @pytest.mark.parametrize("wall_x", [-9.0, -8.0, -7.0, -6.0])
    def test_depth_matches_the_analytic_value(self, toy_builder, wall_x: float) -> None:
        params = ProbeParams()
        system = toy_builder(wall_x)

        scan = scan_exit_vectors(system.graph, system.systems.bound, system.site, params)
        depth = scan.table.set_index("atom_name").loc["C4", "depth"]

        assert depth == pytest.approx(expected_depth_towards_wall(wall_x, params))

    def test_a_close_wall_blocks_the_first_linker_atom_outright(
        self, toy_builder
    ) -> None:
        params = ProbeParams()
        # Place the wall so that even the first probe position clashes.
        wall_x = -RING_RADIUS - params.first_atom_distance - clash_threshold(params) + 0.1
        system = toy_builder(wall_x)

        scan = scan_exit_vectors(system.graph, system.systems.bound, system.site, params)
        row = scan.table.set_index("atom_name").loc["C4"]

        assert row["depth"] == 0.0
        assert row["n_vectors_clear"] == 0
        assert row["blocked_by"].startswith("ALA")

    def test_vectors_pointing_away_are_unaffected_by_the_wall(
        self, toy_builder
    ) -> None:
        params = ProbeParams()
        system = toy_builder(-6.0)
        scan = scan_exit_vectors(system.graph, system.systems.bound, system.site, params)
        table = scan.table.set_index("atom_name")

        full_depth = float(march_positions(params)[-1] - params.first_atom_distance)
        for name in ("C2", "C6", "C7"):
            assert table.loc[name, "depth"] == pytest.approx(full_depth)
            assert table.loc[name, "depth_fraction"] == pytest.approx(1.0)
            assert table.loc[name, "blocked_by"] == ""

    def test_depth_increases_as_the_wall_recedes(self, toy_builder) -> None:
        params = ProbeParams()
        depths = [
            float(
                scan_exit_vectors(
                    (system := toy_builder(wall_x)).graph,
                    system.systems.bound,
                    system.site,
                    params,
                )
                .table.set_index("atom_name")
                .loc["C4", "depth"]
            )
            for wall_x in (-5.0, -6.0, -7.0, -8.0)
        ]
        assert depths == sorted(depths)
        assert depths[0] < depths[-1]

    def test_the_blocking_residue_is_named(self, toy_builder) -> None:
        system = toy_builder(-6.0)
        scan = scan_exit_vectors(
            system.graph, system.systems.bound, system.site, ProbeParams()
        )
        blocked = scan.table.set_index("atom_name").loc["C4", "blocked_by"]
        assert blocked.startswith("ALA A"), blocked
        assert ":" in blocked, "the blocking atom should be named too"

    def test_clash_tolerance_moves_the_wall_in_a_predictable_way(
        self, toy_builder
    ) -> None:
        system = toy_builder(-7.0)
        strict = ProbeParams(clash_tolerance=0.0)
        loose = ProbeParams(clash_tolerance=0.8)

        def depth_with(params: ProbeParams) -> float:
            return float(
                scan_exit_vectors(
                    system.graph, system.systems.bound, system.site, params
                )
                .table.set_index("atom_name")
                .loc["C4", "depth"]
            )

        assert depth_with(strict) == pytest.approx(
            expected_depth_towards_wall(-7.0, strict)
        )
        assert depth_with(loose) == pytest.approx(
            expected_depth_towards_wall(-7.0, loose)
        )
        assert depth_with(loose) > depth_with(strict)


class TestOpenness:
    def test_an_unobstructed_vector_is_fully_open(self, toy: ToySystem) -> None:
        scan = scan_exit_vectors(toy.graph, toy.systems.bound, toy.site, ProbeParams())
        assert (scan.table["openness"] == 1.0).all()

    def test_openness_falls_as_the_wall_approaches(self, toy_builder) -> None:
        params = ProbeParams()
        values = [
            float(
                scan_exit_vectors(
                    (system := toy_builder(wall_x)).graph,
                    system.systems.bound,
                    system.site,
                    params,
                )
                .table.set_index("atom_name")
                .loc["C4", "openness"]
            )
            for wall_x in (-5.0, -7.0, -9.0)
        ]
        assert values == sorted(values)
        assert values[0] < 1.0
        assert values[-1] == pytest.approx(1.0)

    def test_openness_is_a_fraction(self, toy_builder) -> None:
        system = toy_builder(-6.0)
        scan = scan_exit_vectors(
            system.graph, system.systems.bound, system.site, ProbeParams()
        )
        assert ((scan.table["openness"] >= 0.0) & (scan.table["openness"] <= 1.0)).all()


class TestSelfClash:
    def test_the_ligand_blocks_its_own_vectors(self, toy_free: ToySystem) -> None:
        # With no protein at all, a vector can still only be stopped by the rest
        # of the ligand. On flat toluene every outward vector is clear, which is
        # the control: if bonded neighbours were being counted as clashes, these
        # would all be zero.
        scan = scan_exit_vectors(
            toy_free.graph, toy_free.systems.bound, toy_free.site, ProbeParams()
        )
        assert (scan.table["depth"] > 0).all()
        assert (scan.table["blocked_by"] == "").all()


class TestDegraded:
    def test_no_vectors_without_a_valence_model(self, toy: ToySystem) -> None:
        broken = toy.graph
        object.__setattr__(broken, "sanitized", False)
        try:
            scan = scan_exit_vectors(
                broken, toy.systems.bound, toy.site, ProbeParams()
            )
        finally:
            object.__setattr__(broken, "sanitized", True)
        assert scan.hydrogens_available is False
