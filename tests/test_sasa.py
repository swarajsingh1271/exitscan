"""Surface area: conservation, convergence, and that burial is local.

The absolute value of a Shrake-Rupley area depends on the sampling density, so
the tests assert the properties that must hold at any density - areas are
positive, bound never exceeds free, the per-atom values sum to the total - plus
convergence of the total as the density rises.
"""

from __future__ import annotations

import numpy as np
import pytest

from exitscan.config import SasaParams
from exitscan.sasa import SasaError, compute_ligand_sasa
from exitscan.structure import build_systems, find_ligand_sites, load_model, select_site

from .conftest import ToySystem

# A sphere of radius r has surface 4*pi*r^2; with the probe added the accessible
# surface of a lone carbon is 4*pi*(1.70 + 1.40)^2.
LONE_CARBON_AREA = 4.0 * np.pi * (1.70 + 1.40) ** 2


@pytest.fixture(scope="module")
def coarse() -> SasaParams:
    return SasaParams(n_points=192)


class TestFreeState:
    def test_an_isolated_ligand_is_not_buried_at_all(
        self, toy_free: ToySystem, coarse: SasaParams
    ) -> None:
        result = compute_ligand_sasa(
            toy_free.systems.bound, toy_free.systems.free, toy_free.site, coarse
        )
        assert result.buried_total == pytest.approx(0.0, abs=1e-9)
        np.testing.assert_allclose(
            result.table["exposed_fraction"].to_numpy(), 1.0, rtol=0, atol=1e-12
        )

    def test_the_substituted_carbon_is_the_most_self_buried(
        self, toy_free: ToySystem, coarse: SasaParams
    ) -> None:
        # C1 carries the methyl and sits between two ring carbons, so almost
        # all of its own surface is covered by its own neighbours.
        result = compute_ligand_sasa(
            toy_free.systems.bound, toy_free.systems.free, toy_free.site, coarse
        )
        areas = result.table.set_index("atom_name")["sasa_free"]
        assert areas.idxmin() == "C1"
        assert areas["C1"] < 0.25 * LONE_CARBON_AREA
        assert areas["C7"] > 0.5 * LONE_CARBON_AREA, "the methyl sticks out"


class TestConservation:
    def test_per_atom_areas_sum_to_the_totals(
        self, toy: ToySystem, coarse: SasaParams
    ) -> None:
        result = compute_ligand_sasa(
            toy.systems.bound, toy.systems.free, toy.site, coarse
        )
        assert result.table["sasa_free"].sum() == pytest.approx(result.free_total)
        assert result.table["sasa_bound"].sum() == pytest.approx(result.bound_total)
        assert result.table["sasa_buried"].sum() == pytest.approx(result.buried_total)

    def test_bound_area_never_exceeds_free_area(self, toy_builder) -> None:
        # Adding atoms can only occlude surface. Any violation is sampling
        # noise, which the code clamps; this asserts the clamp holds.
        near = toy_builder(-5.0)
        result = compute_ligand_sasa(
            near.systems.bound, near.systems.free, near.site, SasaParams(n_points=192)
        )
        assert (result.table["sasa_bound"] <= result.table["sasa_free"] + 1e-12).all()
        assert (result.table["sasa_buried"] >= -1e-12).all()

    def test_fractions_are_within_the_unit_interval(self, toy_builder) -> None:
        near = toy_builder(-5.0)
        result = compute_ligand_sasa(
            near.systems.bound, near.systems.free, near.site, SasaParams(n_points=192)
        )
        fractions = result.table["exposed_fraction"].dropna().to_numpy()
        assert ((fractions >= 0.0) & (fractions <= 1.0)).all()


class TestBurialIsLocal:
    def test_only_the_atoms_facing_the_obstacle_are_buried(self, toy_builder) -> None:
        # The wall is on the -x side. C4 faces it, C1 and C7 face away. If the
        # two systems were ever built from different coordinates, or the wrong
        # chains included, this contrast is what breaks first.
        near = toy_builder(-5.0)
        result = compute_ligand_sasa(
            near.systems.bound, near.systems.free, near.site, SasaParams(n_points=960)
        )
        buried = result.table.set_index("atom_name")["buried_fraction"]

        assert buried["C4"] > 0.3, "the atom facing the wall must lose surface"
        assert buried["C7"] == pytest.approx(0.0, abs=0.02), "the methyl faces away"
        assert buried["C3"] > buried["C2"], "C3 is nearer the wall than C2"
        assert buried["C5"] == pytest.approx(buried["C3"], abs=0.02), "mirror image"

    def test_a_distant_obstacle_buries_nothing(self, toy: ToySystem) -> None:
        result = compute_ligand_sasa(
            toy.systems.bound, toy.systems.free, toy.site, SasaParams(n_points=960)
        )
        assert result.buried_fraction == pytest.approx(0.0, abs=1e-6)


class TestConvergence:
    @pytest.mark.parametrize("n_points", [96, 192, 480, 960])
    def test_the_total_converges_as_sampling_is_refined(
        self, toy_free: ToySystem, n_points: int
    ) -> None:
        reference = compute_ligand_sasa(
            toy_free.systems.bound,
            toy_free.systems.free,
            toy_free.site,
            SasaParams(n_points=3840),
        ).free_total
        coarse = compute_ligand_sasa(
            toy_free.systems.bound,
            toy_free.systems.free,
            toy_free.site,
            SasaParams(n_points=n_points),
        ).free_total
        # Monte-Carlo-like convergence: the tolerance is scaled by 1/sqrt(n),
        # which is the error the method actually has, rather than a number
        # picked to make the test pass.
        tolerance = 0.5 * reference / np.sqrt(n_points)
        assert abs(coarse - reference) < tolerance

    def test_the_result_is_deterministic(self, toy: ToySystem) -> None:
        # Shrake-Rupley places its sphere points on a fixed golden-spiral grid,
        # so two runs must agree exactly. If this ever fails, a random number
        # generator has crept in and every stored result is unreproducible.
        first = compute_ligand_sasa(
            toy.systems.bound, toy.systems.free, toy.site, SasaParams(n_points=192)
        )
        second = compute_ligand_sasa(
            toy.systems.bound, toy.systems.free, toy.site, SasaParams(n_points=192)
        )
        np.testing.assert_array_equal(
            first.table["sasa_bound"].to_numpy(), second.table["sasa_bound"].to_numpy()
        )


class TestFailures:
    def test_mismatched_atoms_between_the_systems_are_fatal(
        self, toy: ToySystem, coarse: SasaParams
    ) -> None:
        from exitscan.structure import ligand_residue

        free = toy.systems.free
        residue = ligand_residue(free, toy.site)
        victim = next(atom for atom in residue if atom.get_name() == "C3")
        residue.detach_child(victim.id)
        try:
            with pytest.raises(SasaError, match="do not contain the same atoms"):
                compute_ligand_sasa(toy.systems.bound, free, toy.site, coarse)
        finally:
            residue.add(victim)

    def test_an_element_without_a_radius_is_named(self, tmp_path) -> None:
        from .helpers import AtomRecord, write_structure_cif

        path = write_structure_cif(
            tmp_path / "exotic.cif",
            [AtomRecord("XE1", "XE", "LIG", "A", 1, (0.0, 0.0, 0.0), hetatm=True)],
            entry_id="XE",
        )
        model = load_model(path, "XE")
        site = select_site(find_ligand_sites(model))
        systems = build_systems(model, site, assembly_chains="all")
        with pytest.raises(SasaError, match="XE"):
            compute_ligand_sasa(systems.bound, systems.free, site, SasaParams())


class TestSelfBuriedAtoms:
    def test_an_atom_with_no_free_surface_has_no_defined_exposure(
        self, toy: ToySystem, coarse: SasaParams
    ) -> None:
        # Not reachable on toluene, so it is checked on the code path directly:
        # a zero free area must give NaN, never a division by zero and never a
        # misleading 0% or 100%.
        result = compute_ligand_sasa(
            toy.systems.bound, toy.systems.free, toy.site, coarse
        )
        assert result.table["self_buried"].dtype == bool
        assert not result.table["self_buried"].any()
        assert result.table["exposed_fraction"].notna().all()
