"""End-to-end check against a real entry: sonrotoclax bound to BCL-2.

Marked `network` and excluded from the default run. These assertions are
deliberately loose where the method is approximate and tight where it is not:
the composition of the ligand and the number of ring systems are facts and are
checked exactly, while surface areas are sampled quantities and are checked to
a stated tolerance.

The burial totals are not golden values recorded from this code. They were
produced independently, by a separate single-purpose script written before this
package existed, and agreeing with that is the point of the test. If the PDB
revises 8HOG they will move, and the right response is to look at the revision,
not to edit the numbers.
"""

from __future__ import annotations

import os
import urllib.error
from pathlib import Path

import pytest

from exitscan.config import PipelineConfig, SasaParams
from exitscan.pipeline import run
from exitscan.rcsb import RcsbClient, RcsbError

pytestmark = [pytest.mark.network, pytest.mark.slow]

ENTRY = "8HOG"
LIGAND = "98I"

# Independently reproduced: 1091.2 A^2 of surface in isolation, 386.4 A^2 still
# accessible in the complex, so 64.6% of the ligand is covered by BCL-2.
EXPECTED_FREE_AREA = 1091.2
EXPECTED_BOUND_AREA = 386.4
AREA_TOLERANCE = 0.01  # relative; Shrake-Rupley at 960 points is this stable

# C49 H59 N7 O7 S: 49 + 7 + 7 + 1 heavy atoms.
EXPECTED_HEAVY_ATOMS = 64

# The exit positions that matter chemically: the solvent-facing edge of the
# azaspiro and pyrrolidine systems, which is where a linker would be attached.
EXPECTED_TOP_ATOMS = {"CBV", "CBZ", "CCA"}


@pytest.fixture(scope="module")
def cache_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Reuse a cache across runs if one is configured, so the PDB is hit once."""
    configured = os.environ.get("EXITSCAN_TEST_CACHE")
    if configured:
        return Path(configured).expanduser()
    local = Path(".exitscan_cache")
    return local if local.is_dir() else tmp_path_factory.mktemp("rcsb")


@pytest.fixture(scope="module")
def result(cache_dir: Path):
    config = PipelineConfig(
        entry_id=ENTRY,
        ligand_code=LIGAND,
        cache_dir=cache_dir,
        sasa=SasaParams(n_points=960),
    )
    try:
        return run(config, client=RcsbClient(cache_dir))
    except (RcsbError, urllib.error.URLError) as error:
        pytest.skip(f"the PDB could not be reached: {error}")


class TestComposition:
    def test_the_ligand_is_fully_modelled(self, result) -> None:
        assert result.graph.n_heavy_atoms == EXPECTED_HEAVY_ATOMS
        assert result.graph.missing_from_structure == ()
        assert result.graph.extra_in_structure == ()
        assert result.graph.sanitized is True

    def test_the_formula_matches_the_graph(self, result) -> None:
        assert result.graph.definition.formula.replace(" ", "") == "C49H59N7O7S"
        counts: dict[str, int] = {}
        for atom in result.graph.mol.GetAtoms():
            counts[atom.GetSymbol()] = counts.get(atom.GetSymbol(), 0) + 1
        assert counts == {"C": 49, "N": 7, "O": 7, "S": 1}

    def test_solvent_was_stripped_and_counted(self, result) -> None:
        assert result.systems.removed_solvent > 0
        assert result.systems.chains_included == ("A",)


class TestBurial:
    def test_the_surface_totals_reproduce_the_independent_calculation(
        self, result
    ) -> None:
        assert result.sasa.free_total == pytest.approx(
            EXPECTED_FREE_AREA, rel=AREA_TOLERANCE
        )
        assert result.sasa.bound_total == pytest.approx(
            EXPECTED_BOUND_AREA, rel=AREA_TOLERANCE
        )

    def test_about_two_thirds_of_the_ligand_is_buried(self, result) -> None:
        assert 0.60 < result.sasa.buried_fraction < 0.70

    def test_two_atoms_are_buried_by_the_ligand_itself(self, result) -> None:
        # Quaternary centres with no surface of their own even in isolation;
        # their exposure must be undefined rather than zero.
        self_buried = result.atoms.loc[result.atoms["self_buried"], "atom_name"]
        assert set(self_buried) == {"CBI", "CBS"}
        assert result.atoms.loc[
            result.atoms["self_buried"], "exit_score"
        ].isna().all()


class TestFragments:
    def test_the_ring_systems_are_found(self, result) -> None:
        # Seven independent ring systems, with the fused pyrrolopyridine and
        # the azaspiro nonane each collapsed into one.
        assert len(result.fragment_set) == 7
        labels = [fragment.label for fragment in result.fragment_set]
        assert any("fused 6+5" in label for label in labels), labels
        assert any("fused 6+4" in label for label in labels), labels
        assert sum("5-ring with N" in label for label in labels) >= 1

    def test_fragment_areas_sum_to_the_whole(self, result) -> None:
        assert result.fragments["sasa_free"].sum() == pytest.approx(
            result.sasa.free_total, rel=1e-9
        )
        assert result.fragments["sasa_bound"].sum() == pytest.approx(
            result.sasa.bound_total, rel=1e-9
        )

    def test_every_atom_belongs_to_exactly_one_fragment(self, result) -> None:
        assert result.fragments["n_atoms"].sum() == EXPECTED_HEAVY_ATOMS


class TestExitPositions:
    def test_the_solvent_facing_positions_rank_at_the_top(self, result) -> None:
        top = set(result.ranked.head(5)["atom_name"])
        assert top >= EXPECTED_TOP_ATOMS, sorted(top)

    def test_the_best_positions_are_both_exposed_and_have_room(
        self, result
    ) -> None:
        best = result.ranked.iloc[0]
        assert best["exposed_fraction"] > 0.8
        assert best["depth"] > 3.0
        assert best["openness"] > 0.8

    def test_deeply_buried_positions_are_not_proposed(self, result) -> None:
        # The parts of the molecule that sit in the P2 and P4 pockets must not
        # appear as candidates with any depth at all.
        buried = result.atoms[result.atoms["buried_fraction"] > 0.98]
        assert not buried.empty
        assert (buried["depth"].fillna(0.0) < 1.0).all()

    def test_a_blocked_position_names_what_blocks_it(self, result) -> None:
        blocked = result.atoms[
            result.atoms["is_candidate"] & (result.atoms["depth"] == 0.0)
        ]
        assert not blocked.empty
        assert (blocked["blocked_by"].str.len() > 0).all()

    def test_every_atom_is_accounted_for(self, result) -> None:
        assert len(result.atoms) == EXPECTED_HEAVY_ATOMS
        unexplained = result.atoms[
            ~result.atoms["is_candidate"] & (result.atoms["excluded_because"] == "")
        ]
        assert unexplained.empty


class TestReproducibility:
    def test_a_second_run_from_the_cache_is_identical(self, cache_dir: Path) -> None:
        import pandas as pd

        config = PipelineConfig(
            entry_id=ENTRY,
            ligand_code=LIGAND,
            cache_dir=cache_dir,
            sasa=SasaParams(n_points=480),
        )
        offline = RcsbClient(cache_dir, offline=True)
        try:
            first = run(config, client=offline).atoms
        except RcsbError:
            pytest.skip("inputs are not cached")
        pd.testing.assert_frame_equal(first, run(config, client=offline).atoms)
