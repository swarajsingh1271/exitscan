"""Neighbour residues, against distances that are exact by construction."""

from __future__ import annotations

import numpy as np
import pytest

from exitscan.config import ContactParams
from exitscan.contacts import compute_contacts

from .conftest import ToySystem
from .helpers import RING_RADIUS


class TestContacts:
    def test_one_row_per_ligand_atom(self, toy: ToySystem) -> None:
        contacts = compute_contacts(toy.systems.bound, toy.site, ContactParams())
        assert len(contacts) == toy.site.n_heavy_atoms
        assert contacts["atom_name"].is_unique

    def test_the_nearest_distance_is_the_geometric_one(self, toy_builder) -> None:
        # C4 sits at x = -RING_RADIUS and the wall plane is at x = wall_x, with
        # an atom at y = z = 0, so the distance is exactly the gap between them.
        wall_x = -6.0
        system = toy_builder(wall_x)
        contacts = compute_contacts(
            system.systems.bound, system.site, ContactParams(cutoff=10.0)
        ).set_index("atom_name")

        assert contacts.loc["C4", "nearest_distance"] == pytest.approx(
            -RING_RADIUS - wall_x, abs=1e-3
        )

    def test_the_cutoff_decides_which_residues_are_listed(self, toy_builder) -> None:
        system = toy_builder(-5.0)
        tight = compute_contacts(
            system.systems.bound, system.site, ContactParams(cutoff=3.7)
        ).set_index("atom_name")
        loose = compute_contacts(
            system.systems.bound, system.site, ContactParams(cutoff=8.0)
        ).set_index("atom_name")

        assert tight.loc["C4", "n_contact_residues"] >= 1
        assert loose.loc["C4", "n_contact_residues"] >= tight.loc[
            "C4", "n_contact_residues"
        ]
        assert tight.loc["C7", "n_contact_residues"] == 0, "the methyl faces away"

    def test_contact_residues_are_listed_closest_first(self, toy_builder) -> None:
        system = toy_builder(-5.0)
        contacts = compute_contacts(
            system.systems.bound, system.site, ContactParams(cutoff=9.0)
        ).set_index("atom_name")
        listed = contacts.loc["C4", "contact_residues"].split("; ")
        assert len(listed) == len(set(listed)), "each residue appears once"
        assert listed[0].startswith("ALA")

    def test_a_system_with_no_protein_gives_empty_columns(
        self, toy_free: ToySystem
    ) -> None:
        contacts = compute_contacts(
            toy_free.systems.bound, toy_free.site, ContactParams()
        )
        assert (contacts["contact_residues"] == "").all()
        assert contacts["nearest_distance"].isna().all()

    def test_distant_protein_produces_no_contacts_but_still_a_distance(
        self, toy: ToySystem
    ) -> None:
        contacts = compute_contacts(toy.systems.bound, toy.site, ContactParams())
        assert (contacts["n_contact_residues"] == 0).all()
        assert np.isfinite(contacts["nearest_distance"].to_numpy()).all()
