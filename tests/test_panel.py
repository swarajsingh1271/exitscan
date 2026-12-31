"""The experimental design itself: are the declared patterns well formed?

A panel entry is a claim about the literature plus a SMARTS pattern. A typo in
either would silently weaken or invalidate the validation step, so both are
checked here rather than discovered during a run.
"""

from __future__ import annotations

import pytest
from rdkit import Chem

from exitscan.config import ExperimentDesign
from exitscan.panel import PANEL


class TestPanelIntegrity:
    def test_every_member_has_a_unique_key(self) -> None:
        keys = [member.key for member in PANEL]
        assert len(keys) == len(set(keys))

    def test_the_panel_has_a_test_ligand_and_every_kind_of_control(self) -> None:
        roles = {member.role for member in PANEL}
        assert {"test", "positive_control", "negative_control"} <= roles
        assert sum(member.role == "test" for member in PANEL) == 1
        assert roles <= {"test", "positive_control", "reference", "negative_control"}

    @pytest.mark.parametrize("member", PANEL, ids=lambda m: m.key)
    def test_declared_smarts_patterns_compile(self, member) -> None:
        for pattern in member.known_attachment_smarts:
            assert Chem.MolFromSmarts(pattern) is not None, pattern

    @pytest.mark.parametrize("member", PANEL, ids=lambda m: m.key)
    def test_every_member_cites_its_source_and_states_an_expectation(
        self, member
    ) -> None:
        assert member.literature.strip()
        assert member.expected_verdict.strip()
        assert member.entry_ids

    @pytest.mark.parametrize("member", PANEL, ids=lambda m: m.key)
    def test_a_declared_group_comes_with_a_description(self, member) -> None:
        if member.known_attachment_smarts:
            assert member.known_attachment_description.strip()

    @pytest.mark.parametrize("member", PANEL, ids=lambda m: m.key)
    def test_the_evidence_status_is_one_of_the_defined_values(self, member) -> None:
        assert member.attachment_status in {
            "published",
            "unverified",
            "hypothesis",
            "none",
        }

    @pytest.mark.parametrize("member", PANEL, ids=lambda m: m.key)
    def test_a_published_annotation_names_the_sources_it_rests_on(self, member) -> None:
        # The whole validation rests on these, so a published claim with no
        # source recorded is a defect, not a style point.
        if member.attachment_status == "published":
            assert member.sources, f"{member.key} is published but cites nothing"
            assert all(source.startswith("10.") for source in member.sources)

    @pytest.mark.parametrize("member", PANEL, ids=lambda m: m.key)
    def test_only_published_annotations_count_as_known_answers(self, member) -> None:
        if member.attachment_status != "published":
            assert not member.has_known_answer

    def test_the_test_ligand_can_never_validate_itself(self) -> None:
        for member in PANEL:
            if member.role == "test":
                assert not member.has_known_answer

    def test_references_and_negative_controls_validate_nothing(self) -> None:
        for member in PANEL:
            if member.role in {"reference", "negative_control"}:
                assert not member.has_known_answer

    def test_every_positive_control_has_a_verified_answer(self) -> None:
        # A "positive control" with no verified attachment position would set
        # acceptance thresholds without validating anything.
        positives = [m for m in PANEL if m.role == "positive_control"]
        assert positives
        assert all(m.has_known_answer for m in positives)

    def test_the_validation_cut_is_strict_enough_to_mean_something(self) -> None:
        # A drug-sized ligand offers tens of substitutable positions, so a cut
        # anywhere near that number would be satisfied by chance.
        assert 1 <= ExperimentDesign().top_k <= 5


class TestPatternsMatchTheIntendedChemistry:
    @pytest.mark.parametrize(
        ("key", "smiles", "should_match"),
        [
            ("venetoclax", "C1CCOCC1", True),       # tetrahydropyran
            ("venetoclax", "C1CCCCC1", False),      # cyclohexane: no oxygen
            ("venetoclax", "c1ccccc1", False),      # benzene
            ("venetoclax", "C1COC1", False),        # oxetane: wrong ring size
            ("navitoclax", "C1COCCN1", True),       # morpholine
            ("navitoclax", "C1CCNCC1", False),      # piperidine: no oxygen
            ("navitoclax", "CC1(C)CCCCC1", True),   # gem-dimethyl in a ring
            ("navitoclax", "CC(C)CCCC", False),     # gem-dimethyl not in a ring
            ("sonrotoclax", "OC1(C)CCCCC1", True),  # methyl carbinol in a ring
            ("sonrotoclax", "OC1CCCCC1", False),    # secondary alcohol
            ("sonrotoclax", "OC(C)(C)C", False),    # tertiary alcohol, acyclic
        ],
    )
    def test_patterns_select_what_they_claim_to(
        self, key: str, smiles: str, should_match: bool
    ) -> None:
        member = next(m for m in PANEL if m.key == key)
        mol = Chem.MolFromSmiles(smiles)
        assert mol is not None
        matched = any(
            mol.HasSubstructMatch(Chem.MolFromSmarts(pattern))
            for pattern in member.known_attachment_smarts
        )
        assert matched is should_match, f"{key} vs {smiles}"
