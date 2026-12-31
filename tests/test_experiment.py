"""Running a panel: the orchestration around the pipeline, offline.

The synthetic toluene entry is registered as three panel members (a verified
positive control, a negative control and a test ligand with only a hypothesis),
which exercises every branch that decides who may validate whom without
touching the network.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from exitscan.config import ExperimentDesign, PipelineConfig, SasaParams
from exitscan.experiment import (
    CopyResult,
    aggregate_by_ligand,
    enumerate_copies,
    evaluate_panel,
    locate_annotated_group,
    lysine_report,
    noise_trials,
    observation_from_copy,
    panel_sensitivity,
    run_panel,
    sensitivity_variants,
    summarise_noise,
    summarise_panel,
    validate_against_known_answers,
)
from exitscan.panel import PanelMember
from exitscan.rcsb import RcsbClient

from .conftest import LIGAND_CODE, ToySystem

METHYL = "[CH3]"


def member(key: str, role: str, status: str, smarts: tuple[str, ...] = (METHYL,)):
    return PanelMember(
        key=key,
        role=role,  # type: ignore[arg-type]
        ligand_code=LIGAND_CODE,
        entry_ids=("TOY",),
        common_name=key,
        target="toy",
        known_attachment_smarts=smarts,
        known_attachment_description="the methyl group" if smarts else "",
        attachment_status=status,  # type: ignore[arg-type]
        sources=("10.0000/example",) if status == "published" else (),
    )


@pytest.fixture
def members() -> list[PanelMember]:
    return [
        member("test_lig", "test", "hypothesis"),
        member("pos_lig", "positive_control", "published"),
        member("ref_lig", "reference", "unverified"),
        member("neg_lig", "negative_control", "none", smarts=()),
    ]


@pytest.fixture
def client(toy: ToySystem) -> RcsbClient:
    # The synthetic files are already named the way the cache names them.
    return RcsbClient(toy.entry_path.parent, offline=True)


@pytest.fixture
def config(toy: ToySystem) -> PipelineConfig:
    return PipelineConfig(
        entry_id="TOY",
        ligand_code=LIGAND_CODE,
        cache_dir=toy.entry_path.parent,
        assembly_chains="all",
        sasa=SasaParams(n_points=192),
    )


@pytest.fixture
def copies(config, members, client) -> list[CopyResult]:
    return run_panel(config, members=members, client=client)


def by_key(copies: list[CopyResult], key: str) -> CopyResult:
    return next(copy for copy in copies if copy.member.key == key)


class TestEnumerateAndRun:
    def test_every_member_yields_its_copy(self, members, client) -> None:
        found = enumerate_copies(members, client)
        assert [(m.key, entry) for m, entry, _ in found] == [
            (m.key, "TOY") for m in members
        ]

    def test_a_missing_entry_is_skipped_not_fatal(self, client) -> None:
        ghost = replace(member("ghost", "test", "none", ()), entry_ids=("NOPE",))
        real = member("real", "test", "none", ())
        found = enumerate_copies([ghost, real], client)
        assert [m.key for m, _, _ in found] == ["real"]

    def test_an_entry_without_the_ligand_is_skipped(self, client) -> None:
        wrong = replace(member("wrong", "test", "none", ()), ligand_code="ZZZ")
        assert enumerate_copies([wrong], client) == []

    def test_each_copy_is_analysed_with_identical_parameters(self, copies) -> None:
        # Same structure, same ligand, same parameters: every member must give
        # the same numbers, whatever role it plays.
        counts = {copy.summary_row()["n_viable"] for copy in copies}
        assert len(counts) == 1

    def test_the_resolution_is_nan_when_the_file_does_not_state_one(
        self, copies
    ) -> None:
        assert all(math.isnan(copy.resolution) for copy in copies)

    def test_an_unreadable_copy_is_skipped_with_a_warning(
        self, config, client, caplog
    ) -> None:
        # The ligand exists in the entry but not in the component library
        # naming, so the pipeline cannot run; the panel carries on without it.
        broken = replace(member("broken", "test", "none", ()), entry_ids=("TOY",))
        with caplog.at_level("WARNING"):
            results = run_panel(
                replace(config, cache_dir=config.cache_dir),
                members=[broken],
                client=RcsbClient(config.cache_dir / "does-not-exist", offline=True),
            )
        assert results == []
        assert "skipping" in caplog.text


class TestAnnotations:
    def test_the_group_is_found_by_chemistry_not_by_atom_name(self, copies) -> None:
        # Toluene's only CH3 is its methyl carbon, C7.
        assert by_key(copies, "pos_lig").annotated_atoms() == ["C7"]

    def test_only_a_published_annotation_counts_as_a_known_answer(
        self, copies
    ) -> None:
        assert by_key(copies, "pos_lig").known_attachment_atoms() == ["C7"]
        for key in ("test_lig", "ref_lig", "neg_lig"):
            assert by_key(copies, key).known_attachment_atoms() == []

    def test_a_hypothesis_is_still_located(self, copies) -> None:
        assert by_key(copies, "test_lig").annotated_atoms() == ["C7"]
        assert by_key(copies, "neg_lig").annotated_atoms() == []

    def test_an_invalid_pattern_is_reported_not_ignored(
        self, config, client
    ) -> None:
        bad = member("bad", "positive_control", "published", smarts=("[C(",))
        (copy,) = run_panel(config, members=[bad], client=client)
        with pytest.raises(ValueError, match="invalid SMARTS"):
            copy.annotated_atoms()


class TestObservation:
    def test_unverified_copies_cannot_become_observations(self, copies) -> None:
        for key in ("test_lig", "ref_lig", "neg_lig"):
            assert observation_from_copy(by_key(copies, key)) is None

    def test_a_verified_copy_carries_the_facts_the_statistics_need(
        self, copies
    ) -> None:
        observation = observation_from_copy(by_key(copies, "pos_lig"))
        assert observation is not None
        assert observation.known == frozenset({"C7"})
        assert observation.known_groups == (frozenset({"C7"}),)
        assert "C7" in observation.candidates
        assert set(observation.ranking) == set(observation.candidates)
        # The bond graph is symmetric and the methyl hangs off the ring carbon.
        graph = observation.adjacency
        assert graph["C7"] == ("C1",)
        assert all(a in graph[b] for a, bonded in graph.items() for b in bonded)
        assert observation.viable <= set(observation.candidates)

    def test_exposure_is_a_fraction_for_every_atom(self, copies) -> None:
        observation = observation_from_copy(by_key(copies, "pos_lig"))
        assert observation is not None
        assert all(0.0 <= v <= 1.0 for v in observation.exposure.values())


class TestTables:
    def test_validation_only_scores_verified_positive_controls(self, copies) -> None:
        table = validate_against_known_answers(copies, top_k=3)
        assert list(table["ligand"]) == ["pos_lig"]
        row = table.iloc[0]
        assert row["known_atoms"] == "C7"
        assert 0.0 < row["p_chance"] <= 1.0

    def test_a_verified_control_that_is_not_a_positive_control_is_not_scored(
        self, config, client
    ) -> None:
        odd = member("odd", "reference", "published")
        found = run_panel(config, members=[odd], client=client)
        assert validate_against_known_answers(found, top_k=3).empty

    def test_the_annotated_group_report_excludes_verified_answers(
        self, copies
    ) -> None:
        table = locate_annotated_group(copies)
        assert set(table["ligand"]) == {"test_lig", "ref_lig"}
        assert set(table["evidence"]) == {"hypothesis", "unverified"}
        row = table[table["ligand"] == "test_lig"].iloc[0]
        assert row["annotated_atoms"] == "C7"
        assert row["best_rank_of_annotated"] >= 1.0

    def test_the_summary_has_one_row_per_copy(self, copies) -> None:
        summary = summarise_panel(copies)
        assert len(summary) == len(copies)
        assert (summary["viable_fraction"].between(0.0, 1.0)).all()
        assert list(summary["role"]) == [c.member.role for c in copies]

    def test_an_empty_panel_gives_an_empty_summary(self) -> None:
        assert summarise_panel([]).empty
        assert aggregate_by_ligand(pd.DataFrame()).empty

    def test_the_spread_across_a_single_copy_is_unknown_not_zero(self, copies) -> None:
        aggregate = aggregate_by_ligand(summarise_panel(copies))
        assert aggregate["n_viable_std"].isna().all()
        assert set(aggregate["n_copies"]) == {1}

    def test_the_spread_across_two_copies_is_the_sample_spread(self) -> None:
        summary = pd.DataFrame(
            {
                "ligand": ["x", "x"],
                "role": ["test", "test"],
                "buried_fraction": [0.5, 0.5],
                "n_substitutable": [10, 10],
                "n_viable": [4.0, 6.0],
                "viable_fraction": [0.4, 0.6],
                "best_score": [1.0, 1.0],
                "best_exposure": [1.0, 1.0],
                "min_escape_atoms": [3.0, 5.0],
            }
        )
        row = aggregate_by_ligand(summary).iloc[0]
        assert row["n_viable_mean"] == pytest.approx(5.0)
        assert row["n_viable_std"] == pytest.approx(math.sqrt(2.0))
        assert row["n_viable_min"] == 4.0 and row["n_viable_max"] == 6.0


class TestLysineReport:
    def test_it_labels_rows_with_the_ligand_and_entry(
        self, toy_builder, tmp_path, members
    ) -> None:
        near = toy_builder(-4.0)
        config = PipelineConfig(
            entry_id="TOY",
            ligand_code=LIGAND_CODE,
            cache_dir=near.entry_path.parent,
            assembly_chains="all",
            sasa=SasaParams(n_points=192),
        )
        client = RcsbClient(near.entry_path.parent, offline=True)
        (copy,) = run_panel(config, members=members[1:2], client=client)
        table = lysine_report(copy)
        assert isinstance(table, pd.DataFrame)
        assert {"ligand", "entry"} <= set(table.columns)
        assert set(table["ligand"]) <= {"pos_lig"}


    def test_a_ligand_with_no_protein_beside_it_gets_no_report_not_a_crash(
        self, copies, caplog
    ) -> None:
        # The default toy wall is 9 A away, beyond the 5 A contact cutoff.
        with caplog.at_level("WARNING"):
            table = lysine_report(by_key(copies, "pos_lig"))
        assert table.empty
        assert "no lysine report" in caplog.text


class TestEvaluatePanel:
    def test_it_reports_enrichment_and_test_outcomes(self, copies) -> None:
        row = evaluate_panel(copies, ExperimentDesign())
        assert row["n_copies"] == len(copies)
        assert row["rediscovered"] in {"0/1", "1/1"}
        assert row["n_test"] == 1
        for key in (
            "entries_method_p",
            "ligands_exposure_p",
            "viable_fraction_parity_bar",
            "min_escape_atoms_separation_bar",
            "test_meets_parity",
            "test_meets_separation",
        ):
            assert key in row

    def test_it_degrades_gracefully_without_controls(
        self, config, client, members
    ) -> None:
        only_test = run_panel(config, members=members[:1], client=client)
        row = evaluate_panel(only_test, ExperimentDesign())
        assert row == {"n_copies": 1}

    def test_it_degrades_gracefully_on_nothing(self) -> None:
        assert evaluate_panel([], ExperimentDesign()) == {"n_copies": 0}


class TestSensitivity:
    def test_variants_are_distinct_and_the_default_is_first(self, config) -> None:
        variants = sensitivity_variants(config)
        labels = [label for label, _ in variants]
        assert labels[0] == "default" and variants[0][1] is config
        assert len(labels) == len(set(labels))
        # Every non-default variant really changes something.
        for label, variant in variants[1:]:
            assert variant != config, label

    def test_every_parameter_a_sceptic_could_question_is_varied(self, config) -> None:
        labels = " ".join(label for label, _ in sensitivity_variants(config))
        for name in (
            "clash_tolerance",
            "linker_radius",
            "grid_spacing",
            "bulk_clearance",
            "sasa_points",
            "weights",
        ):
            assert name in labels

    def test_the_whole_panel_is_rerun_for_each_variant(
        self, config, client, members
    ) -> None:
        variants = sensitivity_variants(config)[:2]
        table = panel_sensitivity(
            config, ExperimentDesign(), members=members, client=client, variants=variants
        )
        assert list(table["variant"]) == [label for label, _ in variants]
        assert (table["n_copies"] == len(members)).all()
        # Controls and test ligand are recomputed together, so the bars exist
        # in every row rather than being carried over from a default run.
        assert table["viable_fraction_parity_bar"].notna().all()


class TestNoiseTrials:
    DESIGN = ExperimentDesign(noise_trials=3, noise_scale=1.0)

    def test_one_row_per_copy_and_trial(self, config, client, members) -> None:
        table = noise_trials(config, self.DESIGN, members=members, client=client)
        assert len(table) == len(members) * 3
        assert sorted(set(table["trial"])) == [0, 1, 2]

    def test_seeds_are_unique_and_reproducible(self, config, client, members) -> None:
        first = noise_trials(config, self.DESIGN, members=members, client=client)
        second = noise_trials(config, self.DESIGN, members=members, client=client)
        assert first["seed"].is_unique
        pd.testing.assert_frame_equal(first, second)

    def test_a_different_master_seed_changes_every_trial_seed(
        self, config, client, members
    ) -> None:
        one = noise_trials(config, self.DESIGN, members=members, client=client)
        other = noise_trials(
            config, replace(self.DESIGN, seed=1), members=members, client=client
        )
        assert set(one["seed"]).isdisjoint(set(other["seed"]))

    def test_only_verified_controls_record_rediscovery(
        self, config, client, members
    ) -> None:
        table = noise_trials(config, self.DESIGN, members=members, client=client)
        verified = table[table["ligand"] == "pos_lig"]["rediscovered"]
        others = table[table["ligand"] != "pos_lig"]["rediscovered"]
        assert verified.isin([0.0, 1.0]).all()
        assert others.isna().all()

    def test_vanishing_noise_reproduces_the_unperturbed_answer(
        self, config, client, members
    ) -> None:
        # A design cannot ask for exactly zero noise (that would be repeating
        # one calculation and calling it trials), but a vanishing amount must
        # leave the answer where it was.
        quiet = replace(self.DESIGN, noise_scale=1e-9)
        table = noise_trials(config, quiet, members=members, client=client)
        baseline = summarise_panel(run_panel(config, members=members, client=client))
        for _, row in baseline.iterrows():
            trials = table[table["ligand"] == row["ligand"]]
            assert (trials["n_viable"] == row["n_viable"]).all()

    def test_the_summary_judges_trials_against_the_unperturbed_bars(
        self, config, client, members
    ) -> None:
        summary = summarise_panel(run_panel(config, members=members, client=client))
        trials = noise_trials(config, self.DESIGN, members=members, client=client)
        table = summarise_noise(trials, summary)
        assert len(table) == len(members)
        assert (table["trials"] == 3).all()
        assert table["rate_parity"].between(0.0, 1.0).all()
        assert table["rate_separated"].between(0.0, 1.0).all()
        assert np.isfinite(table["viable_fraction_mean"]).all()

    def test_an_empty_trial_table_summarises_to_nothing(self) -> None:
        assert summarise_noise(pd.DataFrame(), pd.DataFrame()).empty
