"""The decision rule, and the whole study end to end on the synthetic entry."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

from exitscan.cli import main
from exitscan.config import ExperimentDesign, PipelineConfig, SasaParams
from exitscan.rcsb import RcsbClient
from exitscan.study import (
    SIGNIFICANCE,
    Verdict,
    decide,
    robustness,
    run_study,
    verdict_from_panel_row,
    write_study,
)

from .conftest import LIGAND_CODE, ToySystem
from .test_experiment import member


def facts(**overrides: float) -> dict[str, float]:
    """A validated method and a test ligand that clears everything."""
    base: dict[str, float] = {
        "ligand_method_p": 0.01,
        "ligand_method_hits": 5,
        "ligand_exposure_hits": 4,
        "rediscovered": 3,
        "attempted": 3,
        "n_test": 6,
        "test_separated": 6,
        "test_parity": 6,
    }
    base.update(overrides)
    return base


class TestDecide:
    def test_a_validated_method_and_a_clear_test_ligand_is_supported(self) -> None:
        verdict = decide(**facts())  # type: ignore[arg-type]
        assert verdict.label == "SUPPORTED"
        assert verdict.method_validated

    @pytest.mark.parametrize(
        ("separated", "parity", "label"),
        [
            (6, 3, "SUPPORTED"),  # exactly half clear parity is enough
            (6, 2, "PARTIALLY SUPPORTED"),  # just under half is not
            (5, 6, "PARTIALLY SUPPORTED"),  # one copy fails to separate
            (3, 0, "PARTIALLY SUPPORTED"),  # exactly half separate
            (2, 0, "NOT SUPPORTED"),
            (0, 0, "NOT SUPPORTED"),
        ],
    )
    def test_the_boundaries_of_each_verdict(
        self, separated: int, parity: int, label: str
    ) -> None:
        verdict = decide(**facts(test_separated=separated, test_parity=parity))  # type: ignore[arg-type]
        assert verdict.label == label

    def test_an_unenriched_method_says_nothing_about_the_test_ligand(self) -> None:
        # A perfect test ligand cannot rescue a method that failed its own check.
        verdict = decide(**facts(ligand_method_p=0.2))  # type: ignore[arg-type]
        assert verdict.label == "NOT VALIDATED"
        assert not verdict.method_validated
        assert "enriched" in verdict.reasons[0]

    def test_the_threshold_is_strict(self) -> None:
        assert decide(**facts(ligand_method_p=SIGNIFICANCE)).label == "NOT VALIDATED"  # type: ignore[arg-type]

    def test_doing_worse_than_exposure_alone_fails_validation(self) -> None:
        verdict = decide(**facts(ligand_method_hits=3, ligand_exposure_hits=4))  # type: ignore[arg-type]
        assert verdict.label == "NOT VALIDATED"
        assert "exposure" in " ".join(verdict.reasons)

    def test_tying_exposure_alone_is_allowed(self) -> None:
        verdict = decide(**facts(ligand_method_hits=4, ligand_exposure_hits=4))  # type: ignore[arg-type]
        assert verdict.method_validated

    def test_every_failed_check_is_reported(self) -> None:
        verdict = decide(
            **facts(ligand_method_p=0.5, ligand_method_hits=1, rediscovered=1)  # type: ignore[arg-type]
        )
        assert len(verdict.reasons) == 3

    def test_missing_rediscovery_fails_validation(self) -> None:
        assert decide(**facts(rediscovered=2)).label == "NOT VALIDATED"  # type: ignore[arg-type]

    def test_no_control_means_not_validated(self) -> None:
        verdict = decide(**facts(attempted=0, rediscovered=0))  # type: ignore[arg-type]
        assert verdict.label == "NOT VALIDATED"

    def test_no_test_copy_cannot_be_supported(self) -> None:
        verdict = decide(**facts(n_test=0, test_separated=0, test_parity=0))  # type: ignore[arg-type]
        assert verdict.label == "NOT SUPPORTED"

    def test_it_prints_its_reasons(self) -> None:
        assert "6/6" in str(decide(**facts()))  # type: ignore[arg-type]
        assert isinstance(decide(**facts()), Verdict)  # type: ignore[arg-type]


def panel_row(**overrides: float) -> pd.Series:
    base = {
        "variant": "x",
        "ligands_method_k": 5,
        "ligands_exposure_k": 4,
        "ligands_method_p": 0.01,
        "rediscovered_n": 3,
        "rediscovered_of": 3,
        "n_test": 6,
        "test_meets_separation": 6,
        "test_meets_parity": 6,
    }
    base.update(overrides)
    return pd.Series(base)


class TestRowVerdicts:
    def test_a_row_is_judged_by_the_same_rule_as_the_default_run(self) -> None:
        assert verdict_from_panel_row(panel_row()).label == "SUPPORTED"
        assert (
            verdict_from_panel_row(panel_row(test_meets_separation=2)).label
            == "NOT SUPPORTED"
        )
        assert (
            verdict_from_panel_row(panel_row(ligands_method_p=0.4)).label
            == "NOT VALIDATED"
        )

    def test_a_row_with_no_controls_is_not_validated(self) -> None:
        assert (
            verdict_from_panel_row(pd.Series({"variant": "x", "n_copies": 1})).label
            == "NOT VALIDATED"
        )

    def test_a_row_with_no_test_copies_cannot_be_supported(self) -> None:
        row = panel_row()
        row = row.drop(["n_test", "test_meets_separation", "test_meets_parity"])
        assert verdict_from_panel_row(row).label == "NOT SUPPORTED"

    def test_robustness_counts_agreement_among_the_other_settings(self) -> None:
        table = pd.DataFrame(
            [
                panel_row(variant="default"),
                panel_row(variant="a"),
                panel_row(variant="b", test_meets_separation=3),
                panel_row(variant="c", test_meets_separation=0),
                panel_row(variant="d"),
            ]
        )
        default = Verdict("SUPPORTED", True, ())
        spread = robustness(table, default)
        assert spread["variants"] == 4
        assert spread["agree_with_default"] == 2
        assert spread["counts"] == {
            "NOT SUPPORTED": 1,
            "PARTIALLY SUPPORTED": 1,
            "SUPPORTED": 2,
        }


@pytest.fixture
def setup(toy: ToySystem, tmp_path: Path):
    members = [
        member("test_lig", "test", "hypothesis"),
        member("pos_lig", "positive_control", "published"),
        member("neg_lig", "negative_control", "none", smarts=()),
    ]
    config = PipelineConfig(
        entry_id="TOY",
        ligand_code=LIGAND_CODE,
        cache_dir=toy.entry_path.parent,
        assembly_chains="all",
        sasa=SasaParams(n_points=192),
    )
    design = ExperimentDesign(noise_trials=2, permutation_draws=200)
    client = RcsbClient(toy.entry_path.parent, offline=True)
    return members, config, design, client


class TestRunStudy:
    def test_it_produces_every_table_and_a_verdict(self, setup) -> None:
        members, config, design, client = setup
        result = run_study(config, design, members=members, client=client)
        for name in (
            "panel_summary",
            "ligand_summary",
            "rediscovery",
            "enrichment",
            "permutation",
            "criteria",
            "judged_copies",
            "noise_trials",
            "noise_summary",
            "sensitivity",
        ):
            assert name in result.tables, name
            assert not result.tables[name].empty, name
        assert isinstance(result.verdict, Verdict)
        assert result.facts["attempted"] == 1

    def test_the_permutation_tests_cover_both_levels_and_every_selection(
        self, setup
    ) -> None:
        members, config, design, client = setup
        table = run_study(
            config, design, members=members, client=client, noise=False, sensitivity=False
        ).tables["permutation"]
        assert set(table["level"]) == {"entries", "ligands"}
        assert len(table) == 6
        assert (table["draws"] == 200).all()

    def test_the_verdict_reports_how_many_other_settings_agree(self, setup) -> None:
        members, config, design, client = setup
        result = run_study(config, design, members=members, client=client, noise=False)
        table = result.tables["sensitivity"]
        assert "verdict" in table.columns and len(table) == 15
        spread = result.facts["robustness"]
        assert spread["variants"] == 14
        assert 0 <= spread["agree_with_default"] <= 14
        assert "other parameter settings" in result.verdict.reasons[-1]

    def test_the_slow_parts_can_be_skipped(self, setup) -> None:
        members, config, design, client = setup
        result = run_study(
            config, design, members=members, client=client, noise=False, sensitivity=False
        )
        assert "noise_trials" not in result.tables
        assert "sensitivity" not in result.tables

    def test_a_panel_without_controls_is_not_validated_rather_than_a_crash(
        self, setup
    ) -> None:
        members, config, design, client = setup
        result = run_study(
            config, design, members=members[:1], client=client, noise=False, sensitivity=False
        )
        assert result.verdict.label == "NOT VALIDATED"
        assert "enrichment" not in result.tables

    def test_the_same_seed_gives_identical_tables(self, setup) -> None:
        members, config, design, client = setup
        kwargs = {"members": members, "client": client, "sensitivity": False}
        one = run_study(config, design, **kwargs)  # type: ignore[arg-type]
        two = run_study(config, design, **kwargs)  # type: ignore[arg-type]
        for name, table in one.tables.items():
            pd.testing.assert_frame_equal(table, two.tables[name], obj=name)

    def test_a_different_seed_changes_the_noise_but_not_the_unperturbed_result(
        self, setup
    ) -> None:
        members, config, design, client = setup
        one = run_study(config, design, members=members, client=client, sensitivity=False)
        two = run_study(
            config, replace(design, seed=7), members=members, client=client, sensitivity=False
        )
        pd.testing.assert_frame_equal(
            one.tables["panel_summary"], two.tables["panel_summary"]
        )
        assert set(one.tables["noise_trials"]["seed"]).isdisjoint(
            set(two.tables["noise_trials"]["seed"])
        )


class TestWriteStudy:
    def test_it_writes_every_table_and_a_readable_report(self, setup, tmp_path) -> None:
        members, config, design, client = setup
        result = run_study(
            config, design, members=members, client=client, sensitivity=False
        )
        written = write_study(result, tmp_path / "out")
        for name in result.tables:
            assert written[name].is_file()
        report = json.loads(written["report"].read_text())
        assert report["verdict"] == result.verdict.label
        assert report["design"]["seed"] == design.seed
        assert report["config"]["sasa"]["n_points"] == 192
        assert {"python", "numpy", "rdkit", "exitscan"} <= set(report["versions"])
        assert {p["key"] for p in report["panel"]} == {"test_lig", "pos_lig", "neg_lig"}

    def test_non_finite_numbers_are_written_as_null_not_invalid_json(
        self, setup, tmp_path
    ) -> None:
        members, config, design, client = setup
        result = run_study(
            config, design, members=members[:1], client=client, noise=False,
            sensitivity=False,
        )
        result.facts["joint"] = float("nan")
        path = write_study(result, tmp_path / "out")["report"]
        assert json.loads(path.read_text())["facts"]["joint"] is None


class TestReproducibility:
    def test_two_complete_studies_write_byte_identical_files(
        self, setup, tmp_path
    ) -> None:
        # Everything is included: the repeat trials, the permutation tests and the
        # whole-panel sensitivity analysis. Nothing may depend on time, order or
        # chance beyond the recorded seed.
        members, config, design, client = setup
        written = []
        for name in ("first", "second"):
            result = run_study(config, design, members=members, client=client)
            written.append(write_study(result, tmp_path / name))
        assert written[0].keys() == written[1].keys()
        assert {"noise_trials", "sensitivity", "permutation", "report"} <= set(written[0])
        for key in written[0]:
            assert written[0][key].read_bytes() == written[1][key].read_bytes(), key


class TestExperimentCommand:
    def test_the_command_is_wired_and_documents_its_defaults(self, capsys) -> None:
        with pytest.raises(SystemExit) as stop:
            main(["experiment", "--help"])
        assert stop.value.code == 0
        out = capsys.readouterr().out
        assert "--trials" in out and "--results-dir" in out

    def test_a_missing_cache_offline_fails_cleanly(self, tmp_path, capsys) -> None:
        # The default panel needs PDB files; offline with an empty cache every
        # copy is skipped and the study reports that it cannot validate.
        code = main(
            [
                "--offline",
                "--cache-dir",
                str(tmp_path / "empty"),
                "experiment",
                "--results-dir",
                str(tmp_path / "res"),
                "--skip-noise",
                "--skip-sensitivity",
                "--draws",
                "100",
            ]
        )
        assert code == 0
        assert "VERDICT: NOT VALIDATED" in capsys.readouterr().out

    def test_an_invalid_design_is_a_message_not_a_traceback(
        self, tmp_path, capsys
    ) -> None:
        code = main(
            ["--cache-dir", str(tmp_path), "experiment", "--draws", "5"]
        )
        assert code == 2
        assert "permutation_draws" in capsys.readouterr().err
