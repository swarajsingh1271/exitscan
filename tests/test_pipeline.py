"""The pipeline end to end on the synthetic entry, and the command line.

Nothing here touches the network: both input files are passed as local paths
and the client is constructed offline, which is also the exact recipe for
reproducing an archived run.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from exitscan.cli import main
from exitscan.config import PipelineConfig
from exitscan.pipeline import list_components, run
from exitscan.rcsb import RcsbClient
from exitscan.report import render_markdown, write_run

from .conftest import LIGAND_CODE, ToySystem


@pytest.fixture
def offline_client(tmp_path: Path) -> RcsbClient:
    return RcsbClient(tmp_path / "cache", offline=True)


@pytest.fixture
def result(toy: ToySystem, toy_config: PipelineConfig, offline_client: RcsbClient):
    return run(
        toy_config,
        client=offline_client,
        entry_path=toy.entry_path,
        component_path=toy.component_path,
    )


class TestRunRequiresAnEntry:
    def test_a_template_config_cannot_be_run(self, tmp_path: Path) -> None:
        client = RcsbClient(tmp_path / "cache", offline=True)
        with pytest.raises(ValueError, match="no entry_id"):
            run(PipelineConfig(cache_dir=tmp_path / "cache"), client=client)

    def test_a_template_config_cannot_list_components(self, tmp_path: Path) -> None:
        client = RcsbClient(tmp_path / "cache", offline=True)
        with pytest.raises(ValueError, match="no entry_id"):
            list_components(PipelineConfig(cache_dir=tmp_path / "cache"), client=client)


class TestRun:
    def test_it_produces_a_row_for_every_atom_and_a_ranking(self, result) -> None:
        assert len(result.atoms) == result.graph.n_heavy_atoms
        assert not result.ranked.empty
        assert len(result.fragments) == len(result.fragment_set)

    def test_local_files_are_used_without_any_network_access(
        self, result, offline_client: RcsbClient
    ) -> None:
        # The client is offline, so the run completing at all proves it never
        # tried to download anything.
        assert result.provenance["inputs"]["entry"]["source"].startswith("local:")
        assert result.provenance["inputs"]["component"]["source"].startswith("local:")

    def test_areas_are_conserved_through_every_join(self, result) -> None:
        assert result.atoms["sasa_free"].sum() == pytest.approx(result.sasa.free_total)
        assert result.atoms["sasa_bound"].sum() == pytest.approx(
            result.sasa.bound_total
        )

    def test_a_broken_join_is_caught(
        self, toy: ToySystem, toy_config: PipelineConfig, offline_client, monkeypatch
    ) -> None:
        # Simulate a duplicated row appearing in the per-atom table. The run
        # must stop rather than report a burial total that is twice too large.
        import exitscan.pipeline as pipeline

        original = pipeline.build_atom_table

        def duplicating(*args, **kwargs):
            table = original(*args, **kwargs)
            return pd.concat([table, table.head(1)], ignore_index=True)

        monkeypatch.setattr(pipeline, "build_atom_table", duplicating)
        with pytest.raises(AssertionError, match="not one to one"):
            run(
                toy_config,
                client=offline_client,
                entry_path=toy.entry_path,
                component_path=toy.component_path,
            )

    def test_provenance_records_everything_needed_to_repeat_the_run(
        self, result
    ) -> None:
        provenance = result.provenance
        assert set(provenance) >= {
            "generated_at",
            "versions",
            "config",
            "inputs",
            "selection",
            "ligand",
            "sasa",
            "vectors",
            "fragments",
        }
        assert {"exitscan", "python", "biopython", "rdkit", "numpy", "pandas"} <= set(
            provenance["versions"]
        )
        assert len(provenance["inputs"]["entry"]["sha256"]) == 64
        assert provenance["config"]["sasa"]["n_points"] == 192

    def test_the_run_is_reproducible(
        self, toy: ToySystem, toy_config: PipelineConfig, offline_client
    ) -> None:
        def once() -> pd.DataFrame:
            return run(
                toy_config,
                client=offline_client,
                entry_path=toy.entry_path,
                component_path=toy.component_path,
            ).atoms

        pd.testing.assert_frame_equal(once(), once())

    def test_the_summary_mentions_the_ligand_and_the_burial(self, result) -> None:
        text = "\n".join(result.summary_lines())
        assert LIGAND_CODE in text
        assert "buried" in text


class TestComponentListing:
    def test_it_lists_components_without_choosing_one(
        self, toy: ToySystem, tmp_path: Path
    ) -> None:
        client = RcsbClient(tmp_path / "cache", offline=True)
        client.adopt(toy.entry_path, filename="TOY.cif")
        sites, entry_file = list_components(
            PipelineConfig(entry_id="TOY", cache_dir=tmp_path / "cache"), client=client
        )
        assert entry_file.from_cache is True
        assert [site.resname for site in sites] == [LIGAND_CODE, "EDO"]


class TestReports:
    def test_every_output_file_is_written(self, result, tmp_path: Path) -> None:
        written = write_run(result, tmp_path / "out")
        assert set(written) == {
            "atoms",
            "fragments",
            "ranked",
            "vectors",
            "provenance",
            "report",
        }
        for path in written.values():
            assert path.is_file() and path.stat().st_size > 0

    def test_file_names_carry_the_entry_and_ligand(self, result, tmp_path: Path) -> None:
        written = write_run(result, tmp_path / "out")
        assert written["atoms"].name.startswith(f"TOY_{LIGAND_CODE}")

    def test_the_csv_round_trips(self, result, tmp_path: Path) -> None:
        written = write_run(result, tmp_path / "out")
        reloaded = pd.read_csv(written["atoms"])
        assert len(reloaded) == len(result.atoms)
        assert set(reloaded["atom_name"]) == set(result.atoms["atom_name"])

    def test_the_provenance_json_parses(self, result, tmp_path: Path) -> None:
        written = write_run(result, tmp_path / "out")
        parsed = json.loads(written["provenance"].read_text())
        assert parsed["config"]["entry_id"] == "TOY"

    def test_the_markdown_states_the_numbers_and_how_to_repeat_the_run(
        self, result
    ) -> None:
        text = render_markdown(result)
        assert "## Burial of the whole ligand" in text
        assert "exitscan run TOY" in text
        assert result.provenance["inputs"]["entry"]["sha256"][:16] in text

    def test_the_markdown_survives_having_no_candidates(self, result) -> None:
        stripped = result
        original = stripped.ranked
        stripped.ranked = original.iloc[0:0]
        try:
            text = render_markdown(stripped)
            assert "No position on this ligand" in text
        finally:
            stripped.ranked = original


class TestCommandLine:
    def _argv(self, toy: ToySystem, tmp_path: Path, *extra: str) -> list[str]:
        return [
            "--offline",
            "--cache-dir",
            str(tmp_path / "cache"),
            "run",
            "TOY",
            "--ligand",
            LIGAND_CODE,
            "--assembly",
            "all",
            "--entry-file",
            str(toy.entry_path),
            "--component-file",
            str(toy.component_path),
            "--output-dir",
            str(tmp_path / "out"),
            "--sasa-points",
            "192",
            *extra,
        ]

    def test_run_exits_zero_and_writes_results(
        self, toy: ToySystem, tmp_path: Path, capsys
    ) -> None:
        assert main(self._argv(toy, tmp_path)) == 0
        printed = capsys.readouterr().out
        assert LIGAND_CODE in printed
        assert (tmp_path / "out").is_dir()
        assert list((tmp_path / "out").glob("*.csv"))

    def test_no_write_leaves_the_disk_alone(
        self, toy: ToySystem, tmp_path: Path, capsys
    ) -> None:
        assert main(self._argv(toy, tmp_path, "--no-write")) == 0
        assert not (tmp_path / "out").exists()

    def test_components_lists_what_is_bound(
        self, toy: ToySystem, tmp_path: Path, capsys
    ) -> None:
        cache = tmp_path / "cache"
        RcsbClient(cache, offline=True).adopt(toy.entry_path, filename="TOY.cif")
        code = main(["--offline", "--cache-dir", str(cache), "components", "TOY"])
        printed = capsys.readouterr().out
        assert code == 0
        assert LIGAND_CODE in printed and "EDO" in printed

    def test_a_missing_cached_file_is_an_error_not_a_traceback(
        self, tmp_path: Path, capsys
    ) -> None:
        code = main(
            ["--offline", "--cache-dir", str(tmp_path / "empty"), "components", "9XYZ"]
        )
        assert code == 2

    def test_an_unknown_ligand_is_an_error_not_a_traceback(
        self, toy: ToySystem, tmp_path: Path
    ) -> None:
        argv = self._argv(toy, tmp_path)
        argv[argv.index(LIGAND_CODE)] = "ZZZ"
        assert main(argv) == 2

    @pytest.mark.parametrize(
        "bad", [["--probe-radius", "0"], ["--max-length", "-1"], ["--cone-angle", "0"]]
    )
    def test_invalid_numeric_flags_are_rejected_by_the_parser(
        self, toy: ToySystem, tmp_path: Path, bad: list[str]
    ) -> None:
        with pytest.raises(SystemExit) as exit_info:
            main(self._argv(toy, tmp_path, *bad))
        assert exit_info.value.code == 2

    def test_help_mentions_both_subcommands(self, capsys) -> None:
        with pytest.raises(SystemExit):
            main(["--help"])
        printed = capsys.readouterr().out
        assert "components" in printed and "run" in printed
