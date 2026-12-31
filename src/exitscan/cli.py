"""Command line entry point.

Three subcommands, because there are three questions:

    exitscan components 8HOG        what is bound to this structure?
    exitscan run 8HOG --ligand 98I  where can a linker leave this ligand?
    exitscan experiment             does the answer hold up against controls?

Every parameter that changes a number is exposed as a flag with the default
shown in ``--help``, and every run prints the command needed to repeat it.
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from . import __version__
from .chemistry import ChemistryError
from .config import (
    ContactParams,
    ExperimentDesign,
    PipelineConfig,
    ProbeParams,
    SasaParams,
    ScoreWeights,
)
from .pipeline import list_components, run
from .rcsb import RcsbClient, RcsbError
from .report import write_run
from .sasa import SasaError
from .structure import StructureError
from .study import run_study, write_study

__all__ = ["build_parser", "main"]

LOGGER = logging.getLogger("exitscan")

_DEFAULT_SASA = SasaParams()
_DEFAULT_PROBE = ProbeParams()
_DEFAULT_CONTACTS = ContactParams()
_DEFAULT_WEIGHTS = ScoreWeights()


def _positive(name: str) -> Callable[[str], float]:
    def parse(text: str) -> float:
        value = float(text)
        if value <= 0.0:
            raise argparse.ArgumentTypeError(f"{name} must be positive, got {value}")
        return value

    return parse


def _non_negative(name: str) -> Callable[[str], float]:
    def parse(text: str) -> float:
        value = float(text)
        if value < 0.0:
            raise argparse.ArgumentTypeError(
                f"{name} must not be negative, got {value}"
            )
        return value

    return parse


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="exitscan",
        description=(
            "Find where a linker can be attached to a ligand without "
            "disturbing how it binds, from a protein-ligand co-crystal "
            "structure."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"exitscan {__version__}")
    parser.add_argument(
        "-v",
        "--verbose",
        action="count",
        default=0,
        help="-v for progress, -vv for debugging detail",
    )
    parser.add_argument(
        "--quiet", action="store_true", help="only report warnings and errors"
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(".exitscan_cache"),
        help="where downloaded PDB files are kept",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="never use the network; fail if an input is not already cached",
    )

    subcommands = parser.add_subparsers(dest="command", required=True)
    _add_experiment(subcommands)

    components = subcommands.add_parser(
        "components",
        help="list the non-solvent components of an entry, largest first",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    components.add_argument("entry", help="PDB entry id, e.g. 8HOG")
    components.add_argument(
        "--model-index", type=int, default=0, help="which model to read"
    )

    scan = subcommands.add_parser(
        "run",
        help="score every substitutable position on a bound ligand",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    scan.add_argument("entry", help="PDB entry id, e.g. 8HOG")
    scan.add_argument(
        "--ligand",
        default=None,
        help="component code, e.g. 98I. Defaults to the largest component",
    )
    scan.add_argument(
        "--chain", default=None, help="restrict to one copy of the ligand, by chain"
    )
    scan.add_argument(
        "--assembly",
        choices=("contacting", "selected", "all"),
        default="contacting",
        help=(
            "which polymer chains form the bound state: the ligand's own chain "
            "only, every chain that touches it, or all of them"
        ),
    )
    scan.add_argument("--model-index", type=int, default=0, help="which model to read")
    scan.add_argument(
        "--output-dir", type=Path, default=Path("results"), help="where to write results"
    )
    scan.add_argument(
        "--entry-file",
        type=Path,
        default=None,
        help="use this local mmCIF instead of downloading the entry",
    )
    scan.add_argument(
        "--component-file",
        type=Path,
        default=None,
        help="use this local chemical component definition instead of downloading it",
    )
    scan.add_argument("--no-write", action="store_true", help="print only, write nothing")
    scan.add_argument(
        "--top", type=int, default=15, help="how many ranked positions to print"
    )

    surface = scan.add_argument_group("surface area")
    surface.add_argument(
        "--probe-radius",
        type=_positive("--probe-radius"),
        default=_DEFAULT_SASA.probe_radius,
        help="radius of the solvent probe, in Angstrom",
    )
    surface.add_argument(
        "--sasa-points",
        type=int,
        default=_DEFAULT_SASA.n_points,
        help="sphere sampling points per atom",
    )

    geometry = scan.add_argument_group("linker geometry")
    geometry.add_argument(
        "--first-atom-distance",
        type=_positive("--first-atom-distance"),
        default=_DEFAULT_PROBE.first_atom_distance,
        help="where the first linker atom would sit, in Angstrom from its parent",
    )
    geometry.add_argument(
        "--max-length",
        type=_positive("--max-length"),
        default=_DEFAULT_PROBE.max_length,
        help="how far out to trace each exit vector",
    )
    geometry.add_argument(
        "--step",
        type=_positive("--step"),
        default=_DEFAULT_PROBE.step,
        help="spacing of probe positions along a vector",
    )
    geometry.add_argument(
        "--linker-radius",
        type=_positive("--linker-radius"),
        default=_DEFAULT_PROBE.probe_radius,
        help="radius of the probe sphere representing a linker atom",
    )
    geometry.add_argument(
        "--clash-tolerance",
        type=_non_negative("--clash-tolerance"),
        default=_DEFAULT_PROBE.clash_tolerance,
        help="allowance subtracted from each van der Waals contact distance",
    )
    geometry.add_argument(
        "--cone-angle",
        type=_positive("--cone-angle"),
        default=_DEFAULT_PROBE.cone_half_angle_deg,
        help="half angle of the cone sampled around each exit vector, in degrees",
    )
    geometry.add_argument(
        "--cone-directions",
        type=int,
        default=_DEFAULT_PROBE.cone_directions,
        help="how many directions to sample in that cone",
    )
    geometry.add_argument(
        "--contact-cutoff",
        type=_positive("--contact-cutoff"),
        default=_DEFAULT_CONTACTS.cutoff,
        help="distance within which a residue counts as a contact",
    )

    ranking = scan.add_argument_group("ranking")
    ranking.add_argument(
        "--weight-exposure",
        type=_non_negative("--weight-exposure"),
        default=_DEFAULT_WEIGHTS.exposure,
    )
    ranking.add_argument(
        "--weight-depth",
        type=_non_negative("--weight-depth"),
        default=_DEFAULT_WEIGHTS.depth,
    )
    ranking.add_argument(
        "--weight-openness",
        type=_non_negative("--weight-openness"),
        default=_DEFAULT_WEIGHTS.openness,
    )

    return parser


def _add_experiment(subcommands: Any) -> None:
    defaults = ExperimentDesign()
    experiment = subcommands.add_parser(
        "experiment",
        help="run the whole panel, the repeat trials and the sensitivity analysis",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    experiment.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results/experiment"),
        help="where every table and the report are written",
    )
    experiment.add_argument(
        "--trials",
        type=int,
        default=defaults.noise_trials,
        help="noise trials per ligand copy",
    )
    experiment.add_argument(
        "--noise-scale",
        type=_positive("--noise-scale"),
        default=defaults.noise_scale,
        help="multiplier on the displacement each B-factor implies",
    )
    experiment.add_argument(
        "--draws",
        type=int,
        default=defaults.permutation_draws,
        help="random groups drawn by each permutation test",
    )
    experiment.add_argument(
        "--seed", type=int, default=defaults.seed, help="master random seed"
    )
    experiment.add_argument(
        "--top-k",
        type=int,
        default=defaults.top_k,
        help="rank cut used for the rediscovery check",
    )
    experiment.add_argument("--skip-noise", action="store_true")
    experiment.add_argument("--skip-sensitivity", action="store_true")


def _run_experiment(args: argparse.Namespace) -> int:
    try:
        design = ExperimentDesign(
            top_k=args.top_k,
            noise_trials=args.trials,
            noise_scale=args.noise_scale,
            permutation_draws=args.draws,
            seed=args.seed,
        )
    except ValueError as error:
        LOGGER.error("%s", error)
        return 2
    config = PipelineConfig(entry_id="PLACEHOLDER", cache_dir=args.cache_dir)
    client = RcsbClient(config.cache_dir, offline=args.offline)
    result = run_study(
        config,
        design,
        client=client,
        noise=not args.skip_noise,
        sensitivity=not args.skip_sensitivity,
    )
    written = write_study(result, args.results_dir)
    with pd.option_context("display.width", 200, "display.max_columns", 40):
        for name in ("panel_summary", "rediscovery", "enrichment", "criteria"):
            table = result.tables.get(name)
            if table is not None and not table.empty:
                print(f"\n== {name} ==")
                print(table.round(4).to_string(index=False))
    print(f"\nVERDICT: {result.verdict}")
    print(f"{len(written)} files written to {args.results_dir}")
    return 0


def _configure_logging(verbose: int, quiet: bool) -> None:
    if quiet:
        level = logging.WARNING
    elif verbose >= 2:
        level = logging.DEBUG
    elif verbose == 1:
        level = logging.INFO
    else:
        level = logging.WARNING
    logging.basicConfig(
        level=level,
        format="%(levelname)-8s %(name)s: %(message)s",
        stream=sys.stderr,
        force=True,
    )


def _config_from_args(args: argparse.Namespace) -> PipelineConfig:
    return PipelineConfig(
        entry_id=args.entry,
        ligand_code=args.ligand,
        chain_id=args.chain,
        assembly_chains=args.assembly,
        model_index=args.model_index,
        cache_dir=args.cache_dir,
        output_dir=args.output_dir,
        sasa=SasaParams(
            probe_radius=args.probe_radius, n_points=args.sasa_points
        ),
        probe=ProbeParams(
            first_atom_distance=args.first_atom_distance,
            step=args.step,
            max_length=args.max_length,
            probe_radius=args.linker_radius,
            clash_tolerance=args.clash_tolerance,
            cone_half_angle_deg=args.cone_angle,
            cone_directions=args.cone_directions,
        ),
        contacts=ContactParams(cutoff=args.contact_cutoff),
        weights=ScoreWeights(
            exposure=args.weight_exposure,
            depth=args.weight_depth,
            openness=args.weight_openness,
        ),
    )


def _print_table(table: pd.DataFrame) -> None:
    with pd.option_context(
        "display.max_rows", None, "display.width", 200, "display.max_colwidth", 40
    ):
        print(table.to_string(index=False))


def _run_components(args: argparse.Namespace) -> int:
    config = PipelineConfig(
        entry_id=args.entry, cache_dir=args.cache_dir, model_index=args.model_index
    )
    client = RcsbClient(config.cache_dir, offline=args.offline)
    sites, entry_file = list_components(config, client=client)
    print(f"{config.entry_id}: {entry_file.path} ({entry_file.size_bytes} bytes)")
    if not sites:
        print("no non-solvent components are present")
        return 0
    table = pd.DataFrame(
        [
            {
                "component": site.resname,
                "chain": site.chain_id,
                "seq": site.seq_id,
                "atoms": site.n_atoms,
                "heavy_atoms": site.n_heavy_atoms,
                "elements": " ".join(site.elements),
            }
            for site in sites
        ]
    )
    _print_table(table)
    return 0


def _run_scan(args: argparse.Namespace) -> int:
    config = _config_from_args(args)
    client = RcsbClient(config.cache_dir, offline=args.offline)
    result = run(
        config,
        client=client,
        entry_path=args.entry_file,
        component_path=args.component_file,
    )

    for line in result.summary_lines():
        print(line)
    print()

    if result.ranked.empty:
        print("no substitutable position has any clash-free room")
    else:
        columns = [
            "rank",
            "atom_name",
            "fragment",
            "exit_score",
            "exposed_fraction",
            "depth",
            "openness",
            "n_vectors_clear",
            "n_vectors",
            "nearest_residue",
            "blocked_by",
        ]
        _print_table(result.ranked.head(args.top)[columns].round(3))

    if not args.no_write:
        written = write_run(result)
        print()
        for name, path in written.items():
            print(f"{name:<12} {path}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _configure_logging(args.verbose, args.quiet)

    handlers = {
        "components": _run_components,
        "run": _run_scan,
        "experiment": _run_experiment,
    }
    try:
        return handlers[args.command](args)
    except (RcsbError, StructureError, ChemistryError, SasaError) as error:
        # These are the failures a user can act on: a wrong identifier, a
        # structure without the component, an element with no radius. They get
        # a message, not a traceback.
        LOGGER.error("%s", error)
        return 2
    except KeyboardInterrupt:  # pragma: no cover - interactive only
        LOGGER.error("interrupted")
        return 130


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
