"""The run itself: inputs in, tables and a provenance record out.

Every step is a pure function of what came before it, so this module is only
sequencing and bookkeeping. The bookkeeping is the point: a result that cannot
be tied back to the exact files, parameters and library versions that produced
it is not a result, it is a number.
"""

from __future__ import annotations

import logging
import platform
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import Bio
import numpy
import pandas as pd
import rdkit

from . import __version__
from .chemistry import LigandGraph, build_ligand_graph, read_component
from .config import PipelineConfig
from .contacts import compute_contacts
from .escape import EscapeResult, escape_analysis
from .fragments import FragmentSet, assign_fragments, summarise_fragments
from .rcsb import CachedFile, RcsbClient
from .sasa import SasaResult, compute_ligand_sasa
from .scoring import build_atom_table, rank_exit_positions
from .structure import (
    LigandSite,
    SystemPair,
    build_systems,
    find_ligand_sites,
    ligand_residue,
    load_model,
    perturb_environment,
    select_site,
)
from .vectors import VectorScan, scan_exit_vectors

__all__ = ["RunResult", "list_components", "run"]

LOGGER = logging.getLogger(__name__)


@dataclass(slots=True)
class RunResult:
    """Everything one run produced, in memory."""

    config: PipelineConfig
    site: LigandSite
    systems: SystemPair
    graph: LigandGraph
    sasa: SasaResult
    scan: VectorScan
    escape: EscapeResult
    fragment_set: FragmentSet
    atoms: pd.DataFrame
    fragments: pd.DataFrame
    ranked: pd.DataFrame
    provenance: dict[str, Any] = field(default_factory=dict)

    @property
    def entry_id(self) -> str:
        return self.config.require_entry_id()

    def summary_lines(self) -> list[str]:
        """A short, factual account of the run, for a log or a terminal."""
        best = self.ranked.head(5)
        lines = [
            f"entry {self.entry_id}, ligand {self.site.label}",
            f"chains in the bound state: {'+'.join(self.systems.chains_included)}",
            f"heavy atoms: {self.graph.n_heavy_atoms}"
            f" ({int(self.graph.has_coords.sum())} with co-ordinates)",
            f"ligand surface buried by protein: "
            f"{100.0 * self.sasa.buried_fraction:.1f}%"
            f" ({self.sasa.buried_total:.0f} of {self.sasa.free_total:.0f} A^2)",
            f"substitutable positions: {len(self.scan.table)}"
            f" from {len(self.scan.vectors)} hydrogen direction(s)",
            f"positions reaching bulk solvent: "
            f"{int(self.atoms['escapes'].sum())}",
            f"fragments: {len(self.fragment_set)}",
        ]
        if not best.empty:
            lines.append("best exit positions:")
            for row in best.to_dict("records"):
                lines.append(
                    f"  {row['rank']}. {row['atom_name']} ({row['fragment']})"
                    f"  score {row['exit_score']:.3f}"
                    f"  exposed {100.0 * row['exposed_fraction']:.0f}%"
                    f"  depth {row['depth']:.2f} A"
                    f"  openness {100.0 * row['openness']:.0f}%"
                )
        return lines


def _library_versions() -> dict[str, str]:
    return {
        "exitscan": __version__,
        "python": platform.python_version(),
        "biopython": Bio.__version__,
        "rdkit": rdkit.__version__,
        "numpy": numpy.__version__,
        "pandas": pd.__version__,
    }


def list_components(
    config: PipelineConfig, *, client: RcsbClient | None = None
) -> tuple[list[LigandSite], CachedFile]:
    """Every non-solvent component in an entry, largest first.

    Separate from `run` because the first question about an unfamiliar entry is
    always "what is in it", and answering that should not require choosing a
    ligand or computing anything.
    """
    entry_id = config.require_entry_id()
    rcsb = client or RcsbClient(config.cache_dir)
    entry_file = rcsb.entry(entry_id)
    model = load_model(entry_file.path, entry_id, model_index=config.model_index)
    return find_ligand_sites(model), entry_file


def run(
    config: PipelineConfig,
    *,
    client: RcsbClient | None = None,
    entry_path: Path | str | None = None,
    component_path: Path | str | None = None,
) -> RunResult:
    """Carry out one complete analysis.

    `entry_path` and `component_path` override the download step with local
    files, which is how the test suite runs without a network and how a result
    can be reproduced from archived inputs.
    """
    started = time.perf_counter()
    entry_id = config.require_entry_id()
    rcsb = client or RcsbClient(config.cache_dir)

    entry_file = (
        rcsb.adopt(entry_path, filename=f"{entry_id}.cif")
        if entry_path is not None
        else rcsb.entry(entry_id)
    )
    model = load_model(
        entry_file.path, entry_id, model_index=config.model_index
    )

    sites = find_ligand_sites(model)
    LOGGER.info(
        "%s contains %d non-solvent component copy/copies: %s",
        entry_id,
        len(sites),
        ", ".join(f"{site.label} [{site.n_heavy_atoms} heavy atoms]" for site in sites)
        or "none",
    )
    site = select_site(
        sites, ligand_code=config.ligand_code, chain_id=config.chain_id
    )
    if config.ligand_code is None:
        LOGGER.info(
            "no ligand code was given; analysing the largest component, %s",
            site.label,
        )

    systems = build_systems(
        model,
        site,
        assembly_chains=config.assembly_chains,
        contact_cutoff=config.contacts.cutoff + config.probe.probe_radius,
    )
    # Optional Monte Carlo trial: displace the protein by its own B-factors. The
    # ligand and the free system are untouched, so only the environment varies.
    noise_record = perturb_environment(systems, config.noise)
    if config.noise.enabled:
        LOGGER.info(
            "coordinate noise: %d atoms displaced, rms %.3f A (scale %.2f, seed %d)",
            noise_record["atoms_displaced"],
            noise_record["rms_displacement"],
            config.noise.scale,
            config.noise.seed,
        )

    component_file = (
        rcsb.adopt(component_path, filename=f"component_{site.resname}.cif")
        if component_path is not None
        else rcsb.component(site.resname)
    )
    definition = read_component(component_file.path)
    graph = build_ligand_graph(
        definition, ligand_residue(systems.bound, site)
    )

    sasa = compute_ligand_sasa(systems.bound, systems.free, site, config.sasa)
    scan = scan_exit_vectors(graph, systems.bound, site, config.probe)
    escape = escape_analysis(systems.bound, site, scan.vectors, config.escape)
    fragment_set = assign_fragments(graph)
    contacts = compute_contacts(systems.bound, site, config.contacts)

    atoms = build_atom_table(
        graph, sasa, scan, fragment_set, contacts, config.weights, escape=escape
    )
    fragments = summarise_fragments(fragment_set, atoms, graph)
    ranked = rank_exit_positions(atoms)

    # The per-atom areas must add up to the whole-ligand totals; if they do not,
    # the name-based join has gone wrong and nothing downstream is meaningful.
    _check_area_conservation(atoms, sasa)

    elapsed = time.perf_counter() - started
    provenance = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "runtime_seconds": round(elapsed, 3),
        "versions": _library_versions(),
        "config": config.to_dict(),
        "inputs": {
            "entry": entry_file.to_dict(),
            "component": component_file.to_dict(),
        },
        "selection": systems.to_dict(),
        "noise": noise_record,
        "ligand": graph.to_dict(),
        "sasa": sasa.to_dict(),
        "vectors": scan.to_dict(),
        "escape": escape.to_dict(),
        "fragments": fragment_set.to_dict(graph.names),
        "candidates": {
            "n_atoms": len(atoms),
            "n_candidates": int(atoms["is_candidate"].sum()),
        },
    }

    LOGGER.info("run finished in %.2f s", elapsed)
    return RunResult(
        config=config,
        site=site,
        systems=systems,
        graph=graph,
        sasa=sasa,
        scan=scan,
        escape=escape,
        fragment_set=fragment_set,
        atoms=atoms,
        fragments=fragments,
        ranked=ranked,
        provenance=provenance,
    )


def _check_area_conservation(
    atoms: pd.DataFrame, sasa: SasaResult, *, tolerance: float = 1e-6
) -> None:
    """Assert that nothing was lost or double counted in the table joins."""
    for column, expected in (
        ("sasa_free", sasa.free_total),
        ("sasa_bound", sasa.bound_total),
    ):
        actual = float(atoms[column].sum(skipna=True))
        if abs(actual - expected) > tolerance * max(1.0, abs(expected)):
            raise AssertionError(
                f"{column} sums to {actual:.6f} in the per-atom table but "
                f"{expected:.6f} in the surface calculation; the atom-name "
                "join is not one to one"
            )
