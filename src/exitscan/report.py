"""Writing a run to disk.

Three formats, each for a different reader: CSV for a spreadsheet or a plot,
JSON for the provenance block and anything programmatic, and Markdown for the
paragraph that goes into a write-up. The Markdown is generated from the same
tables as the CSV, so the prose cannot drift away from the data.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .pipeline import RunResult

__all__ = ["render_markdown", "write_run"]

LOGGER = logging.getLogger(__name__)

_FLOAT_FORMAT = "%.4f"


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"{type(value).__name__} is not JSON serialisable")


def write_run(result: RunResult, output_dir: Path | str | None = None) -> dict[str, Path]:
    """Write every table and the provenance record; return the paths written.

    File names carry the entry and ligand codes, so results for several entries
    can share one directory without overwriting each other.
    """
    directory = Path(output_dir or result.config.output_dir).expanduser()
    directory.mkdir(parents=True, exist_ok=True)
    stem = f"{result.entry_id}_{result.site.resname}"

    written: dict[str, Path] = {}

    tables: Mapping[str, pd.DataFrame] = {
        "atoms": result.atoms,
        "fragments": result.fragments,
        "ranked": result.ranked,
    }
    for name, table in tables.items():
        path = directory / f"{stem}_{name}.csv"
        table.to_csv(path, index=False, float_format=_FLOAT_FORMAT)
        written[name] = path

    vectors = pd.DataFrame(
        [
            {
                "atom_name": vector.atom_name,
                "element": vector.element,
                "origin_x": vector.origin[0],
                "origin_y": vector.origin[1],
                "origin_z": vector.origin[2],
                "direction_x": vector.direction[0],
                "direction_y": vector.direction[1],
                "direction_z": vector.direction[2],
                "depth": vector.depth,
                "openness": vector.openness,
                "blocked_by": vector.blocked_by,
                "blocked_distance": vector.blocked_distance,
            }
            for vector in result.scan.vectors
        ]
    )
    vectors_path = directory / f"{stem}_vectors.csv"
    vectors.to_csv(vectors_path, index=False, float_format=_FLOAT_FORMAT)
    written["vectors"] = vectors_path

    provenance_path = directory / f"{stem}_provenance.json"
    provenance_path.write_text(
        json.dumps(result.provenance, indent=2, default=_json_default) + "\n",
        encoding="utf-8",
    )
    written["provenance"] = provenance_path

    report_path = directory / f"{stem}_report.md"
    report_path.write_text(render_markdown(result), encoding="utf-8")
    written["report"] = report_path

    LOGGER.info("wrote %d file(s) to %s", len(written), directory)
    return written


def _percent(value: float) -> str:
    return "n/a" if not np.isfinite(value) else f"{100.0 * value:.0f}%"


def _angstrom(value: float) -> str:
    return "n/a" if not np.isfinite(value) else f"{value:.2f}"


def render_markdown(result: RunResult, *, top: int = 12) -> str:
    """A self-contained summary of the run, including how to repeat it."""
    config = result.config
    graph = result.graph
    lines: list[str] = []

    lines.append(f"# Exit vector scan: {result.entry_id} / {result.site.resname}")
    lines.append("")
    lines.append(f"*{graph.definition.name}*" if graph.definition.name else "")
    lines.append("")
    lines.append("## What was analysed")
    lines.append("")
    lines.append(f"- Entry `{result.entry_id}`, model index {config.model_index}")
    lines.append(
        f"- Ligand `{result.site.resname}` at {result.site.label}, "
        f"{result.site.n_heavy_atoms} heavy atoms"
    )
    lines.append(
        f"- Formula `{graph.definition.formula}`, "
        f"weight {graph.definition.formula_weight:.1f}"
    )
    lines.append(
        f"- Bound state built from chain(s) "
        f"`{'+'.join(result.systems.chains_included)}` "
        f"({config.assembly_chains} selection), "
        f"{result.systems.polymer_residues} polymer residues"
    )
    lines.append(
        f"- Removed {result.systems.removed_solvent} solvent molecule(s)"
        + (
            f" and other component(s): {', '.join(result.systems.removed_components)}"
            if result.systems.removed_components
            else ""
        )
    )
    if graph.missing_from_structure:
        lines.append(
            f"- **{len(graph.missing_from_structure)} atom(s) of the ligand are "
            f"not modelled** and carry no geometry: "
            f"`{' '.join(graph.missing_from_structure)}`"
        )
    lines.append("")

    lines.append("## Burial of the whole ligand")
    lines.append("")
    lines.append(
        f"Of {result.sasa.free_total:.0f} A^2 of surface the ligand would have "
        f"on its own, the protein covers {result.sasa.buried_total:.0f} A^2, "
        f"leaving {result.sasa.bound_total:.0f} A^2 reachable by water: "
        f"**{_percent(result.sasa.buried_fraction)} buried**."
    )
    lines.append("")

    lines.append("## Fragments")
    lines.append("")
    lines.append(
        "Groups are the molecule's own ring systems, with each acyclic atom "
        "given to the ring system it is fewest bonds from."
    )
    lines.append("")
    fragment_view = result.fragments.assign(
        exposed=lambda frame: frame["exposed_fraction"].map(_percent),
        buried=lambda frame: frame["buried_fraction"].map(_percent),
    )[["fragment", "label", "n_atoms", "sasa_free", "sasa_bound", "exposed", "buried"]]
    lines.append(fragment_view.to_markdown(index=False, floatfmt=".1f"))
    lines.append("")

    lines.append(f"## Best exit positions (top {top})")
    lines.append("")
    if result.ranked.empty:
        lines.append(
            "No position on this ligand has both a hydrogen to replace and any "
            "clash-free room to grow into."
        )
    else:
        view = result.ranked.head(top).assign(
            exposed=lambda frame: frame["exposed_fraction"].map(_percent),
            open=lambda frame: frame["openness"].map(_percent),
            depth_A=lambda frame: frame["depth"].map(_angstrom),
        )[
            [
                "rank",
                "atom_name",
                "fragment",
                "exit_score",
                "exposed",
                "depth_A",
                "open",
                "n_vectors_clear",
                "n_vectors",
                "nearest_residue",
                "blocked_by",
            ]
        ]
        lines.append(view.to_markdown(index=False, floatfmt=".3f"))
        lines.append("")
        best = result.ranked.iloc[0]
        lines.append(
            f"The strongest candidate is **{best['atom_name']}** in "
            f"{best['fragment']} ({best['fragment_label']}): "
            f"{_percent(best['exposed_fraction'])} of its surface is still "
            f"solvent accessible in the complex, a probe leaves it in a "
            f"straight line for {_angstrom(best['depth'])} A before meeting "
            f"{best['blocked_by'] or 'nothing within the search length'}, and "
            f"{_percent(best['openness'])} of directions within "
            f"{config.probe.cone_half_angle_deg:.0f} degrees of that axis are "
            f"clear."
        )
    lines.append("")

    lines.append("## Positions that are not candidates")
    lines.append("")
    excluded = result.atoms[~result.atoms["is_candidate"]]
    if excluded.empty:
        lines.append("Every heavy atom carries at least one replaceable hydrogen.")
    else:
        counts = excluded["excluded_because"].value_counts()
        for reason, count in counts.items():
            names = " ".join(
                excluded.loc[excluded["excluded_because"] == reason, "atom_name"]
            )
            lines.append(f"- **{count} atom(s)**, {reason}: `{names}`")
    lines.append("")

    lines.append("## How to reproduce this")
    lines.append("")
    lines.append("```")
    lines.append(
        f"exitscan run {result.entry_id} --ligand {result.site.resname} "
        f"--assembly {config.assembly_chains} "
        f"--probe-radius {config.sasa.probe_radius} "
        f"--sasa-points {config.sasa.n_points}"
    )
    lines.append("```")
    lines.append("")
    inputs = result.provenance["inputs"]
    lines.append(
        f"Input files, by SHA-256: entry `{inputs['entry']['sha256'][:16]}...`, "
        f"component `{inputs['component']['sha256'][:16]}...`. "
        f"Versions: " + ", ".join(
            f"{name} {version}"
            for name, version in result.provenance["versions"].items()
        )
        + "."
    )
    lines.append("")

    return "\n".join(line for line in lines) + "\n"
