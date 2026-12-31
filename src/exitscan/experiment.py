"""Running the panel, and the repeat trials and sensitivity checks built on it.

The order in which things are done is the argument, so it is stated here.

1. **Method validation.** Every positive control is analysed and compared with
   the attachment position its paper reports. The method may only say something
   about the test ligand if it recovers answers that are already known. Only
   controls whose attachment position comes from a source that was actually read
   take part; references, whose position is unverified, are analysed but never
   scored against.

2. **Calibration.** The controls fix the scale. A threshold taken from them
   means something where a threshold chosen by hand would not.

3. **The test.** Only then is the test ligand compared with that scale.

Replication has two sources and both are kept apart. *Independent structures* of
the same ligand are real replicates, but there are few of them. *Monte Carlo
trials* re-run one structure with its protein displaced by its own B-factors; they
measure how much the answer depends on coordinate uncertainty, and they are not
independent evidence about chemistry, so they are never counted as extra samples
in a test.

Every copy of every ligand is analysed under identical parameters, because a
control analysed differently from the test ligand is not a control.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from rdkit import Chem

from .config import ExperimentDesign, NoiseParams, PipelineConfig, ScoreWeights
from .panel import PANEL, PanelMember
from .pipeline import RunResult, run
from .rcsb import RcsbClient, RcsbError
from .structure import StructureError, find_ligand_sites, load_model
from .ubiquitination import survey_lysines, target_chain
from .validation import (
    BASELINE_MATCHED,
    SELECTION_VIABLE,
    Observation,
    connected_components,
    derive_criteria,
    enrichment_table,
    evaluate_criteria,
    rediscovery_table,
)

__all__ = [
    "CopyResult",
    "aggregate_by_ligand",
    "enumerate_copies",
    "evaluate_panel",
    "locate_annotated_group",
    "lysine_report",
    "noise_trials",
    "observation_from_copy",
    "panel_sensitivity",
    "run_panel",
    "sensitivity_variants",
    "summarise_noise",
    "summarise_panel",
    "validate_against_known_answers",
]

LOGGER = logging.getLogger(__name__)

_RESOLUTION_KEYS = ("_refine.ls_d_res_high", "_reflns.d_resolution_high")


@dataclass(slots=True)
class CopyResult:
    """One analysed copy of one ligand."""

    member: PanelMember
    entry_id: str
    chain_id: str
    result: RunResult
    resolution: float = float("nan")

    @property
    def viable(self) -> pd.DataFrame:
        return self.result.atoms[self.result.atoms["is_viable"]]

    def annotated_atoms(self) -> list[str]:
        """Atoms of the group the panel marks, whatever the evidence for it.

        Matching is on the chemical graph, so the group is found in any
        structure of the ligand without anyone naming atoms by hand.
        """
        if not self.member.has_annotation:
            return []
        mol = self.result.graph.mol
        found: set[int] = set()
        for pattern in self.member.known_attachment_smarts:
            query = Chem.MolFromSmarts(pattern)
            if query is None:
                raise ValueError(f"invalid SMARTS in the panel: {pattern!r}")
            for match in mol.GetSubstructMatches(query):
                found.update(match)
        return sorted(self.result.graph.name(index) for index in found)

    def known_attachment_atoms(self) -> list[str]:
        """Atoms of the group a checked source says carries a linker.

        Empty for anything without a verified answer, so an unverified claim can
        never leak into a validation by being asked for here.
        """
        return self.annotated_atoms() if self.member.has_known_answer else []

    def summary_row(self) -> dict[str, object]:
        atoms = self.result.atoms
        viable = self.viable
        ranked = self.result.ranked
        known = set(self.known_attachment_atoms())

        best_rank_of_known: float = np.nan
        if known and not ranked.empty:
            hits = ranked.index[ranked["atom_name"].isin(known)]
            if len(hits):
                best_rank_of_known = float(ranked.loc[hits[0], "rank"])

        return {
            "ligand": self.member.key,
            "role": self.member.role,
            "entry": self.entry_id,
            "chain": self.chain_id,
            "resolution": self.resolution,
            "heavy_atoms": int(self.result.graph.n_heavy_atoms),
            "buried_fraction": float(self.result.sasa.buried_fraction),
            "n_substitutable": int(atoms["is_candidate"].sum()),
            "n_viable": len(viable),
            "viable_fraction": (
                float(len(viable) / max(int(atoms["is_candidate"].sum()), 1))
            ),
            "best_score": (
                float(ranked["exit_score"].max()) if not ranked.empty else np.nan
            ),
            "best_exposure": (
                float(viable["exposed_fraction"].max()) if len(viable) else np.nan
            ),
            "min_escape_atoms": (
                float(viable["escape_atoms"].min()) if len(viable) else np.inf
            ),
            "n_known_atoms": len(known),
            "n_known_atoms_viable": (
                int(viable["atom_name"].isin(known).sum()) if known else 0
            ),
            "best_rank_of_known_group": best_rank_of_known,
        }


# ---------------------------------------------------------------------------
# turning a result into plain data
# ---------------------------------------------------------------------------


def observation_from_copy(copy: CopyResult) -> Observation | None:
    """Reduce a verified control copy to what the statistics need.

    None for anything that has no verified attachment position: such a copy
    cannot take part in a validation, and returning nothing here is what keeps
    it out.
    """
    if not copy.member.has_known_answer:
        return None
    graph = copy.result.graph
    atoms = copy.result.atoms

    adjacency: dict[str, list[str]] = {name: [] for name in graph.names}
    for bond in graph.mol.GetBonds():
        first = graph.name(bond.GetBeginAtomIdx())
        second = graph.name(bond.GetEndAtomIdx())
        adjacency[first].append(second)
        adjacency[second].append(first)
    frozen_adjacency = {name: tuple(sorted(n)) for name, n in adjacency.items()}

    candidates = tuple(atoms.loc[atoms["is_candidate"], "atom_name"].astype(str))
    exposure = {
        str(name): (0.0 if pd.isna(value) else float(value))
        for name, value in zip(atoms["atom_name"], atoms["exposed_fraction"], strict=True)
    }
    return Observation(
        ligand=copy.member.key,
        entry=copy.entry_id,
        chain=copy.chain_id,
        candidates=candidates,
        known_groups=connected_components(
            copy.known_attachment_atoms(), frozen_adjacency
        ),
        viable=frozenset(copy.viable["atom_name"].astype(str)),
        ranking=tuple(copy.result.ranked["atom_name"].astype(str)),
        exposure=exposure,
        adjacency=frozen_adjacency,
    )


def _resolution(path: Path) -> float:
    """Resolution of a crystal structure in Angstrom, NaN when not recorded."""
    parsed = MMCIF2Dict(str(path))
    for key in _RESOLUTION_KEYS:
        for value in parsed.get(key, []):
            try:
                return float(value)
            except ValueError:
                continue
    return float("nan")


# ---------------------------------------------------------------------------
# running copies
# ---------------------------------------------------------------------------


def _chains_holding(
    member: PanelMember, entry_id: str, client: RcsbClient, model_index: int = 0
) -> list[str]:
    """Chain ids holding a copy of this ligand in this entry."""
    entry = client.entry(entry_id)
    model = load_model(entry.path, entry_id, model_index=model_index)
    return [
        site.chain_id
        for site in find_ligand_sites(model)
        if site.resname == member.ligand_code
    ]


def enumerate_copies(
    members: Sequence[PanelMember], client: RcsbClient
) -> list[tuple[PanelMember, str, str]]:
    """Every (member, entry, chain) in the panel, skipping what cannot be read."""
    found: list[tuple[PanelMember, str, str]] = []
    for member in members:
        for entry_id in member.entry_ids:
            try:
                chains = _chains_holding(member, entry_id, client)
            except (RcsbError, StructureError) as error:
                LOGGER.warning("skipping %s: %s", entry_id, error)
                continue
            if not chains:
                LOGGER.warning(
                    "%s does not contain component %s", entry_id, member.ligand_code
                )
                continue
            found.extend((member, entry_id, chain) for chain in chains)
    return found


def run_panel(
    config: PipelineConfig,
    *,
    members: Sequence[PanelMember] = PANEL,
    client: RcsbClient | None = None,
) -> list[CopyResult]:
    """Analyse every copy of every panel member under identical parameters.

    The parameters come from one config and are not varied between members.
    """
    rcsb = client or RcsbClient(config.cache_dir)
    resolutions: dict[str, float] = {}
    results: list[CopyResult] = []

    for member, entry_id, chain_id in enumerate_copies(members, rcsb):
        LOGGER.info(
            "analysing %s copy %s%s (%s)", member.key, entry_id, chain_id, member.role
        )
        copy_config = config.with_overrides(
            entry_id=entry_id, ligand_code=member.ligand_code, chain_id=chain_id
        )
        try:
            outcome = run(copy_config, client=rcsb)
        except (RcsbError, StructureError) as error:
            LOGGER.warning("skipping %s%s: %s", entry_id, chain_id, error)
            continue
        if entry_id not in resolutions:
            resolutions[entry_id] = _resolution(rcsb.entry(entry_id).path)
        results.append(
            CopyResult(
                member=member,
                entry_id=entry_id,
                chain_id=chain_id,
                result=outcome,
                resolution=resolutions[entry_id],
            )
        )
    return results


# ---------------------------------------------------------------------------
# validation and reporting tables
# ---------------------------------------------------------------------------


def validate_against_known_answers(
    copies: Iterable[CopyResult], *, top_k: int
) -> pd.DataFrame:
    """Did the method rediscover each published attachment position?

    One row per copy of every positive control with a verified answer. `passed`
    means a published atom is both ranked in the top `top_k` and called viable.
    `p_chance` is the probability that a ranking carrying no information would
    place a published atom in its top `top_k`, which is how much a pass is worth.
    """
    rows: list[dict[str, object]] = []
    for copy in copies:
        if copy.member.role != "positive_control":
            continue
        observation = observation_from_copy(copy)
        if observation is None:
            continue
        verdict = rediscovery_table([observation], top_k).iloc[0]
        known = observation.known_candidates
        rows.append(
            {
                "ligand": copy.member.key,
                "entry": copy.entry_id,
                "chain": copy.chain_id,
                "known_group": copy.member.known_attachment_description,
                "known_atoms": " ".join(sorted(observation.known)),
                "n_substitutable": int(verdict["n_candidates"]),
                "best_rank_of_known": float(verdict["best_rank"]),
                "top_k_hits": " ".join(sorted(known & set(observation.ranking[:top_k]))),
                "known_atoms_viable": " ".join(sorted(known & observation.viable)),
                "passed": bool(verdict["passed"]),
                "p_chance": float(verdict["p_chance"]),
            }
        )
    return pd.DataFrame(rows)


def locate_annotated_group(copies: Iterable[CopyResult]) -> pd.DataFrame:
    """Where an unverified or hypothesised group actually ranks.

    Reported, never scored. For the test ligand the annotation records a
    structural hypothesis, and the experiment's job is to say whether the data
    support it, which includes saying that something else ranks higher. The same
    goes for a reference whose published position was not confirmed.
    """
    rows: list[dict[str, object]] = []
    for copy in copies:
        member = copy.member
        if member.has_known_answer or not member.has_annotation:
            continue
        annotated = copy.annotated_atoms()
        ranked = copy.result.ranked
        matching = ranked[ranked["atom_name"].isin(annotated)]
        rows.append(
            {
                "ligand": member.key,
                "role": member.role,
                "entry": copy.entry_id,
                "chain": copy.chain_id,
                "evidence": member.attachment_status,
                "annotated_group": member.known_attachment_description,
                "annotated_atoms": " ".join(annotated),
                "best_rank_of_annotated": (
                    float(matching["rank"].min()) if not matching.empty else float("nan")
                ),
                "best_annotated_atom": (
                    str(matching.iloc[0]["atom_name"]) if not matching.empty else ""
                ),
                "annotated_is_viable": bool(
                    set(annotated) & set(copy.viable["atom_name"])
                ),
                "top_ranked_atom": (
                    str(ranked.iloc[0]["atom_name"]) if not ranked.empty else ""
                ),
                "top_ranked_fragment": (
                    str(ranked.iloc[0]["fragment_label"]) if not ranked.empty else ""
                ),
            }
        )
    return pd.DataFrame(rows)


def summarise_panel(copies: Sequence[CopyResult]) -> pd.DataFrame:
    """One row per analysed copy, in panel order."""
    if not copies:
        return pd.DataFrame()
    return pd.DataFrame([copy.summary_row() for copy in copies])


def aggregate_by_ligand(summary: pd.DataFrame) -> pd.DataFrame:
    """Mean and spread across the copies of each ligand.

    Copies of one ligand share their chemistry, so this spread measures how much
    the answer depends on the crystal, not on the molecule. The sample standard
    deviation is undefined for a single copy and is left blank rather than
    written as zero.
    """
    if summary.empty:
        return summary
    numeric = [
        "buried_fraction",
        "n_substitutable",
        "n_viable",
        "viable_fraction",
        "best_score",
        "best_exposure",
        "min_escape_atoms",
    ]
    grouped = summary.groupby(["ligand", "role"], sort=False)
    aggregated = grouped[numeric].agg(["mean", "std", "min", "max"])
    aggregated.columns = ["_".join(parts) for parts in aggregated.columns]
    aggregated["n_copies"] = grouped.size()
    return aggregated.reset_index()


def lysine_report(copy: CopyResult) -> pd.DataFrame:
    """Lysine accessibility around the best exit position of one copy.

    Restricted to the chain the ligand is bound to, so a neighbouring molecule in
    the crystal does not add its own copies of the same residues.
    """
    ranked = copy.result.ranked
    if ranked.empty:
        return pd.DataFrame()
    best = ranked.iloc[0]
    direction = np.array(
        [best["direction_x"], best["direction_y"], best["direction_z"]],
        dtype=np.float64,
    )
    origin = copy.result.graph.coords()[
        copy.result.graph.index_of[str(best["atom_name"])]
    ]
    tip = origin + (
        copy.result.config.probe.first_atom_distance + float(best["depth"])
    ) * direction
    bound = copy.result.systems.bound
    try:
        target = target_chain(bound, copy.result.site)
    except ValueError as error:
        # A ligand with no protein beside it has no target chain to survey. That
        # is a property of the input, not a reason to lose the whole study.
        LOGGER.warning(
            "no lysine report for %s %s: %s", copy.member.key, copy.entry_id, error
        )
        return pd.DataFrame()
    survey = survey_lysines(
        bound,
        target=target,
        exit_point=tip,
        sasa=copy.result.config.sasa,
        params=copy.result.config.lysines,
    )
    table = survey.table.copy()
    table.insert(0, "entry", copy.entry_id)
    table.insert(0, "ligand", copy.member.key)
    return table


# ---------------------------------------------------------------------------
# one flat summary of a whole panel run
# ---------------------------------------------------------------------------


def evaluate_panel(
    copies: Sequence[CopyResult], design: ExperimentDesign
) -> dict[str, object]:
    """Everything that decides the verdict for one run of the panel, as one row.

    Used for the default run and for every sensitivity variant alike, so that
    "does the conclusion survive" is answered with exactly the quantities the
    conclusion rests on and not a weaker stand-in.
    """
    summary = summarise_panel(copies)
    row: dict[str, object] = {"n_copies": len(copies)}

    observations = [
        observation
        for copy in copies
        if copy.member.role == "positive_control"
        and (observation := observation_from_copy(copy)) is not None
    ]
    if observations:
        enrichment = enrichment_table(observations, design.top_k)
        for level in ("entries", "ligands"):
            for selection, short in (
                (SELECTION_VIABLE, "method"),
                (BASELINE_MATCHED, "exposure"),
            ):
                match = enrichment[
                    (enrichment["level"] == level)
                    & (enrichment["selection"] == selection)
                ].iloc[0]
                row[f"{level}_{short}_hits"] = (
                    f"{int(match['known_selected'])}/{int(match['known_total'])}"
                )
                row[f"{level}_{short}_k"] = int(match["known_selected"])
                row[f"{level}_{short}_p"] = float(match["p_value"])
        rediscovery = rediscovery_table(observations, design.top_k)
        row["rediscovered"] = f"{int(rediscovery['passed'].sum())}/{len(rediscovery)}"
        row["rediscovered_n"] = int(rediscovery["passed"].sum())
        row["rediscovered_of"] = len(rediscovery)

    roles = set(summary["role"]) if not summary.empty else set()
    tests = summary[summary["role"] == "test"] if not summary.empty else summary
    if {"positive_control", "negative_control"} <= roles and not tests.empty:
        criteria = derive_criteria(summary)
        judged = evaluate_criteria(tests, criteria)
        for criterion in criteria:
            row[f"{criterion.metric}_parity_bar"] = criterion.parity
            row[f"{criterion.metric}_separation_bar"] = criterion.separation
        row["n_test"] = len(judged)
        row["test_meets_parity"] = int(judged["all_parity"].sum())
        row["test_meets_separation"] = int(judged["all_separated"].sum())
        row["test_viable_fraction_min"] = float(tests["viable_fraction"].min())
        row["test_viable_fraction_max"] = float(tests["viable_fraction"].max())
    return row


# ---------------------------------------------------------------------------
# sensitivity: re-run the whole panel, controls included
# ---------------------------------------------------------------------------


def sensitivity_variants(base: PipelineConfig) -> list[tuple[str, PipelineConfig]]:
    """The settings a sceptic could say were tuned, each moved to an awkward value.

    Covers the strict van der Waals sum with no allowance and a doubled one, a
    coarser and a finer grid, a stricter and a looser meaning of bulk solvent, a
    four-fold change in surface sampling, three differently weighted scores, and
    a smaller and larger linker atom.
    """
    variants: list[tuple[str, PipelineConfig]] = [("default", base)]
    for tolerance in (0.0, 0.2, 0.8):
        variants.append(
            (
                f"clash_tolerance={tolerance}",
                base.with_overrides(
                    probe=replace(base.probe, clash_tolerance=tolerance),
                    escape=replace(base.escape, clash_tolerance=tolerance),
                ),
            )
        )
    for radius in (1.5, 1.9):
        variants.append(
            (
                f"linker_radius={radius}",
                base.with_overrides(
                    probe=replace(base.probe, probe_radius=radius),
                    escape=replace(base.escape, linker_radius=radius),
                ),
            )
        )
    for spacing in (0.5, 1.0):
        variants.append(
            (
                f"grid_spacing={spacing}",
                base.with_overrides(escape=replace(base.escape, spacing=spacing)),
            )
        )
    for clearance in (4.0, 8.0):
        variants.append(
            (
                f"bulk_clearance={clearance}",
                base.with_overrides(
                    escape=replace(base.escape, bulk_clearance=clearance)
                ),
            )
        )
    for points in (240, 3840):
        variants.append(
            (
                f"sasa_points={points}",
                base.with_overrides(sasa=replace(base.sasa, n_points=points)),
            )
        )
    for label, weights in (
        ("weights=equal", ScoreWeights(1 / 3, 1 / 3, 1 / 3)),
        ("weights=exposure-heavy", ScoreWeights(0.6, 0.2, 0.2)),
        ("weights=depth-heavy", ScoreWeights(0.2, 0.6, 0.2)),
    ):
        variants.append((label, base.with_overrides(weights=weights)))
    return variants


def panel_sensitivity(
    base: PipelineConfig,
    design: ExperimentDesign,
    *,
    members: Sequence[PanelMember] = PANEL,
    client: RcsbClient | None = None,
    variants: Sequence[tuple[str, PipelineConfig]] | None = None,
) -> pd.DataFrame:
    """Does the verdict survive the choice of parameters?

    Each variant re-runs the *entire* panel, so the validation, the thresholds and
    the test ligand are all recomputed together. A check that moved a parameter for
    the test ligand alone would leave the yardstick fixed while changing what is
    measured against it, and show nothing.
    """
    rcsb = client or RcsbClient(base.cache_dir)
    chosen = variants if variants is not None else sensitivity_variants(base)
    rows: list[dict[str, object]] = []
    for label, config in chosen:
        LOGGER.info("sensitivity variant %s", label)
        copies = run_panel(config, members=members, client=rcsb)
        rows.append({"variant": label, **evaluate_panel(copies, design)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Monte Carlo repeat trials
# ---------------------------------------------------------------------------


def noise_trials(
    base: PipelineConfig,
    design: ExperimentDesign,
    *,
    members: Sequence[PanelMember] = PANEL,
    client: RcsbClient | None = None,
) -> pd.DataFrame:
    """Re-run every copy many times with its protein displaced by its B-factors.

    One row per (copy, trial). Every seed is derived from `design.seed`, the copy
    and the trial number, so the whole table can be reproduced exactly. A control
    with a verified answer also records whether its published group was
    rediscovered in that trial.
    """
    rcsb = client or RcsbClient(base.cache_dir)
    rows: list[dict[str, object]] = []
    for copy_index, (member, entry_id, chain_id) in enumerate(
        enumerate_copies(members, rcsb)
    ):
        for trial in range(design.noise_trials):
            sequence = np.random.SeedSequence([design.seed, copy_index, trial])
            seed = int(sequence.generate_state(1)[0])
            config = base.with_overrides(
                entry_id=entry_id,
                ligand_code=member.ligand_code,
                chain_id=chain_id,
                noise=NoiseParams(scale=design.noise_scale, seed=seed),
            )
            copy = CopyResult(
                member=member,
                entry_id=entry_id,
                chain_id=chain_id,
                result=run(config, client=rcsb),
            )
            row = copy.summary_row()
            observation = observation_from_copy(copy)
            row["rediscovered"] = (
                float(rediscovery_table([observation], design.top_k).iloc[0]["passed"])
                if observation is not None
                else float("nan")
            )
            row["trial"] = trial
            row["seed"] = seed
            rows.append(row)
    return pd.DataFrame(rows)


def summarise_noise(trials: pd.DataFrame, summary: pd.DataFrame) -> pd.DataFrame:
    """Per copy: how the answer moves under noise, and how often bars are cleared.

    The bars come from the unperturbed `summary`, so noisy trials of the test
    ligand and of the controls are judged against the same yardstick. Reading the
    controls' own rate beside the test ligand's is the point: a control that
    clears its own parity bar in only some trials under noise shows how much
    cleared bars are worth.
    """
    if trials.empty:
        return pd.DataFrame()
    judged = evaluate_criteria(trials, derive_criteria(summary))
    judged["escape_finite"] = judged["min_escape_atoms"].replace(np.inf, np.nan)
    grouped = judged.groupby(["ligand", "role", "entry", "chain"], sort=False)
    table = grouped.agg(
        trials=("trial", "size"),
        viable_fraction_mean=("viable_fraction", "mean"),
        viable_fraction_sd=("viable_fraction", "std"),
        min_escape_mean=("escape_finite", "mean"),
        rate_parity=("all_parity", "mean"),
        rate_separated=("all_separated", "mean"),
        rate_rediscovered=("rediscovered", "mean"),
    )
    return table.reset_index()
