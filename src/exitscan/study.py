"""The whole study, in the order of its argument, and the rule that reads it out.

    1. Does the method recover answers that are already known?   (validation)
    2. Where do the controls put the bar?                         (calibration)
    3. Does the test ligand clear it, and does that survive?      (test, noise,
                                                                    sensitivity)

`decide` is the only place a yes or a no is produced, and it is a pure function
of a handful of numbers, so the rule can be read, argued with, and tested without
running a structure. It was written down after an exploratory run of the panel
had shown roughly what the numbers look like. That is a limitation of this study
and is stated in the write-up; what the rule does guarantee is that it is applied
identically to every variant and every trial, and cannot be adjusted after the
final numbers appear without the change showing in the code.
"""

from __future__ import annotations

import json
import logging
import platform
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import __version__
from .config import ExperimentDesign, PipelineConfig
from .experiment import (
    CopyResult,
    aggregate_by_ligand,
    evaluate_panel,
    locate_annotated_group,
    lysine_report,
    noise_trials,
    observation_from_copy,
    panel_sensitivity,
    run_panel,
    summarise_noise,
    summarise_panel,
    validate_against_known_answers,
)
from .panel import PANEL, PanelMember
from .rcsb import RcsbClient
from .validation import (
    BASELINE_MATCHED,
    SELECTION_TOP_K,
    SELECTION_VIABLE,
    collapse,
    connected_group_permutation,
    derive_criteria,
    enrichment_table,
    evaluate_criteria,
    joint_chance_of_passing,
    rediscovery_table,
)

__all__ = [
    "SIGNIFICANCE",
    "StudyResult",
    "Verdict",
    "decide",
    "robustness",
    "run_study",
    "verdict_from_panel_row",
    "write_study",
]

LOGGER = logging.getLogger(__name__)

# The conventional threshold for a one-sided exact test. Fixed here, once.
SIGNIFICANCE = 0.05

# The fraction of test copies that must meet each bar for the matching verdict.
SEPARATION_REQUIRED = 1.0
PARITY_REQUIRED = 0.5


@dataclass(frozen=True, slots=True)
class Verdict:
    """The answer, and the reasons it is that answer."""

    label: str
    method_validated: bool
    reasons: tuple[str, ...]

    def __str__(self) -> str:
        return f"{self.label}: " + "; ".join(self.reasons)


def decide(
    *,
    ligand_method_p: float,
    ligand_method_hits: int,
    ligand_exposure_hits: int,
    rediscovered: int,
    attempted: int,
    n_test: int,
    test_separated: int,
    test_parity: int,
) -> Verdict:
    """Turn the counted facts into one of four answers.

    The method must first be *validated*: at the strictest level of independence
    (one copy per ligand) the published attachment atoms must be enriched among
    the positions it calls viable (one-sided p below `SIGNIFICANCE`), it must do
    at least as well as selecting by solvent exposure alone, and it must have
    rediscovered the published group in every control copy it was given. If any
    of these fails, nothing is said about the test ligand.

    Given a validated method, the test ligand is judged copy by copy against two
    bars that come from the controls (see `derive_criteria`):

    SUPPORTED            every copy clears the separation bar and at least half
                         clear the parity bar.
    PARTIALLY SUPPORTED  at least half clear the separation bar.
    NOT SUPPORTED        fewer than half do.
    NOT VALIDATED        the method failed its own check.
    """
    reasons: list[str] = []
    validated = True
    if attempted == 0:
        return Verdict("NOT VALIDATED", False, ("no verified control was analysed",))
    if not ligand_method_p < SIGNIFICANCE:
        validated = False
        reasons.append(
            f"published atoms are not significantly enriched (p = {ligand_method_p:.3g})"
        )
    if ligand_method_hits < ligand_exposure_hits:
        validated = False
        reasons.append(
            f"the method ({ligand_method_hits}) does worse than exposure alone "
            f"({ligand_exposure_hits})"
        )
    if rediscovered < attempted:
        validated = False
        reasons.append(f"only {rediscovered} of {attempted} control copies rediscovered")
    if not validated:
        return Verdict("NOT VALIDATED", False, tuple(reasons))

    if n_test == 0:
        return Verdict("NOT SUPPORTED", True, ("no test copy was analysed",))
    separated = test_separated / n_test
    parity = test_parity / n_test
    facts = (
        f"{test_separated}/{n_test} test copies clear the separation bar, "
        f"{test_parity}/{n_test} clear the parity bar"
    )
    if separated >= SEPARATION_REQUIRED and parity >= PARITY_REQUIRED:
        return Verdict("SUPPORTED", True, (facts,))
    if separated >= 0.5:
        return Verdict("PARTIALLY SUPPORTED", True, (facts,))
    return Verdict("NOT SUPPORTED", True, (facts,))


def verdict_from_panel_row(row: pd.Series) -> Verdict:
    """The same rule, applied to one row of `evaluate_panel`.

    Used for every sensitivity variant, so each variant is judged by exactly the
    rule that judges the default run.
    """
    if "ligands_method_k" not in row or pd.isna(row.get("ligands_method_k")):
        return Verdict("NOT VALIDATED", False, ("no verified control was analysed",))
    return decide(
        ligand_method_p=float(row["ligands_method_p"]),
        ligand_method_hits=int(row["ligands_method_k"]),
        ligand_exposure_hits=int(row["ligands_exposure_k"]),
        rediscovered=int(row["rediscovered_n"]),
        attempted=int(row["rediscovered_of"]),
        n_test=int(row.get("n_test", 0) if not pd.isna(row.get("n_test", 0)) else 0),
        test_separated=int(row.get("test_meets_separation", 0) or 0),
        test_parity=int(row.get("test_meets_parity", 0) or 0),
    )


def robustness(sensitivity: pd.DataFrame, default: Verdict) -> dict[str, Any]:
    """How many of the other settings reach the same answer as the default.

    A yes that only holds at the default settings is a fact about those settings,
    not about the molecule, so this is reported beside the verdict every time.
    """
    others = sensitivity[sensitivity["variant"] != "default"]
    labels = [verdict_from_panel_row(row).label for _, row in others.iterrows()]
    return {
        "variants": len(labels),
        "agree_with_default": sum(label == default.label for label in labels),
        "counts": {label: labels.count(label) for label in sorted(set(labels))},
    }


@dataclass(slots=True)
class StudyResult:
    """Every table the study produces, and the verdict they lead to."""

    config: PipelineConfig
    design: ExperimentDesign
    copies: list[CopyResult]
    tables: dict[str, pd.DataFrame]
    verdict: Verdict
    facts: dict[str, Any]


def _ligand_level_counts(enrichment: pd.DataFrame) -> dict[str, float]:
    ligands = enrichment[enrichment["level"] == "ligands"]
    selected: dict[str, float] = dict(
        zip(ligands["selection"], ligands["known_selected"].astype(float), strict=True)
    )
    total: dict[str, float] = dict(
        zip(ligands["selection"], ligands["known_total"].astype(float), strict=True)
    )
    p_values: dict[str, float] = dict(
        zip(ligands["selection"], ligands["p_value"].astype(float), strict=True)
    )
    return {
        "method_hits": selected[SELECTION_VIABLE],
        "exposure_hits": selected[BASELINE_MATCHED],
        "known_total": total[SELECTION_VIABLE],
        "method_p": p_values[SELECTION_VIABLE],
    }


def run_study(
    config: PipelineConfig,
    design: ExperimentDesign,
    *,
    members: Sequence[PanelMember] = PANEL,
    client: RcsbClient | None = None,
    sensitivity: bool = True,
    noise: bool = True,
) -> StudyResult:
    """Run everything and read the verdict out of the numbers."""
    rcsb = client or RcsbClient(config.cache_dir)
    tables: dict[str, pd.DataFrame] = {}
    facts: dict[str, Any] = {}

    LOGGER.info("running the panel")
    copies = run_panel(config, members=members, client=rcsb)
    summary = summarise_panel(copies)
    tables["panel_summary"] = summary
    tables["ligand_summary"] = aggregate_by_ligand(summary)
    tables["annotated_groups"] = locate_annotated_group(copies)

    # 1. validation ---------------------------------------------------------
    observations = [
        observation
        for copy in copies
        if (observation := observation_from_copy(copy)) is not None
        and copy.member.role == "positive_control"
    ]
    tables["rediscovery"] = validate_against_known_answers(copies, top_k=design.top_k)
    attempted = len(tables["rediscovery"])
    rediscovered = (
        int(tables["rediscovery"]["passed"].sum()) if attempted else 0
    )
    facts["rediscovered"] = rediscovered
    facts["attempted"] = attempted
    facts["joint_chance_of_passing"] = (
        joint_chance_of_passing(rediscovery_table(observations, design.top_k))
        if observations
        else float("nan")
    )

    ligand_method_p = 1.0
    ligand_method_hits = ligand_exposure_hits = 0
    if observations:
        enrichment = enrichment_table(observations, design.top_k)
        tables["enrichment"] = enrichment
        counts = _ligand_level_counts(enrichment)
        ligand_method_p = counts["method_p"]
        ligand_method_hits = int(counts["method_hits"])
        ligand_exposure_hits = int(counts["exposure_hits"])
        facts["ligand_level"] = counts

        permutation_rows = []
        for level in ("entries", "ligands"):
            kept = collapse(observations, level)
            for selection in (SELECTION_VIABLE, BASELINE_MATCHED, SELECTION_TOP_K):
                outcome = connected_group_permutation(
                    kept,
                    selection,
                    top_k=design.top_k,
                    draws=design.permutation_draws,
                    seed=design.seed,
                )
                permutation_rows.append(
                    {
                        "level": level,
                        "selection": selection,
                        "observed": outcome.observed,
                        "n_known": outcome.n_known,
                        "null_mean": outcome.null_mean,
                        "null_sd": outcome.null_sd,
                        "p_value": outcome.p_value,
                        "draws": outcome.draws,
                    }
                )
        tables["permutation"] = pd.DataFrame(permutation_rows)

    # 2 and 3. calibration and test ----------------------------------------
    roles = set(summary["role"]) if not summary.empty else set()
    test_rows = pd.DataFrame()
    n_test = test_separated = test_parity = 0
    if {"positive_control", "negative_control", "test"} <= roles:
        criteria = derive_criteria(summary)
        tables["criteria"] = pd.DataFrame(
            [
                {
                    "metric": c.metric,
                    "direction": c.direction,
                    "parity_bar": c.parity,
                    "separation_bar": c.separation,
                }
                for c in criteria
            ]
        )
        judged = evaluate_criteria(summary, criteria)
        tables["judged_copies"] = judged
        test_rows = judged[judged["role"] == "test"]
        n_test = len(test_rows)
        test_separated = int(test_rows["all_separated"].sum())
        test_parity = int(test_rows["all_parity"].sum())

    # Lysine accessibility is reported for the test ligand and the controls.
    lysines = [lysine_report(copy) for copy in copies if copy.member.role != "reference"]
    lysines = [table for table in lysines if not table.empty]
    if lysines:
        tables["lysines"] = pd.concat(lysines, ignore_index=True)

    # repeat trials and sensitivity ------------------------------------------
    if noise and not summary.empty:
        LOGGER.info("running %d noise trials per copy", design.noise_trials)
        trials = noise_trials(config, design, members=members, client=rcsb)
        tables["noise_trials"] = trials
        if {"positive_control", "negative_control"} <= roles:
            tables["noise_summary"] = summarise_noise(trials, summary)
    if sensitivity:
        LOGGER.info("running the sensitivity analysis")
        tables["sensitivity"] = panel_sensitivity(
            config, design, members=members, client=rcsb
        )

    verdict = decide(
        ligand_method_p=ligand_method_p,
        ligand_method_hits=ligand_method_hits,
        ligand_exposure_hits=ligand_exposure_hits,
        rediscovered=rediscovered,
        attempted=attempted,
        n_test=n_test,
        test_separated=test_separated,
        test_parity=test_parity,
    )
    if "sensitivity" in tables:
        tables["sensitivity"]["verdict"] = [
            verdict_from_panel_row(row).label
            for _, row in tables["sensitivity"].iterrows()
        ]
        spread = robustness(tables["sensitivity"], verdict)
        facts["robustness"] = spread
        verdict = Verdict(
            verdict.label,
            verdict.method_validated,
            (
                *verdict.reasons,
                f"{spread['agree_with_default']} of {spread['variants']} other "
                "parameter settings give the same verdict",
            ),
        )
    facts["n_test"] = n_test
    facts["test_separated"] = test_separated
    facts["test_parity"] = test_parity
    facts["panel_row"] = evaluate_panel(copies, design)
    return StudyResult(
        config=config,
        design=design,
        copies=copies,
        tables=tables,
        verdict=verdict,
        facts=facts,
    )


def _json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if np.isfinite(number) else None
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def write_study(result: StudyResult, directory: Path | str) -> dict[str, Path]:
    """Write every table as CSV and the verdict, design and versions as JSON."""
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}
    for name, table in result.tables.items():
        path = out / f"{name}.csv"
        table.to_csv(path, index=False)
        written[name] = path

    import Bio
    import rdkit

    report = {
        "verdict": result.verdict.label,
        "method_validated": result.verdict.method_validated,
        "reasons": list(result.verdict.reasons),
        "facts": result.facts,
        "design": {
            "top_k": result.design.top_k,
            "noise_trials": result.design.noise_trials,
            "noise_scale": result.design.noise_scale,
            "permutation_draws": result.design.permutation_draws,
            "seed": result.design.seed,
        },
        "config": result.config.to_dict(),
        "versions": {
            "exitscan": __version__,
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "biopython": Bio.__version__,
            "rdkit": rdkit.__version__,
        },
        "panel": [
            {
                "key": m.key,
                "role": m.role,
                "attachment_status": m.attachment_status,
                "entries": list(m.entry_ids),
            }
            for m in {c.member.key: c.member for c in result.copies}.values()
        ],
    }
    path = out / "report.json"
    path.write_text(json.dumps(_json_ready(report), indent=2, sort_keys=True))
    written["report"] = path
    return written
