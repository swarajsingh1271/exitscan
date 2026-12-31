"""Tunable parameters for the whole pipeline.

Every number that changes a result lives here, in a frozen dataclass, and is
written verbatim into the provenance block of every run. Nothing downstream
invents a constant of its own: if a module needs a threshold, it takes it as an
argument from one of these objects.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

__all__ = [
    "ContactParams",
    "EscapeParams",
    "ExperimentDesign",
    "LysineParams",
    "NoiseParams",
    "PipelineConfig",
    "ProbeParams",
    "SasaParams",
    "ScoreWeights",
]


def _as_jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, tuple):
        return list(value)
    return value


@dataclass(frozen=True, slots=True)
class SasaParams:
    """Shrake-Rupley solvent accessible surface area settings.

    probe_radius is the radius of the rolling sphere in Angstrom; 1.40 is the
    conventional radius of a water molecule. n_points is how many points are
    placed on each atom's sphere, so it sets the quantisation of the answer:
    one point is worth 4*pi*r^2/n_points of area, roughly 0.1 A^2 per point for
    carbon at n_points=960. Raise it if you need per-atom areas to settle to
    better than ~0.5 A^2, at linear cost in runtime.
    """

    probe_radius: float = 1.40
    n_points: int = 960
    # An atom whose surface area is below this even with nothing else present
    # is buried by its own ligand, so "fraction still exposed" is undefined for
    # it and is reported as missing rather than as a misleading ratio.
    min_free_area: float = 0.15

    def __post_init__(self) -> None:
        if self.probe_radius <= 0.0:
            raise ValueError("probe_radius must be positive")
        if self.n_points < 12:
            raise ValueError("n_points must be at least 12 to cover a sphere")
        if self.min_free_area < 0.0:
            raise ValueError("min_free_area must not be negative")


@dataclass(frozen=True, slots=True)
class ProbeParams:
    """How far a linker is allowed to be traced out of the pocket.

    A candidate exit vector is walked outwards in `step` increments. At every
    point a sphere of `probe_radius` is placed and tested against the protein
    and against the rest of the ligand. The walk stops at the first clash, and
    the distance reached is the vector's clash-free depth.

    probe_radius defaults to the van der Waals radius of carbon, because the
    first atom of any real linker is almost always a carbon, nitrogen or oxygen
    and carbon is the largest of the three.

    clash_tolerance is subtracted from the sum of the two radii before the
    comparison. Crystal structures routinely show heavy-atom contacts a few
    tenths of an Angstrom inside the formal van der Waals sum, and a linker is
    free to relax the protein slightly, so a strict sum rejects vectors that
    chemistry accepts. 0.4 A is deliberately permissive; set it to 0.0 for the
    strict geometric answer and compare the two.
    """

    first_atom_distance: float = 1.45
    step: float = 0.25
    max_length: float = 8.0
    probe_radius: float = 1.70
    clash_tolerance: float = 0.4
    cone_half_angle_deg: float = 30.0
    cone_directions: int = 64
    cone_test_length: float = 3.0
    environment_margin: float = 6.0
    # Ligand atoms within this many bonds of the atom a vector leaves from are
    # not counted as obstacles: they are the atoms the linker is replacing or
    # sitting next to, not something it has to get past.
    bonded_exclusion_depth: int = 2

    def __post_init__(self) -> None:
        if self.step <= 0.0:
            raise ValueError("step must be positive")
        if self.bonded_exclusion_depth < 0:
            raise ValueError("bonded_exclusion_depth must not be negative")
        if self.first_atom_distance <= 0.0:
            raise ValueError("first_atom_distance must be positive")
        if self.max_length < self.first_atom_distance:
            raise ValueError(
                "max_length must be at least first_atom_distance, otherwise no "
                "probe point is ever placed"
            )
        if self.clash_tolerance < 0.0:
            raise ValueError("clash_tolerance must not be negative")
        if not 0.0 < self.cone_half_angle_deg <= 90.0:
            raise ValueError("cone_half_angle_deg must be in (0, 90]")
        if self.cone_directions < 1:
            raise ValueError("cone_directions must be at least 1")
        if self.cone_test_length <= 0.0:
            raise ValueError("cone_test_length must be positive")


@dataclass(frozen=True, slots=True)
class EscapeParams:
    """How far a linker must travel before it is genuinely out of the pocket.

    The straight-line probe answers a local question and saturates: a vector
    that clears the whole search length is indistinguishable from one that
    clears twice it. This parameter set governs the path search that replaces
    it, which asks whether a chain starting at a given position can reach bulk
    solvent at all, and how much of itself it spends getting there.

    spacing is the grid resolution. 0.8 A is about half a bond length, fine
    enough that no real channel is missed and coarse enough that the grid for a
    protein domain stays inside a few hundred megabytes.

    bulk_clearance defines "out". A point this far from every heavy atom is in
    solvent rather than in a groove; 6.0 A is just over two water layers, which
    is where a linker stops feeling the protein's surface.

    linker_radius and clash_tolerance mean what they do for the straight probe
    and default to the same values, so the two tests are consistent with one
    another by construction rather than by coincidence.
    """

    spacing: float = 0.8
    linker_radius: float = 1.70
    clash_tolerance: float = 0.4
    first_atom_distance: float = 1.45
    bulk_clearance: float = 6.0
    max_path_length: float = 40.0
    padding_margin: float = 4.0
    # Distance one chain atom advances along a fully extended chain: a 1.53 A
    # C-C bond projected at the tetrahedral angle. Converts a path length in
    # Angstrom into a count of linker atoms.
    rise_per_atom: float = 1.25

    def __post_init__(self) -> None:
        if self.spacing <= 0.0:
            raise ValueError("spacing must be positive")
        if self.rise_per_atom <= 0.0:
            raise ValueError("rise_per_atom must be positive")
        if self.spacing > 1.5:
            raise ValueError(
                "a spacing above 1.5 A is coarser than a bond and would miss "
                "real channels"
            )
        if self.bulk_clearance <= 0.0:
            raise ValueError("bulk_clearance must be positive")
        if self.max_path_length <= 0.0:
            raise ValueError("max_path_length must be positive")
        if self.clash_tolerance < 0.0:
            raise ValueError("clash_tolerance must not be negative")


@dataclass(frozen=True, slots=True)
class ContactParams:
    """Which protein residues count as neighbours of a ligand atom."""

    cutoff: float = 4.5

    def __post_init__(self) -> None:
        if self.cutoff <= 0.0:
            raise ValueError("cutoff must be positive")


@dataclass(frozen=True, slots=True)
class LysineParams:
    """What counts as an accessible lysine.

    A free lysine amine exposes roughly 45 A^2. Published analyses of
    ubiquitination-site accessibility treat a few tens of A^2 as the point at
    which a side chain is available rather than packed. The raw areas are
    always reported, so this is a reporting band, not a physical limit.
    """

    exposed_area: float = 20.0

    def __post_init__(self) -> None:
        if self.exposed_area < 0.0:
            raise ValueError("exposed_area must not be negative")


@dataclass(frozen=True, slots=True)
class NoiseParams:
    """A model of coordinate uncertainty, for Monte Carlo repeat trials.

    The pipeline is deterministic: the same file always gives the same answer,
    so running it twice is not a replicate. Real replication comes from
    independent structures, of which there are few. This adds a second source:
    each trial displaces every *protein* atom by a random vector drawn from a
    normal distribution whose standard deviation per axis is
    ``scale * sqrt(B / (8 pi^2))``, the root-mean-square displacement that the
    atom's own B-factor reports. The ligand is left alone, so its chemistry and
    geometry are unchanged and only the environment it sits in is uncertain.

    This is an uncertainty model, not molecular dynamics: B-factors absorb
    static disorder and refinement artefacts as well as motion, and atoms move
    independently here when real ones move together. scale = 0 disables it;
    the sweep over scale is part of the analysis rather than a fixed choice.
    """

    scale: float = 0.0
    seed: int = 0

    def __post_init__(self) -> None:
        if self.scale < 0.0:
            raise ValueError("scale must not be negative")

    @property
    def enabled(self) -> bool:
        return self.scale > 0.0


@dataclass(frozen=True, slots=True)
class ExperimentDesign:
    """Choices that define the experiment rather than the measurement.

    Kept apart from `PipelineConfig` because they do not change what one run
    computes; they change how the runs are judged. They are recorded in the
    report so a reader can see what was decided and what was left to the data.

    top_k          how many top-ranked positions a published attachment group
                   must appear in for the method to count as having found it.
                   With about 35 candidate positions and about 6 marked, the
                   chance of this happening by luck is about 40%, so this
                   criterion is weak evidence on its own, which the report says.
    noise_trials   Monte Carlo repeats per structure.
    noise_scale    multiplier on the B-factor-derived displacement.
    permutation_draws   draws in the connected-group permutation test.
    seed           the single seed every random step derives from.
    """

    top_k: int = 3
    noise_trials: int = 20
    noise_scale: float = 1.0
    permutation_draws: int = 20000
    seed: int = 20261217

    def __post_init__(self) -> None:
        if self.top_k < 1:
            raise ValueError("top_k must be at least 1")
        if self.noise_trials < 1:
            raise ValueError("noise_trials must be at least 1")
        if self.noise_scale <= 0.0:
            raise ValueError("noise_scale must be positive")
        if self.permutation_draws < 100:
            raise ValueError("permutation_draws must be at least 100")


@dataclass(frozen=True, slots=True)
class ScoreWeights:
    """Relative weights of the three independent pieces of evidence.

    exposure  - fraction of the atom's own surface still reachable by water
                when the complex is formed. Answers "is this position on the
                outside of the complex at all".
    depth     - how far a linker can travel in a straight line from that
                position before it hits something. Answers "is there room for
                the first few atoms of a linker".
    openness  - fraction of directions in a cone about the exit vector that are
                clash-free. Answers "is the escape route a narrow tunnel or an
                open face", which decides how much the linker has to be
                pre-organised.

    The three are scaled to [0, 1] before mixing, so the weights are directly
    comparable. They are not normalised to sum to 1 for you: if you want a
    pure-exposure ranking, set the other two to 0.
    """

    exposure: float = 0.40
    depth: float = 0.40
    openness: float = 0.20

    def __post_init__(self) -> None:
        if min(self.exposure, self.depth, self.openness) < 0.0:
            raise ValueError("weights must not be negative")
        if self.exposure + self.depth + self.openness <= 0.0:
            raise ValueError("at least one weight must be positive")

    @property
    def total(self) -> float:
        return self.exposure + self.depth + self.openness


@dataclass(frozen=True, slots=True)
class PipelineConfig:
    """Everything one run of the pipeline needs to know.

    entry_id and ligand_code are the only two values a user normally supplies.
    Leaving ligand_code as None makes the pipeline pick the largest non-solvent
    component in the entry and say in its log which one it chose, which is the
    right default for a structure you have not looked at yet.

    entry_id may be None only for a settings template, such as the one the
    multi-structure study starts from and then fills in once per copy. Running
    the pipeline on a config without one is an error (see `require_entry_id`).
    """

    entry_id: str | None = None
    ligand_code: str | None = None
    chain_id: str | None = None
    assembly_chains: str = "contacting"
    model_index: int = 0
    cache_dir: Path = Path(".exitscan_cache")
    output_dir: Path = Path("results")
    sasa: SasaParams = field(default_factory=SasaParams)
    probe: ProbeParams = field(default_factory=ProbeParams)
    escape: EscapeParams = field(default_factory=EscapeParams)
    contacts: ContactParams = field(default_factory=ContactParams)
    weights: ScoreWeights = field(default_factory=ScoreWeights)
    lysines: LysineParams = field(default_factory=LysineParams)
    noise: NoiseParams = field(default_factory=NoiseParams)

    _ASSEMBLY_CHOICES = ("contacting", "selected", "all")

    def __post_init__(self) -> None:
        if self.entry_id is not None and not self.entry_id.strip():
            raise ValueError("entry_id must not be empty")
        if self.assembly_chains not in self._ASSEMBLY_CHOICES:
            raise ValueError(
                f"assembly_chains must be one of {self._ASSEMBLY_CHOICES}, "
                f"got {self.assembly_chains!r}"
            )
        if self.model_index < 0:
            raise ValueError("model_index must not be negative")
        # Normalise identifiers once, here, so no other module has to remember
        # whether the PDB writes its codes in upper or lower case.
        if self.entry_id is not None:
            object.__setattr__(self, "entry_id", self.entry_id.strip().upper())
        if self.ligand_code is not None:
            object.__setattr__(self, "ligand_code", self.ligand_code.strip().upper())
        if self.chain_id is not None:
            object.__setattr__(self, "chain_id", self.chain_id.strip())
        object.__setattr__(self, "cache_dir", Path(self.cache_dir).expanduser())
        object.__setattr__(self, "output_dir", Path(self.output_dir).expanduser())

    def require_entry_id(self) -> str:
        """The entry to analyse, or an error if this config is only a template."""
        if self.entry_id is None:
            raise ValueError(
                "this configuration has no entry_id; set one before running"
            )
        return self.entry_id

    def with_overrides(self, **changes: Any) -> PipelineConfig:
        """Return a copy with some fields replaced, validation included."""
        return replace(self, **changes)

    def to_dict(self) -> dict[str, Any]:
        """A JSON-safe snapshot, for the provenance block of a run."""
        raw = asdict(self)
        return {key: _as_jsonable(value) for key, value in raw.items()}
