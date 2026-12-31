"""The experimental panel: what is being tested, and against what.

This file is the experimental design, written down. It holds no logic. Every
entry is a claim about the published literature, each with its source, and each
is used in one of three ways:

* the **test** ligand is the one the question is about;
* **positive controls** are warheads that have actually been built into
  degraders, with the attachment position reported in a paper whose full text
  was read. They are the method's validation: a method that cannot rediscover a
  known answer has not earned the right to propose a new one. Only these set
  the acceptance thresholds;
* **references** are other ligands of the same target. They are analysed and
  reported for context, but nothing is validated against them and they set no
  threshold, because no verified attachment position exists for them;
* the **negative control** is a ligand that is physically incapable of carrying
  a linker, which fixes the bottom of the scale. Without it, a "good" score has
  no floor to be good relative to.

Every attachment annotation carries an explicit evidence status, so an
unverified claim cannot be mistaken for a verified one: "published" means the
position is stated in a paper that was checked, "unverified" means it is
believed but no source was confirmed, "hypothesis" means it is this study's own
suggestion, and "none" means there is no annotation.

The known attachment positions are given as SMARTS patterns rather than atom
names. Atom names differ between components and are assigned by whoever
deposited the structure; a SMARTS pattern says what the chemical group *is*, so
the same annotation applies to any structure of the same ligand and cannot be
quietly tuned to match a result.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["PANEL", "PanelMember", "Role", "Status"]

Role = str  # "test" | "positive_control" | "reference" | "negative_control"
Status = str  # "published" | "unverified" | "hypothesis" | "none"


@dataclass(frozen=True, slots=True)
class PanelMember:
    """One ligand in the panel, with what the literature says about it."""

    key: str
    role: Role
    ligand_code: str
    entry_ids: tuple[str, ...]
    common_name: str
    target: str
    # The group a published degrader attaches its linker to, as SMARTS.
    known_attachment_smarts: tuple[str, ...] = ()
    known_attachment_description: str = ""
    # How far the annotation above can be trusted; see the module docstring.
    attachment_status: Status = "none"
    literature: str = ""
    sources: tuple[str, ...] = ()
    # What a correct method must conclude. Checked explicitly by the analysis.
    expected_verdict: str = ""

    @property
    def has_annotation(self) -> bool:
        """Some group is marked, whatever the evidence for it."""
        return bool(self.known_attachment_smarts)

    @property
    def has_known_answer(self) -> bool:
        """A group is marked and a checked source says a linker goes there.

        Only these members may be used to validate the method.
        """
        return self.has_annotation and self.attachment_status == "published"


# Tetrahydropyran (oxane): a six-membered ring, one oxygen, five carbons, all
# saturated. Written atom by atom so it cannot match a pyran or a sugar.
_OXANE = "[#8;R1]1[#6;X4][#6;X4][#6;X4][#6;X4][#6;X4]1"

# Morpholine: six-membered, one oxygen and one nitrogen, para to each other.
_MORPHOLINE = "[#7;R1]1[#6;X4][#6;X4][#8;R1][#6;X4][#6;X4]1"

# A gem-dimethyl quaternary carbon inside a ring.
_GEM_DIMETHYL = "[#6;X4;R]([CH3])([CH3])"

# A tertiary alcohol on a ring carbon that also carries a methyl: the
# 4-methyl-4-hydroxycyclohexyl motif.
_METHYL_CARBINOL = "[OX2H][#6;X4;R]([CH3])"


PANEL: tuple[PanelMember, ...] = (
    PanelMember(
        key="sonrotoclax",
        role="test",
        ligand_code="98I",
        entry_ids=("8HOG", "8HOH", "8HOI"),
        common_name="sonrotoclax (BGB-11417)",
        target="BCL-2",
        known_attachment_smarts=(_METHYL_CARBINOL,),
        known_attachment_description=(
            "4-methyl-4-hydroxycyclohexyl, which sits where venetoclax's "
            "tetrahydropyran sits in the groove: a structural analogy drawn by "
            "this study, not a published attachment point"
        ),
        attachment_status="hypothesis",
        literature="no published degrader; this is the question under test",
        expected_verdict="unknown - this is what the experiment decides",
    ),
    PanelMember(
        key="venetoclax",
        role="reference",
        ligand_code="LBM",
        entry_ids=("6O0K",),
        common_name="venetoclax (ABT-199)",
        target="BCL-2",
        known_attachment_smarts=(_OXANE,),
        known_attachment_description=(
            "tetrahydropyran: believed to be solvent exposed, but no source "
            "stating that a linker was attached there was confirmed"
        ),
        attachment_status="unverified",
        literature=(
            "Bricelj et al., Chemistry 2024, 10.1002/chem.202400430, reports "
            "venetoclax-based BCL-2 PROTACs that did not give a potent, "
            "selective degrader. Its abstract does not state an attachment "
            "position, so this entry is a reference and is not used to validate "
            "the method"
        ),
        sources=("10.1002/chem.202400430",),
        expected_verdict="not scored - no verified attachment position",
    ),
    PanelMember(
        key="navitoclax",
        role="positive_control",
        ligand_code="1XJ",
        entry_ids=("4LVT", "6QGH"),
        common_name="navitoclax (ABT-263)",
        target="BCL-2 / BCL-xL",
        known_attachment_smarts=(_MORPHOLINE, _GEM_DIMETHYL),
        known_attachment_description=(
            "morpholine (DT2216, as piperazine) and one methyl of the "
            "cyclohexene gem-dimethyl (753b)"
        ),
        attachment_status="published",
        literature=(
            "Lv et al., Nat Commun 2021, 10.1038/s41467-021-27210-x (full text "
            "read): DT2216 uses 'the morpholine linker position' of ABT-263, "
            "swapped for piperazine, and 753b uses 'one of the two methyl "
            "groups on the cyclohexene ring'. DT2216 itself: Khan et al., Nat "
            "Med 2019, 10.1038/s41591-019-0668-z. Caveat: DT2216 is a "
            "BCL-xL-selective degrader and Lv et al. report it does not induce "
            "a BCL-2 ternary complex, while 753b degrades both. These positions "
            "are therefore validated as places a linker can be carried with "
            "binding retained, not as places that degrade BCL-2"
        ),
        sources=("10.1038/s41467-021-27210-x", "10.1038/s41591-019-0668-z"),
        expected_verdict="viable - two published degraders, two positions",
    ),
    PanelMember(
        key="venetoclax_analogue",
        role="reference",
        ligand_code="1Y1",
        entry_ids=("4MAN",),
        common_name="venetoclax analogue with dimethylaminoethoxy biphenyl",
        target="BCL-2",
        known_attachment_smarts=(),
        known_attachment_description="",
        literature=(
            "same chemical series as venetoclax; kept as a reference for how the "
            "method behaves on a second structure of that scaffold. No degrader "
            "has been built from this compound, so it validates nothing"
        ),
        expected_verdict="not scored - no verified attachment position",
    ),
    PanelMember(
        key="biotin",
        role="negative_control",
        ligand_code="BTN",
        entry_ids=("1STP",),
        common_name="biotin in streptavidin",
        target="streptavidin",
        known_attachment_smarts=(),
        known_attachment_description="",
        literature=(
            "the textbook fully enclosed ligand; its valerate tail is the only "
            "part that reaches solvent, which is why biotinylation reagents "
            "all attach there and nowhere else"
        ),
        expected_verdict=(
            "mostly buried - a near-zero floor for exposure and escape, with "
            "the valerate tail the sole exception"
        ),
    ),
)
