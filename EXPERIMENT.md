# Can sonrotoclax serve as a PROTAC warhead for BCL-2?

A structural test with positive and negative controls, run on every published
co-crystal structure of sonrotoclax, followed by an audit of the first version
of this analysis. The audit found real errors, which are corrected here and
listed in section 8.

## The answer

**A qualified yes: sonrotoclax has exit positions of the same kind as warheads
already built into BCL-xL/BCL-2 degraders, and clearly unlike a ligand that is
fully enclosed. This is evidence of structural plausibility. It is not evidence
that a sonrotoclax PROTAC would degrade BCL-2, and it is weaker than the first
version of this document claimed.**

What supports it:

- At the default settings, all 6 crystallographic copies of sonrotoclax clear the
  *separation* bar (clearly on the working side of the gap between navitoclax
  and biotin), and 3 of 6 also match the weakest verified positive control.
- The method recovers the published navitoclax attachment atoms better than
  chance (p = 0.003 at the strictest level of independence).
- Sonrotoclax is not close to the negative control on either measure.

What limits it, in decreasing order of weight:

1. **One verified control ligand.** Only navitoclax has an attachment position
   confirmed from a source that was read. It counts as one ligand however many
   copies there are, so "the method is validated" rests on a single molecule.
2. **The method barely beats the trivial baseline.** Selecting by solvent
   exposure alone finds 4 of 6 published atoms; the method finds 5 of 6. That is a one-atom
   difference, and exposure alone is itself significant (p = 0.039).
3. **The verdict is not robust to parameter choices.** Of the 14 other
   parameter settings tried, 8 give the same verdict; 4 give only partial
   support and 2 give none (section 5.5).
4. **Coordinate uncertainty matters.** When the protein atoms are moved by
   amounts consistent with their B-factors, the test ligand's copies clear the
   separation bar in between 10% and 100% of trials, depending on the copy
   (section 5.4).
5. **The structural hypothesis was not confirmed.** The tetrahydropyran-region
   position that motivated the project ranks 5th to 13th, not first.
6. **Navitoclax's published attachment sites come from BCL-xL degraders**; one
   of those degraders (DT2216) does not induce a BCL-2 ternary complex.
7. **n = 1 test ligand, one protein, computed geometry only.** Nothing here
   measures ubiquitination, ternary complex formation, cell permeability or
   degradation.

---

## 1. The question, and what this can and cannot answer

A PROTAC warhead must keep binding the target while carrying a linker to an E3
ligase. Three structural conditions are necessary:

1. a position that can hold a linker without being load-bearing for binding;
2. a clash-free path from that position to bulk solvent;
3. an accessible lysine on the target to receive ubiquitin.

Each can be estimated from a co-crystal structure. None is sufficient: whether a
molecule degrades its target depends on the ternary complex, cooperativity, E3
choice, linker chemistry and cell biology, none of which is modelled. A "yes"
here therefore means *the necessary geometry is present*, never *it will work*.

**Hypothesis.** At least one sonrotoclax position meets the standard set by a
warhead with a verified attachment position.
**Null.** Sonrotoclax resembles the fully enclosed negative control more than
the verified positive control.

## 2. Design

### Variables

| | |
|---|---|
| **Independent** | the ligand and its role: test (sonrotoclax), verified positive control (navitoclax), negative control (biotin), unverified references (venetoclax and an analogue) |
| **Dependent** | `viable_fraction`: the share of substitutable ligand atoms with a clash-free exit; `min_escape_atoms`: linker atoms needed to leave the pocket along the best exit |
| **Controlled** | one code version, one parameter set for every ligand, the same structure-preparation steps, the same random seeds |
| **Not used for inference** | best exit score and best exposure (both reach their ceiling of 1.0 for several ligands, so they cannot separate anything), and absolute counts of viable atoms (they scale with molecule size; biotin has 11 substitutable atoms, the drugs about 36 to 39) |

### Replication, kept honest

There are three different things that could be called a replicate, and they are
not interchangeable.

| Level | What it is | Independent evidence about chemistry? |
|---|---|---|
| Crystal copies | several copies of one ligand in one crystal | No: same molecule, same crystal |
| Crystal entries | different crystals of one ligand | Partly: same molecule, different packing and resolution |
| **Ligands** | different molecules | **Yes, and there are very few** |
| Noise trials | the same structure with protein atoms displaced by their B-factors (20 trials per copy, scale 1.0) | No: measures sensitivity to coordinate error only |
| Parameter settings | the whole panel re-run with one setting changed | No: measures dependence on analysis choices |

Every enrichment statistic is therefore reported at three levels of
independence, and the **ligand level carries the conclusion**.

### Panel

| Role | Ligand | Structures | Evidence for its attachment position |
|---|---|---|---|
| Test | sonrotoclax (98I) | 8HOG, 8HOH, 8HOI (6 copies) | hypothesis only: tetrahydropyran region. Never used to validate. |
| Positive control | navitoclax (1XJ) | 4LVT (2 copies), 6QGH (1 copy) | **published and read**: morpholine (DT2216, as piperazine) and one methyl of the cyclohexene gem-dimethyl (753b) |
| Reference | venetoclax (LBM) | 6O0K | **unverified**: the tetrahydropyran-to-piperidine claim could not be confirmed from the paper's abstract, and the paper reports no potent selective BCL-2 PROTAC. Reported, never scored. |
| Reference | venetoclax analogue (1Y1) | 4MAN (2 copies) | none. Reported, never scored. |
| Negative control | biotin (BTN) | 1STP | fully enclosed ligand in streptavidin (different protein family, 16 heavy atoms: a size confound) |

Crystal resolutions range from 1.62 to 2.60 Å and differ by ligand, which is a
confound that this design cannot remove:

| Entry | Ligand | Resolution (Å) |
|---|---|---|
| 8HOG | sonrotoclax | 1.80 |
| 8HOH | sonrotoclax | 1.90 |
| 8HOI | sonrotoclax | 2.25 |
| 6O0K | venetoclax | 1.62 |
| 4LVT | navitoclax | 2.05 |
| 6QGH | navitoclax | 2.00 |
| 4MAN | venetoclax_analogue | 2.07 |
| 1STP | biotin | 2.60 |

### How the answer is decided

The rule is a single function (`decide` in `src/exitscan/study.py`) applied
identically to the default run and to every sensitivity variant.

1. *The method must validate first*, at the ligand level: the published atoms
   must be enriched among the positions called viable (one-sided p < 0.05), the
   method must find at least as many as exposure alone, and the published group
   must be rediscovered in every control copy. Otherwise the answer is NOT
   VALIDATED and nothing is said about sonrotoclax.
2. *Two bars come from the controls*, not from judgement: **parity** is the
   weakest verified positive control; **separation** is midway between that and
   the negative control.
3. SUPPORTED needs every test copy to clear separation and at least half to
   clear parity. PARTIALLY SUPPORTED needs at least half to clear separation.
   Otherwise NOT SUPPORTED.

**This rule was written after an exploratory run of the panel had shown roughly
what the numbers look like, and the choice of enrichment at the ligand level as
the headline was made after an earlier version used a pooled test that turned out
to be pseudoreplicated.** The study is therefore exploratory in the strict sense,
not a pre-registered confirmatory test. What the rule does guarantee is that it
is applied identically everywhere and cannot be changed after the final numbers
appear without the change being visible in the code.

## 3. Per-copy measurements

| Ligand | Role | Entry | Chain | Resolution (Å) | Viable / substitutable | Viable fraction | Min. escape (linker atoms) |
|---|---|---|---|---|---|---|---|
| sonrotoclax | test | 8HOG | A | 1.800 | 10/39 | 0.256 | 4.560 |
| sonrotoclax | test | 8HOH | A | 1.900 | 12/39 | 0.308 | 4.560 |
| sonrotoclax | test | 8HOI | A | 2.250 | 9/39 | 0.231 | 4.920 |
| sonrotoclax | test | 8HOI | B | 2.250 | 8/39 | 0.205 | 5.800 |
| sonrotoclax | test | 8HOI | C | 2.250 | 11/39 | 0.282 | 5.400 |
| sonrotoclax | test | 8HOI | D | 2.250 | 12/39 | 0.308 | 5.400 |
| venetoclax | reference | 6O0K | A | 1.620 | 10/33 | 0.303 | 4.720 |
| navitoclax | positive_control | 4LVT | A | 2.050 | 10/36 | 0.278 | 5.600 |
| navitoclax | positive_control | 4LVT | B | 2.050 | 12/36 | 0.333 | 3.280 |
| navitoclax | positive_control | 6QGH | A | 2.000 | 10/36 | 0.278 | 4.320 |
| venetoclax_analogue | reference | 4MAN | A | 2.070 | 11/36 | 0.306 | 5.400 |
| venetoclax_analogue | reference | 4MAN | B | 2.070 | 11/36 | 0.306 | 4.760 |
| biotin | negative_control | 1STP | A | 2.600 | 1/11 | 0.091 | 7.120 |

Per ligand (mean over copies):

| Ligand | Role | Copies | Viable fraction (mean) | min | max | Min. escape (mean) | max |
|---|---|---|---|---|---|---|---|
| sonrotoclax | test | 6 | 0.265 | 0.205 | 0.308 | 5.107 | 5.800 |
| venetoclax | reference | 1 | 0.303 | 0.303 | 0.303 | 4.720 | 4.720 |
| navitoclax | positive_control | 3 | 0.296 | 0.278 | 0.333 | 4.400 | 5.600 |
| venetoclax_analogue | reference | 2 | 0.306 | 0.306 | 0.306 | 5.080 | 5.400 |
| biotin | negative_control | 1 | 0.091 | 0.091 | 0.091 | 7.120 | 7.120 |

Positive-control and sonrotoclax fractions overlap heavily (about 0.21 to 0.33
against 0.28 to 0.33). The only sharp separation is from biotin.

## 4. Does the method recover answers that are already known?

### 4.1 Rediscovery

For each navitoclax copy: is a published atom ranked in the top 3 *and* called
viable?

| Ligand | Entry | Chain | Candidates | Best rank of a published atom | Published atoms in top 3 | Published atoms called viable | Passed | Chance of passing by luck |
|---|---|---|---|---|---|---|---|---|
| navitoclax | 4LVT | A | 36 | 1.000 | C36 C38 | C35 C36 C38 C40 C41 | yes | 0.431 |
| navitoclax | 4LVT | B | 36 | 3.000 | C36 | C35 C36 C37 C38 C40 C41 | yes | 0.431 |
| navitoclax | 6QGH | A | 36 | 2.000 | C40 C41 | C35 C36 C37 C38 C40 C41 | yes | 0.431 |

All pass, but the last column says how much a pass is worth: a random ranking
would do the same about 43% of the time. For the two independent navitoclax
crystals the chance that both pass by luck is 0.19. This check is
**weak evidence**, and the first version of this document called it about 8%,
which was wrong.

### 4.2 Enrichment, at three levels of independence, against a baseline

The "exposure only" rows select the same number of atoms, ranked by solvent
exposure alone, so the two are compared at equal selectivity.

| Independence level | Units | Selection rule | Published atoms selected | Atoms selected | Odds ratio | p (one-sided Fisher) |
|---|---|---|---|---|---|---|
| copies | 3 | method: viable | 17/18 | 32 | 85.0 | 3.1e-10 |
| copies | 3 | method: top-k | 5/18 | 9 | 8.3 | 0.006 |
| copies | 3 | exposure only: same count as viable | 12/18 | 32 | 7.0 | 4.1e-04 |
| copies | 3 | exposure only: top-k | 1/18 | 9 | 0.6 | 0.819 |
| entries | 2 | method: viable | 11/12 | 20 | 62.3 | 5.8e-07 |
| entries | 2 | method: top-k | 4/12 | 6 | 14.5 | 0.006 |
| entries | 2 | exposure only: same count as viable | 8/12 | 20 | 8.0 | 0.002 |
| entries | 2 | exposure only: top-k | 1/12 | 6 | 1.0 | 0.680 |
| ligands | 1 | method: viable | 5/6 | 10 | 25.0 | 0.003 |
| ligands | 1 | method: top-k | 2/6 | 3 | 14.5 | 0.066 |
| ligands | 1 | exposure only: same count as viable | 4/6 | 10 | 8.0 | 0.039 |
| ligands | 1 | exposure only: top-k | 0/6 | 3 | 0.0 | 1.000 |

Reading this table honestly:

- At the **copy** level the method looks extremely strong (odds ratio 85), but that counts
  one ligand three times and treats neighbouring atoms as independent. It is not
  a valid p-value and is shown only to document how the first version of this
  analysis reached a p-value around 1e-10 (5e-10 with the other ligands counted in).
- At the **ligand** level (one ligand, six candidate atoms known): method
  5/6 (p = 0.003); exposure alone 4/6 (p = 0.039). **The method beats chance
  and is no worse than exposure alone, but its margin over exposure is one
  atom.** The method's extra ingredients (depth, openness, escape path) do not
  yet show a measurable advantage on this evidence.
- Selecting only the top 3 by the method's score is weaker still at the
  ligand level (p = 0.066), because three positions cannot cover a nine-atom group.

### 4.3 A test that respects the shape of the answer

Atoms of a group are neighbours, so a Fisher test on atoms overstates the
evidence. The permutation test asks whether the published group is selected more
than a random *connected* group of the same size on the same molecule
(20000 draws, seed 20261217):

| Level | Selection rule | Published atoms selected | Expected for a random group of the same shape | p |
|---|---|---|---|---|
| entries | method: viable | 11/18 | 2.45 | 5.0e-05 |
| entries | exposure only: same count as viable | 8/18 | 2.43 | 0.002 |
| entries | method: top-k | 4/18 | 0.74 | 0.019 |
| ligands | method: viable | 5/9 | 1.23 | 0.010 |
| ligands | exposure only: same count as viable | 4/9 | 1.22 | 0.036 |
| ligands | method: top-k | 2/9 | 0.41 | 0.106 |

The conclusion is the same and the margins are modest: the method clears the
chance level, and exposure alone clears it too, with a smaller margin.

## 5. Results for the test ligand

### 5.1 The bars

| Metric | Better is | Parity bar (weakest verified positive control) | Separation bar (midway to negative control) |
|---|---|---|---|
| viable_fraction | higher | 0.278 | 0.184 |
| min_escape_atoms | lower | 5.600 | 6.360 |

### 5.2 Sonrotoclax against the bars

| Entry | Chain | Resolution (Å) | Viable fraction | Min. escape (atoms) | Clears separation bar | Clears parity bar |
|---|---|---|---|---|---|---|
| 8HOG | A | 1.800 | 0.256 | 4.560 | yes | no |
| 8HOH | A | 1.900 | 0.308 | 4.560 | yes | yes |
| 8HOI | A | 2.250 | 0.231 | 4.920 | yes | no |
| 8HOI | B | 2.250 | 0.205 | 5.800 | yes | no |
| 8HOI | C | 2.250 | 0.282 | 5.400 | yes | yes |
| 8HOI | D | 2.250 | 0.308 | 5.400 | yes | yes |

### 5.3 Interpretation of the pattern

Every copy clears the separation bar; 3 of 6 clear the parity bar. All
three copies that miss parity fall short on `viable_fraction` (0.21 to 0.26
against a bar of 0.28), and 8HOI B also needs more linker atoms to escape than
the bar allows (5.80 against 5.60). In those copies fewer of the ligand's
positions have a clear exit than in the weakest navitoclax copy. Copies of one crystal (8HOI A to D) disagree with each other (viable
fractions 0.21 to 0.31), so the spread between copies is mostly crystallography,
not chemistry.

### 5.4 Repeat trials under coordinate uncertainty

Each copy was re-analysed 20 times with every protein atom displaced by a random
amount whose size follows from its B-factor (seeded, reproducible). The bars are
the ones from the unperturbed structures.

| Ligand | Role | Entry | Chain | Viable fraction (mean) | SD | Min. escape (mean) | Trials clearing separation | Trials clearing parity | Published group rediscovered |
|---|---|---|---|---|---|---|---|---|---|
| sonrotoclax | test | 8HOG | A | 0.25 | 0.03 | 5.07 | 0.90 | 0.25 | — |
| sonrotoclax | test | 8HOH | A | 0.28 | 0.03 | 5.14 | 1.00 | 0.50 | — |
| sonrotoclax | test | 8HOI | A | 0.23 | 0.03 | 5.66 | 0.65 | 0.05 | — |
| sonrotoclax | test | 8HOI | B | 0.16 | 0.02 | 5.40 | 0.10 | 0.00 | — |
| sonrotoclax | test | 8HOI | C | 0.28 | 0.03 | 5.10 | 0.90 | 0.70 | — |
| sonrotoclax | test | 8HOI | D | 0.30 | 0.02 | 4.90 | 0.95 | 0.80 | — |
| venetoclax | reference | 6O0K | A | 0.28 | 0.04 | 4.58 | 1.00 | 0.45 | — |
| navitoclax | positive_control | 4LVT | A | 0.27 | 0.02 | 4.56 | 0.90 | 0.50 | 1.00 |
| navitoclax | positive_control | 4LVT | B | 0.29 | 0.03 | 4.85 | 0.90 | 0.70 | 1.00 |
| navitoclax | positive_control | 6QGH | A | 0.23 | 0.03 | 5.02 | 0.90 | 0.10 | 1.00 |
| venetoclax_analogue | reference | 4MAN | A | 0.28 | 0.04 | 4.93 | 0.90 | 0.50 | — |
| venetoclax_analogue | reference | 4MAN | B | 0.26 | 0.03 | 5.40 | 0.80 | 0.30 | — |
| biotin | negative_control | 1STP | A | 0.07 | 0.07 | 6.26 | 0.00 | 0.00 | — |

What this shows:

- Controls are not immune: navitoclax copies clear the parity bar in only
  10% to 70% of trials. **The parity bar sits at the edge of what the
  data can resolve**, so "clears parity in 3 of 6 copies" is close to a coin
  flip for any ligand.
- The separation bar is more stable: navitoclax clears it in about 90% of
  trials. Sonrotoclax does similarly for four of six copies (90% to 100%), but
  chain 8HOI A (65%) and especially **8HOI B (10%)** do not. 8HOI B is also the
  sonrotoclax copy with the most buried ligand (79% buried) and the lowest
  viable fraction (0.21), so it was already the weakest copy before any noise.
- The published group is rediscovered in every trial for every navitoclax copy
  (rate 1.0), so rediscovery is not sensitive to noise, which is also why it is a
  weak test.

### 5.5 Sensitivity: the whole panel re-run, controls included

Each row changes one parameter, re-runs **all** ligands, and recomputes the bars
and the verdict from that setting's own controls. (The first version varied the
test ligand only, against a criterion that biotin also satisfied, so it could not
fail.)

| Setting | Published atoms found: method vs exposure alone (1 ligand) | Test copies clearing separation / parity (of 6) | Verdict under this setting |
|---|---|---|---|
| default | 5/6 vs 4/6 | 6 / 3 | SUPPORTED |
| clash_tolerance=0.0 | 3/6 vs 1/6 | 6 / 4 | SUPPORTED |
| clash_tolerance=0.2 | 5/6 vs 3/6 | 6 / 4 | SUPPORTED |
| clash_tolerance=0.8 | 6/6 vs 5/6 | 2 / 2 | NOT SUPPORTED |
| linker_radius=1.5 | 5/6 vs 4/6 | 4 / 4 | PARTIALLY SUPPORTED |
| linker_radius=1.9 | 5/6 vs 3/6 | 6 / 4 | SUPPORTED |
| grid_spacing=0.5 | 5/6 vs 4/6 | 5 / 0 | PARTIALLY SUPPORTED |
| grid_spacing=1.0 | 5/6 vs 4/6 | 5 / 0 | PARTIALLY SUPPORTED |
| bulk_clearance=4.0 | 5/6 vs 4/6 | 2 / 2 | NOT SUPPORTED |
| bulk_clearance=8.0 | 5/6 vs 4/6 | 4 / 3 | PARTIALLY SUPPORTED |
| sasa_points=240 | 5/6 vs 4/6 | 6 / 3 | SUPPORTED |
| sasa_points=3840 | 5/6 vs 4/6 | 6 / 3 | SUPPORTED |
| weights=equal | 5/6 vs 4/6 | 6 / 3 | SUPPORTED |
| weights=exposure-heavy | 5/6 vs 4/6 | 6 / 3 | SUPPORTED |
| weights=depth-heavy | 5/6 vs 4/6 | 6 / 3 | SUPPORTED |

- The method validates at every setting (published atoms enriched, never worse
  than exposure alone).
- **8 of 14 other settings reach the same SUPPORTED verdict; six do not.**
  Two give NOT SUPPORTED (clash tolerance 0.8 Å and bulk clearance 4 Å: only 2 of
  6 copies separate) and four give PARTIALLY SUPPORTED (a 1.5 Å linker atom, bulk
  clearance 8 Å, and both grid spacings). Changing the grid to 0.5 or 1.0 Å leaves
  5 of 6 copies separating but none matching parity, so the default grid is not
  a converged discretisation of the escape path.
- Scoring weights and surface-sampling density do not change anything, which is
  what they should do if the conclusion does not rest on the composite score.

### 5.6 Where does the hypothesised position rank?

The motivation for the project was the tetrahydropyran region of sonrotoclax.
Its best-ranked atoms in each copy:

| Entry | Chain | Best rank of the tetrahydropyran-region atoms | Atom | Called viable | Top-ranked atom |
|---|---|---|---|---|---|
| 8HOG | A | 8 | OBP | True | CBV |
| 8HOH | A | 7 | OBP | True | CBX |
| 8HOI | A | 5 | OBP | True | CBX |
| 8HOI | B | 13 | CBO | True | CBV |
| 8HOI | C | 7 | CBO | True | CBX |
| 8HOI | D | 6 | OBP | True | CBX |

It is viable in every copy but is never the top choice. The highest-ranked atoms
(CBV, CBX) sit on the saturated fused 6+4 ring system. **The data do not single
out the tetrahydropyran as the best attachment position.** (Which position
matters for the real molecule depends on binding and synthetic access, which a
geometric method cannot see.)

## 6. The second requirement: a lysine

Restricted to the chain the ligand is bound to. (The first version counted
lysines on neighbouring crystal copies and reported 6 lysines for 8HOI A and B
when the construct has only K17 and K22.)

| Ligand | Entry | Lysine (chain) | NZ SASA (Å²) | Exposed (≥ 20 Å²) | Distance to best exit point (Å) |
|---|---|---|---|---|---|
| sonrotoclax | 8HOG | LYS22 (A) | 3.5 | no | 22.4 |
| sonrotoclax | 8HOG | LYS17 (A) | 27.2 | yes | 34.3 |
| sonrotoclax | 8HOH | LYS22 (A) | 21.6 | yes | 21.5 |
| sonrotoclax | 8HOH | LYS17 (A) | 45.1 | yes | 34.6 |
| sonrotoclax | 8HOI | LYS22 (A) | 1.8 | no | 21.3 |
| sonrotoclax | 8HOI | LYS17 (A) | 37.6 | yes | 36.1 |
| sonrotoclax | 8HOI | LYS22 (B) | 22.8 | yes | 21.4 |
| sonrotoclax | 8HOI | LYS17 (B) | 10.9 | no | 32.7 |
| sonrotoclax | 8HOI | LYS22 (C) | 5.1 | no | 21.3 |
| sonrotoclax | 8HOI | LYS17 (C) | 28.3 | yes | 36.3 |
| sonrotoclax | 8HOI | LYS22 (D) | 8.5 | no | 21.8 |
| sonrotoclax | 8HOI | LYS17 (D) | 23.0 | yes | 36.4 |
| navitoclax | 4LVT | LYS20 (A) | 18.2 | no | 25.9 |
| navitoclax | 4LVT | LYS15 (A) | 36.2 | yes | 27.9 |
| navitoclax | 4LVT | LYS20 (B) | 33.0 | yes | 22.4 |
| navitoclax | 4LVT | LYS15 (B) | 34.5 | yes | 30.0 |
| navitoclax | 6QGH | LYS22 (A) | 4.8 | no | 22.1 |
| navitoclax | 6QGH | LYS212 (A) | 29.4 | yes | 31.8 |
| navitoclax | 6QGH | LYS17 (A) | 42.5 | yes | 35.5 |
| biotin | 1STP | LYS121 (A) | 55.4 | yes | 16.9 |
| biotin | 1STP | LYS80 (A) | 45.2 | yes | 18.2 |
| biotin | 1STP | LYS132 (A) | 19.3 | no | 23.2 |

Verified against UniProt P10415 (239 residues): human BCL-2 has only four
lysines, K17, K22, K218 and K239, and the last two are in the C-terminal
membrane anchor, which the crystallised constructs lack. So **BCL-2 is genuinely
lysine-poor** as a ubiquitination target, which is a real liability for any BCL-2
degrader and not specific to sonrotoclax. Lv et al. (2021) make the same point
about accessible lysines. K22 sits about 21 to 22 Å from the best exit and its
accessibility swings between copies of the same structure (NZ area from 1.8 to
22.8 Å²), so whether a usable lysine is available is itself uncertain.

## 7. Limitations

1. **One test ligand, one verified control ligand.** Statistical statements are
   about navitoclax's six known atoms. Nothing here says the method generalises.
2. **The method has not been shown to beat exposure alone.** Section 4.2.
3. **The verdict depends on analysis settings** (section 5.5) and on coordinate
   uncertainty (section 5.4).
4. **The controls' attachment positions are for BCL-xL degraders.** DT2216 is
   BCL-xL-selective and does not induce a BCL-2 ternary complex; 753b is a dual
   degrader. The positions are validated as attachment sites that retain
   binding, not as sites that give BCL-2 degradation.
5. **The negative control is one ligand from a different protein family and is
   much smaller.** Separation from it may partly reflect size, not pocket
   geometry. A size-matched, drug-sized negative control would be a better test
   and was not added because choosing it after seeing the data invites the
   circularity this study is trying to avoid.
6. **Resolution varies** from 1.62 to 2.60 Å and is confounded with ligand.
7. **Not pre-registered.** The decision rule was written after an exploratory
   run (section 2). There is no committed history in this folder.
8. **No real PROTAC data are used or predicted.** Everything is geometry.
9. **Venetoclax's attachment point is unverified** and so it plays no part in
   validation. If a source for it is confirmed, it would add a second verified
   ligand, which would be the single most valuable improvement.

## 8. Corrections to the first version of this analysis

These were found in an audit and are fixed in the code and in this document.

| Was | Is |
|---|---|
| "Meets every threshold in all six copies" | True for 4 of 6 under the old thresholds, and the old thresholds were chosen from a mixed set of controls. Now 6 of 6 clear separation and 3 of 6 clear parity, with the noise caveats above. |
| Top-3 rediscovery is "strict, about 8% by chance" | About 43% per control copy; both independent crystals pass by luck 19% of the time |
| Pooled Fisher p = 5e-10 | Pseudoreplicated: it counted navitoclax three times and atoms as independent. Ligand-level p = 0.003 |
| Method compared with nothing | Compared with an exposure-only baseline at equal selectivity |
| Large Mann-Whitney p taken as agreement | Dropped. A large p-value is not evidence of equivalence; explicit bars are used instead |
| Sensitivity run on the test ligand only, against a criterion biotin also met | Whole panel re-run for each setting and judged by the verdict rule |
| Venetoclax treated as a verified positive control | Demoted to an unverified reference; its literature note was wrong (the source paper reports no potent selective BCL-2 PROTAC) |
| Navitoclax described as if it validated BCL-2 degradation | Stated as BCL-xL-derived attachment sites; DT2216 does not induce a BCL-2 ternary complex |
| Lysines counted across crystal neighbours | Restricted to the bound chain |
| Several constants hidden in the code | All in the configuration, recorded with every run |
| Best exit score and best exposure used as metrics | Dropped from inference (saturated at 1.0); size-normalised fraction used instead |
| Identical re-runs counted as "trials" | Real repeat trials with seeded coordinate noise |
| Hand-written statistics unchecked | Cross-checked against SciPy on hundreds of random inputs |
| Validation logic in an untested script | Moved into the tested package: `exitscan experiment`. Test coverage 96% |

## 9. Reproducing this

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e ".[dev]"
.venv/bin/python -m exitscan experiment --results-dir results/experiment
.venv/bin/python -m pytest
```

The study takes about 15 minutes (about 20 s per full panel, run once for the
default, once per sensitivity setting, and 20 times per copy for the noise trials).
Every table above is written by that command, and `results/experiment/report.json` records the design, seeds,
parameters and library versions. A second full run reproduced the first exactly.

### Sources

- Lv et al., *Nature Communications* 2021, [10.1038/s41467-021-27210-x](https://doi.org/10.1038/s41467-021-27210-x): 753b dual BCL-xL/BCL-2 degrader; DT2216 attaches at the morpholine, 753b at one methyl of the cyclohexene gem-dimethyl
- Khan et al., *Nature Medicine* 2019, [10.1038/s41591-019-0668-z](https://doi.org/10.1038/s41591-019-0668-z): DT2216, a BCL-xL-selective degrader
- Bricelj et al., *Chemistry: A European Journal* 2024, [10.1002/chem.202400430](https://doi.org/10.1002/chem.202400430): BCL-2-targeting PROTACs from venetoclax; abstract reports no potent selective BCL-2 PROTAC
- Structures: [8HOG](https://www.rcsb.org/structure/8HOG), [8HOH](https://www.rcsb.org/structure/8HOH), [8HOI](https://www.rcsb.org/structure/8HOI), [6O0K](https://www.rcsb.org/structure/6O0K), [4LVT](https://www.rcsb.org/structure/4LVT), [6QGH](https://www.rcsb.org/structure/6QGH), [4MAN](https://www.rcsb.org/structure/4MAN), [1STP](https://www.rcsb.org/structure/1STP)
