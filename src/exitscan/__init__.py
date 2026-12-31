"""Where can a linker be attached to a bound ligand?

exitscan takes a protein-ligand co-crystal structure and answers that question
for every position on the ligand, from three independent measurements: how much
of each atom's surface is still reachable by water in the complex, how far a
probe can travel out of the pocket from that atom in a straight line, and how
wide the escape route is around that direction.

Nothing about a particular structure or ligand is built in. Give it an entry id
and it reports what it found, with the parameters and input checksums attached
to every result.
"""

from __future__ import annotations

__version__ = "0.1.0"

__all__ = ["__version__"]
