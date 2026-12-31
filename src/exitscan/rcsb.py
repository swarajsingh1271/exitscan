"""Fetching and caching the two files every run needs from the PDB.

A co-ordinate file says where the atoms are but not how they are bonded, and a
chemical component definition says how they are bonded but not where they are.
Both are needed, they are served from different endpoints, and they use the
same atom names, which is what lets the two be joined later.

Downloads are cached on disk by file name and verified by SHA-256, and every
cached file's digest ends up in the run's provenance block, so a result can be
tied to the exact bytes it came from even after the PDB revises an entry.
"""

from __future__ import annotations

import hashlib
import logging
import os
import shutil
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

__all__ = ["CachedFile", "RcsbClient", "RcsbError"]

LOGGER = logging.getLogger(__name__)

_ENTRY_URL = "https://files.rcsb.org/download/{entry_id}.cif"
_COMPONENT_URL = "https://files.rcsb.org/ligands/download/{code}.cif"
_USER_AGENT = "exitscan/0.1 (structural analysis script; python-urllib)"


class RcsbError(RuntimeError):
    """Raised when a file cannot be retrieved or looks unusable."""


@dataclass(frozen=True, slots=True)
class CachedFile:
    """A file on disk plus enough information to prove which bytes it holds."""

    path: Path
    sha256: str
    size_bytes: int
    source: str
    from_cache: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "path": str(self.path),
            "sha256": self.sha256,
            "size_bytes": self.size_bytes,
            "source": self.source,
            "from_cache": self.from_cache,
        }


def _sha256(path: Path, *, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


class RcsbClient:
    """Reads entry and component files, downloading them at most once.

    Parameters
    ----------
    cache_dir:
        Where downloaded files are kept. Created on first use.
    offline:
        Refuse to use the network. A cache miss then raises instead of
        downloading, which is what the test suite and any reproducibility
        check wants.
    timeout:
        Seconds to wait for a response before giving up.
    """

    def __init__(
        self,
        cache_dir: Path | str,
        *,
        offline: bool = False,
        timeout: float = 60.0,
        opener: urllib.request.OpenerDirector | None = None,
    ) -> None:
        self.cache_dir = Path(cache_dir).expanduser()
        self.offline = offline
        self.timeout = timeout
        self._opener = opener or urllib.request.build_opener()

    # -- public API ---------------------------------------------------------

    def entry(self, entry_id: str) -> CachedFile:
        """The mmCIF co-ordinate file for a PDB entry, e.g. ``8HOG``."""
        code = entry_id.strip().upper()
        if not code:
            raise ValueError("entry_id must not be empty")
        return self._fetch(
            url=_ENTRY_URL.format(entry_id=code),
            filename=f"{code}.cif",
            description=f"entry {code}",
        )

    def component(self, code: str) -> CachedFile:
        """The chemical component definition for a ligand, e.g. ``98I``."""
        ligand = code.strip().upper()
        if not ligand:
            raise ValueError("component code must not be empty")
        return self._fetch(
            url=_COMPONENT_URL.format(code=ligand),
            filename=f"component_{ligand}.cif",
            description=f"chemical component {ligand}",
        )

    def adopt(self, path: Path | str, *, filename: str | None = None) -> CachedFile:
        """Copy a file the user already has into the cache and describe it.

        Lets a run be pinned to a local file (a structure that is not in the
        PDB, or a deliberately archived copy of one that is) without any other
        part of the pipeline needing a second code path.
        """
        source = Path(path).expanduser()
        if not source.is_file():
            raise RcsbError(f"{source} is not a file")
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        target = self.cache_dir / (filename or source.name)
        if source.resolve() != target.resolve():
            shutil.copyfile(source, target)
        return CachedFile(
            path=target,
            sha256=_sha256(target),
            size_bytes=target.stat().st_size,
            source=f"local:{source}",
            from_cache=False,
        )

    # -- internals ----------------------------------------------------------

    def _fetch(self, *, url: str, filename: str, description: str) -> CachedFile:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        target = self.cache_dir / filename

        if target.is_file() and target.stat().st_size > 0:
            LOGGER.info("using cached %s at %s", description, target)
            return CachedFile(
                path=target,
                sha256=_sha256(target),
                size_bytes=target.stat().st_size,
                source=url,
                from_cache=True,
            )

        if self.offline:
            raise RcsbError(
                f"{description} is not in the cache at {target} and this client "
                "is offline"
            )

        LOGGER.info("downloading %s from %s", description, url)
        payload = self._download(url, description)
        if not payload.strip():
            raise RcsbError(f"{description} came back empty from {url}")

        # Write to a sibling temporary file and rename, so an interrupted
        # download can never leave a half-written file in the cache that a
        # later run would happily treat as complete.
        temporary = target.with_name(target.name + ".part")
        try:
            temporary.write_bytes(payload)
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)

        LOGGER.info("saved %s (%d bytes)", target, len(payload))
        return CachedFile(
            path=target,
            sha256=hashlib.sha256(payload).hexdigest(),
            size_bytes=len(payload),
            source=url,
            from_cache=False,
        )

    def _download(self, url: str, description: str) -> bytes:
        request = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
        try:
            with self._opener.open(request, timeout=self.timeout) as response:
                return bytes(response.read())
        except urllib.error.HTTPError as error:
            # An HTTPError carries the error response body, which has to be
            # closed or the interpreter complains about it during collection.
            error.close()
            if error.code == 404:
                raise RcsbError(
                    f"{description} does not exist at {url} (HTTP 404). Check "
                    "the identifier."
                ) from error
            raise RcsbError(
                f"{description} could not be downloaded from {url}: "
                f"HTTP {error.code}"
            ) from error
        except urllib.error.URLError as error:  # pragma: no cover - network
            raise RcsbError(
                f"{description} could not be downloaded from {url}: {error.reason}"
            ) from error
