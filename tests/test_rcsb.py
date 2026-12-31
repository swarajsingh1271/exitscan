"""Downloading, caching and the checksums that make a run traceable.

No test here touches the network. A fake opener stands in for urllib and counts
how often it is called, which is the only way to prove that the cache is a
cache and not a second download.
"""

from __future__ import annotations

import hashlib
import io
import urllib.error
from pathlib import Path

import pytest

from exitscan.rcsb import RcsbClient, RcsbError


class FakeResponse(io.BytesIO):
    def __enter__(self) -> FakeResponse:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


class CountingOpener:
    """An opener that serves canned bytes and records every request."""

    def __init__(self, payloads: dict[str, bytes]) -> None:
        self.payloads = payloads
        self.requests: list[str] = []

    def open(self, request, timeout: float | None = None):
        url = request.full_url
        self.requests.append(url)
        if url not in self.payloads:
            # A real file object, not None: HTTPError wraps None in a
            # temporary file whose finaliser raises during garbage collection,
            # which pytest reports as an unraisable exception.
            raise urllib.error.HTTPError(
                url, 404, "Not Found", {}, io.BytesIO(b"")  # type: ignore[arg-type]
            )
        return FakeResponse(self.payloads[url])


ENTRY_URL = "https://files.rcsb.org/download/8HOG.cif"
COMPONENT_URL = "https://files.rcsb.org/ligands/download/98I.cif"
ENTRY_BYTES = b"data_8HOG\n_entry.id 8HOG\n"
COMPONENT_BYTES = b"data_98I\n_chem_comp.id 98I\n"


@pytest.fixture
def opener() -> CountingOpener:
    return CountingOpener({ENTRY_URL: ENTRY_BYTES, COMPONENT_URL: COMPONENT_BYTES})


@pytest.fixture
def client(tmp_path: Path, opener: CountingOpener) -> RcsbClient:
    return RcsbClient(tmp_path / "cache", opener=opener)


class TestFetching:
    def test_entry_is_downloaded_once_and_then_cached(
        self, client: RcsbClient, opener: CountingOpener
    ) -> None:
        first = client.entry("8hog")
        second = client.entry("8HOG")

        assert opener.requests == [ENTRY_URL]
        assert first.from_cache is False
        assert second.from_cache is True
        assert first.sha256 == second.sha256 == hashlib.sha256(ENTRY_BYTES).hexdigest()
        assert first.path.read_bytes() == ENTRY_BYTES

    def test_component_uses_the_ligand_endpoint(
        self, client: RcsbClient, opener: CountingOpener
    ) -> None:
        cached = client.component("98i")
        assert opener.requests == [COMPONENT_URL]
        assert cached.size_bytes == len(COMPONENT_BYTES)

    def test_entry_and_component_do_not_collide_in_the_cache(
        self, tmp_path: Path
    ) -> None:
        # A ligand code and an entry id can be the same string; if both were
        # cached under "<code>.cif" one would be served as the other.
        payloads = {
            "https://files.rcsb.org/download/98I.cif": b"entry bytes",
            COMPONENT_URL: COMPONENT_BYTES,
        }
        client = RcsbClient(tmp_path, opener=CountingOpener(payloads))
        entry = client.entry("98I")
        component = client.component("98I")
        assert entry.path != component.path
        assert entry.path.read_bytes() != component.path.read_bytes()

    def test_missing_identifier_reports_the_identifier(
        self, client: RcsbClient
    ) -> None:
        with pytest.raises(RcsbError, match="does not exist"):
            client.entry("ZZZZ")

    def test_empty_payload_is_not_cached(self, tmp_path: Path) -> None:
        client = RcsbClient(tmp_path, opener=CountingOpener({ENTRY_URL: b"   "}))
        with pytest.raises(RcsbError, match="empty"):
            client.entry("8HOG")
        assert not (tmp_path / "8HOG.cif").exists()

    def test_no_partial_file_is_left_behind(self, tmp_path: Path) -> None:
        client = RcsbClient(tmp_path, opener=CountingOpener({}))
        with pytest.raises(RcsbError):
            client.entry("8HOG")
        assert list(tmp_path.glob("*.part")) == []

    @pytest.mark.parametrize("identifier", ["", "   "])
    def test_blank_identifiers_are_rejected(
        self, client: RcsbClient, identifier: str
    ) -> None:
        with pytest.raises(ValueError):
            client.entry(identifier)


class TestOffline:
    def test_offline_refuses_to_download(self, tmp_path: Path) -> None:
        opener = CountingOpener({ENTRY_URL: ENTRY_BYTES})
        client = RcsbClient(tmp_path, offline=True, opener=opener)
        with pytest.raises(RcsbError, match="offline"):
            client.entry("8HOG")
        assert opener.requests == []

    def test_offline_still_serves_the_cache(self, tmp_path: Path) -> None:
        RcsbClient(tmp_path, opener=CountingOpener({ENTRY_URL: ENTRY_BYTES})).entry(
            "8HOG"
        )
        offline = RcsbClient(tmp_path, offline=True, opener=CountingOpener({}))
        assert offline.entry("8HOG").from_cache is True


class TestAdopt:
    def test_a_local_file_is_copied_in_and_hashed(self, tmp_path: Path) -> None:
        source = tmp_path / "mine.cif"
        source.write_bytes(ENTRY_BYTES)
        client = RcsbClient(tmp_path / "cache", opener=CountingOpener({}))

        cached = client.adopt(source)

        assert cached.sha256 == hashlib.sha256(ENTRY_BYTES).hexdigest()
        assert cached.source.startswith("local:")
        assert cached.path.parent == tmp_path / "cache"
        assert source.exists(), "adopting must not move the user's file"

    def test_adopting_a_file_already_in_the_cache_is_a_no_op(
        self, tmp_path: Path
    ) -> None:
        cache = tmp_path / "cache"
        cache.mkdir()
        inside = cache / "8HOG.cif"
        inside.write_bytes(ENTRY_BYTES)
        client = RcsbClient(cache, opener=CountingOpener({}))
        assert client.adopt(inside, filename="8HOG.cif").path.read_bytes() == ENTRY_BYTES

    def test_adopting_a_directory_fails_clearly(self, tmp_path: Path) -> None:
        client = RcsbClient(tmp_path / "cache", opener=CountingOpener({}))
        with pytest.raises(RcsbError, match="not a file"):
            client.adopt(tmp_path)
