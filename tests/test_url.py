from __future__ import annotations

import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from hybrid_rag.ingestion import (
    DocumentTooLargeError,
    IngestionService,
    IngestionSettings,
    InMemoryDocumentRegistry,
    URLFetchError,
)
from hybrid_rag.ingestion.url import URLFetcher

NOTES = b"# Remote notes\n\nDownloaded over HTTP.\n"
LARGE = b"x" * 4096


class _Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        if self.path == "/redirect":
            self.send_response(302)
            self.send_header("Location", "/notes.md")
            self.end_headers()
            return
        if self.path == "/large":
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", str(len(LARGE)))
            self.end_headers()
            self.wfile.write(LARGE)
            return
        if self.path == "/download":
            self.send_response(200)
            self.send_header("Content-Type", "text/markdown; charset=utf-8")
            self.send_header("Content-Disposition", 'attachment; filename="remote.md"')
            self.send_header("Content-Length", str(len(NOTES)))
            self.end_headers()
            self.wfile.write(NOTES)
            return
        if self.path in {"/notes.md", "/notes"}:
            self.send_response(200)
            self.send_header("Content-Type", "text/markdown; charset=utf-8")
            self.send_header("Content-Length", str(len(NOTES)))
            self.end_headers()
            self.wfile.write(NOTES)
            return
        self.send_response(404)
        self.end_headers()

    def log_message(self, *args: object) -> None:
        return


@pytest.fixture
def server_url() -> str:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_fetch_and_ingest_url(server_url: str, tmp_path: Path) -> None:
    settings = IngestionSettings(
        allow_private_urls=True,
        registry_path=tmp_path / "registry.db",
    )
    registry = InMemoryDocumentRegistry()
    with IngestionService(settings=settings, registry=registry) as service:
        result = service.ingest(f"{server_url}/notes.md")

    assert result.status == "indexed"
    assert result.document.source == f"{server_url}/notes.md"
    assert result.document.mime_type == "text/markdown"
    assert result.blocks[0].text == "Remote notes"


def test_url_redirect_is_followed(server_url: str, tmp_path: Path) -> None:
    settings = IngestionSettings(
        allow_private_urls=True,
        registry_path=tmp_path / "registry.db",
    )
    registry = InMemoryDocumentRegistry()
    with IngestionService(settings=settings, registry=registry) as service:
        result = service.ingest(f"{server_url}/redirect")

    assert result.document.source == f"{server_url}/notes.md"
    assert result.blocks[0].text == "Remote notes"


def test_content_disposition_supplies_extension(server_url: str, tmp_path: Path) -> None:
    settings = IngestionSettings(
        allow_private_urls=True,
        registry_path=tmp_path / "registry.db",
    )
    registry = InMemoryDocumentRegistry()
    with IngestionService(settings=settings, registry=registry) as service:
        result = service.ingest(f"{server_url}/download")

    assert result.status == "indexed"
    assert result.document.mime_type == "text/markdown"


def test_private_urls_are_blocked_by_default(server_url: str) -> None:
    fetcher = URLFetcher(IngestionSettings(allow_private_urls=False))
    with pytest.raises(URLFetchError, match=r"private|loopback"):
        fetcher.fetch(f"{server_url}/notes.md")


def test_remote_size_limit_is_enforced(server_url: str) -> None:
    fetcher = URLFetcher(IngestionSettings(allow_private_urls=True, max_file_size_bytes=100))
    with pytest.raises(DocumentTooLargeError):
        fetcher.fetch(f"{server_url}/large")


def test_missing_remote_document_raises(server_url: str) -> None:
    fetcher = URLFetcher(IngestionSettings(allow_private_urls=True))
    with pytest.raises(URLFetchError, match="404"):
        fetcher.fetch(f"{server_url}/missing")
