"""Safe URL download for remote documents."""

from __future__ import annotations

import ipaddress
import os
import re
import socket
import tempfile
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote, urljoin, urlsplit

import httpx

from hybrid_rag.ingestion.config import IngestionSettings
from hybrid_rag.ingestion.errors import DocumentTooLargeError, URLFetchError
from hybrid_rag.ingestion.formats import normalize_mime

_FILENAME_STAR_RE = re.compile(r"filename\*\s*=\s*([^']*)'[^']*'([^;]+)", re.IGNORECASE)
_FILENAME_RE = re.compile(r'filename\s*=\s*"?([^";]+)"?', re.IGNORECASE)
_CHUNK_SIZE = 64 * 1024
_EXTENSION_BY_MIME = {
    mime: extension
    for extension, mime in {
        ".pdf": "application/pdf",
        ".docx": ("application/vnd.openxmlformats-officedocument.wordprocessingml.document"),
        ".md": "text/markdown",
        ".txt": "text/plain",
        ".html": "text/html",
    }.items()
}


@dataclass(frozen=True, slots=True)
class DownloadedResource:
    path: Path
    final_url: str
    content_type: str | None
    filename: str
    size_bytes: int


def _validate_url(url: str, *, allow_private: bool) -> None:
    parsed = urlsplit(url)
    if parsed.scheme.lower() not in {"http", "https"}:
        raise URLFetchError("Only http:// and https:// URLs are supported.")
    if not parsed.hostname:
        raise URLFetchError("URL has no hostname.")
    if parsed.username or parsed.password:
        raise URLFetchError("URLs containing credentials are not supported.")
    if allow_private:
        return

    try:
        address_info = socket.getaddrinfo(parsed.hostname, parsed.port or 443)
    except OSError as exc:
        raise URLFetchError(f"Could not resolve host {parsed.hostname!r}: {exc}") from exc

    for info in address_info:
        address = ipaddress.ip_address(info[4][0])
        if not address.is_global:
            raise URLFetchError(
                "Refusing to fetch a private, loopback or link-local URL. "
                "Set HYBRID_RAG_INGEST_ALLOW_PRIVATE_URLS=true only for trusted "
                "development environments."
            )


def _filename_from_url(url: str, content_type: str | None) -> str:
    name = unquote(Path(urlsplit(url).path).name)
    if name:
        return name
    extension = _EXTENSION_BY_MIME.get(normalize_mime(content_type) or "", ".bin")
    return f"download{extension}"


def _filename_from_disposition(value: str | None) -> str | None:
    if not value:
        return None
    star = _FILENAME_STAR_RE.search(value)
    if star:
        return unquote(star.group(2).strip())
    plain = _FILENAME_RE.search(value)
    if plain:
        return plain.group(1).strip()
    return None


class URLFetcher:
    """Download a remote file while enforcing size, redirect and SSRF limits."""

    def __init__(self, settings: IngestionSettings | None = None) -> None:
        self.settings = settings or IngestionSettings()

    def fetch(self, url: str, *, filename: str | None = None) -> DownloadedResource:
        current_url = url
        timeout = httpx.Timeout(self.settings.url_timeout_seconds)
        headers = {"User-Agent": self.settings.url_user_agent}

        with httpx.Client(
            follow_redirects=False,
            timeout=timeout,
            headers=headers,
        ) as client:
            for redirect_count in range(self.settings.url_max_redirects + 1):
                _validate_url(
                    current_url,
                    allow_private=self.settings.allow_private_urls,
                )
                try:
                    with client.stream("GET", current_url) as response:
                        if 300 <= response.status_code < 400:
                            location = response.headers.get("location")
                            if not location:
                                raise URLFetchError(
                                    f"Redirect from {current_url} has no Location header."
                                )
                            if redirect_count >= self.settings.url_max_redirects:
                                raise URLFetchError("Too many redirects while downloading URL.")
                            current_url = urljoin(current_url, location)
                            continue

                        if response.status_code >= 400:
                            raise URLFetchError(
                                f"Download failed with HTTP {response.status_code} for {current_url}."
                            )

                        content_length = response.headers.get("content-length")
                        if content_length:
                            try:
                                declared_size = int(content_length)
                            except ValueError:
                                declared_size = 0
                            if declared_size > self.settings.max_file_size_bytes:
                                raise DocumentTooLargeError(
                                    f"Remote document is {declared_size / (1024 * 1024):.1f} MB, "
                                    "exceeding the configured limit."
                                )

                        content_type = response.headers.get("content-type")
                        disposition_name = _filename_from_disposition(
                            response.headers.get("content-disposition")
                        )
                        resolved_name = (
                            filename
                            or disposition_name
                            or _filename_from_url(current_url, content_type)
                        )
                        suffix = Path(resolved_name).suffix
                        if not suffix:
                            suffix = _EXTENSION_BY_MIME.get(
                                normalize_mime(content_type) or "", ".bin"
                            )

                        temp_path, size = self._stream_to_temp(response, suffix, current_url)
                        return DownloadedResource(
                            path=temp_path,
                            final_url=current_url,
                            content_type=content_type,
                            filename=resolved_name,
                            size_bytes=size,
                        )
                except httpx.HTTPError as exc:
                    raise URLFetchError(f"Could not download {current_url}: {exc}") from exc

        raise URLFetchError("Too many redirects while downloading URL.")

    def _stream_to_temp(
        self,
        response: httpx.Response,
        suffix: str,
        url: str,
    ) -> tuple[Path, int]:
        file_descriptor, raw_path = tempfile.mkstemp(
            prefix="hybrid_rag_",
            suffix=suffix[:10],
        )
        path = Path(raw_path)
        total = 0
        try:
            with os.fdopen(file_descriptor, "wb") as handle:
                for chunk in response.iter_bytes(_CHUNK_SIZE):
                    total += len(chunk)
                    if total > self.settings.max_file_size_bytes:
                        raise DocumentTooLargeError(
                            f"Remote document at {url} exceeds the "
                            f"{self.settings.max_file_size_bytes / (1024 * 1024):.0f} MB limit."
                        )
                    handle.write(chunk)
        except Exception:
            path.unlink(missing_ok=True)
            raise
        return path, total
