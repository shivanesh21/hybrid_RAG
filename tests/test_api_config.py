from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from hybrid_rag.api.auth import RateLimiter, authenticate, enforce_rate_limit
from hybrid_rag.api.config import APISettings, load_api_settings
from hybrid_rag.api.errors import APIError


def test_api_settings_defaults_and_active_keys() -> None:
    settings = APISettings()
    assert settings.auth_enabled is False
    assert settings.active_api_keys == ()
    assert settings.rate_limit_requests == 60
    assert settings.cors_origins == ["http://localhost:3000", "http://localhost:5173"]
    assert settings.docs_enabled is True


def test_api_settings_merges_api_key_and_deduplicates() -> None:
    settings = APISettings(api_key="first", api_keys=["first", " second ", "", "second"])
    assert settings.active_api_keys == ("first", "second")
    assert settings.auth_enabled is True


def test_api_settings_parses_csv_and_json_lists(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HYBRID_RAG_API_KEYS", "one, two,one")
    monkeypatch.setenv("HYBRID_RAG_API_CORS_ORIGINS", "https://a.test, https://b.test")
    settings = APISettings()
    assert settings.active_api_keys == ("one", "two")
    assert settings.cors_origins == ["https://a.test", "https://b.test"]

    monkeypatch.setenv("HYBRID_RAG_API_KEYS", json.dumps(["json-a", "json-b"]))
    settings = APISettings()
    assert settings.active_api_keys == ("json-a", "json-b")


def test_api_settings_loads_yaml_api_section_and_env_override(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(
        """
api:
  host: 127.0.0.1
  port: 9001
  upload_dir: uploads-here
  api_keys:
    - yaml-key
  rate_limit_requests: 7
  cors_origins:
    - https://ui.example.test
""",
        encoding="utf-8",
    )
    monkeypatch.delenv("HYBRID_RAG_API_KEYS", raising=False)
    monkeypatch.delenv("HYBRID_RAG_API_KEY", raising=False)
    settings = load_api_settings(path)
    assert settings.host == "127.0.0.1"
    assert settings.port == 9001
    assert settings.upload_dir == Path("uploads-here")
    assert settings.active_api_keys == ("yaml-key",)
    assert settings.rate_limit_requests == 7
    assert settings.cors_origins == ["https://ui.example.test"]

    monkeypatch.setenv("HYBRID_RAG_API_PORT", "9002")
    monkeypatch.setenv("HYBRID_RAG_API_KEYS", "env-key")
    overridden = load_api_settings(path)
    assert overridden.port == 9002
    assert overridden.active_api_keys == ("env-key",)


def test_api_settings_flat_yaml_file_is_accepted(tmp_path: Path) -> None:
    path = tmp_path / "flat.yaml"
    path.write_text("port: 8123\nrate_limit_enabled: false\n", encoding="utf-8")
    settings = APISettings.from_yaml(path)
    assert settings.port == 8123
    assert settings.rate_limit_enabled is False


def test_rate_limiter_is_per_key_and_resets_after_window() -> None:
    now = [0.0]
    limiter = RateLimiter(2, 10.0, clock=lambda: now[0])
    first = limiter.check("key-a")
    second = limiter.check("key-a")
    blocked = limiter.check("key-a")
    other = limiter.check("key-b")
    assert first.allowed and first.remaining == 1
    assert second.allowed and second.remaining == 0
    assert blocked.allowed is False
    assert blocked.remaining == 0
    assert blocked.retry_after_seconds == 10
    assert other.allowed is True

    now[0] = 10.0
    reset = limiter.check("key-a")
    assert reset.allowed is True
    assert reset.remaining == 1


def test_rate_limiter_rejects_invalid_configuration() -> None:
    with pytest.raises(ValueError):
        RateLimiter(0, 10)
    with pytest.raises(ValueError):
        RateLimiter(1, 0)


class _FakeRequest:
    def __init__(self, headers: dict[str, str], host: str = "127.0.0.1") -> None:
        self.headers = headers
        self.client = type("Client", (), {"host": host})()


def _request(headers: dict[str, str], host: str = "127.0.0.1") -> Any:
    return _FakeRequest(headers, host)


def test_authenticate_optional_keys_and_various_headers() -> None:
    open_settings = APISettings(api_keys=[])
    anonymous = authenticate(_request({}), open_settings)
    assert anonymous.authenticated is False
    assert anonymous.limiter_key == "anonymous:127.0.0.1"

    settings = APISettings(api_keys=["secret-one", "secret-two"])
    by_header = authenticate(_request({"x-api-key": "secret-one"}), settings)
    assert by_header.authenticated is True
    assert by_header.limiter_key.startswith("key:")
    by_bearer = authenticate(
        _request({"authorization": "Bearer secret-two"}),
        settings,
    )
    assert by_bearer.authenticated is True
    assert by_bearer.limiter_key != by_header.limiter_key

    with pytest.raises(APIError) as missing:
        authenticate(_request({}), settings)
    assert missing.value.status_code == 401
    assert missing.value.code == "unauthorized"

    with pytest.raises(APIError) as invalid:
        authenticate(_request({"x-api-key": "wrong"}), settings)
    assert invalid.value.status_code == 401
    assert invalid.value.code == "invalid_api_key"


def test_enforce_rate_limit_raises_429_with_retry_after() -> None:
    now = [50.0]
    limiter = RateLimiter(1, 10.0, clock=lambda: now[0])
    principal = authenticate(
        _request({"x-api-key": "secret"}),
        APISettings(api_keys=["secret"]),
    )
    allowed = enforce_rate_limit(limiter, principal)
    assert allowed.allowed is True
    with pytest.raises(APIError) as error:
        enforce_rate_limit(limiter, principal)
    assert error.value.status_code == 429
    assert error.value.code == "rate_limit_exceeded"
    assert error.value.headers["Retry-After"] == "10"
