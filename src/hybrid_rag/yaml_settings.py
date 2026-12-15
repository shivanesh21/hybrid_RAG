"""Shared helper for loading a settings section from ``config.yaml``.

The project keeps human-editable tuning in ``config.yaml`` while secrets and
deployment overrides come from environment variables (see ``.env.example``).
Each settings model exposes a ``from_yaml`` classmethod and a
``load_<name>_settings`` function built on :func:`load_settings_section`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, TypeVar

import yaml  # type: ignore[import-untyped]
from pydantic import BaseModel

DEFAULT_CONFIG_PATH = Path("config.yaml")

_SettingsT = TypeVar("_SettingsT", bound=BaseModel)


def load_settings_section(
    model_type: type[_SettingsT],
    section: str,
    path: str | Path | None = None,
) -> _SettingsT:
    """Load ``model_type`` from ``section`` of a YAML file.

    ``path=None`` reads ``config.yaml`` from the current directory when it
    exists and otherwise returns model defaults.  An explicit path must exist.
    A flat file containing only the model's own keys is accepted as well.
    """

    explicit = path is not None
    config_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    if not config_path.exists():
        if explicit:
            raise FileNotFoundError(f"Config not found: {config_path}")
        return model_type()

    with config_path.open("r", encoding="utf-8") as handle:
        data: Any = yaml.safe_load(handle)
    if data is None:
        return model_type()
    if not isinstance(data, dict):
        raise ValueError(f"Config file must contain a mapping: {config_path}")

    values = data.get(section)
    if values is None:
        # Accept a flat file that only contains this section's keys.
        values = {key: value for key, value in data.items() if key in model_type.model_fields}
    if not isinstance(values, dict):
        raise ValueError(f"'{section}' must be a mapping")

    # Environment variables and .env entries take precedence over YAML.  The
    # base instance records which fields came from those sources; only the
    # remaining fields are filled from the file.
    base = model_type()
    environment_overridden = set(base.model_fields_set)
    merged = base.model_dump()
    for key, value in values.items():
        if key not in environment_overridden:
            merged[key] = value
    return model_type(**merged)
