"""Credentials handling for the Bhoonidhi API.

The Bhoonidhi API authenticates with a ``userId``/``password`` pair (OAuth 2.0 password grant).
This module only *reads* that pair from a dedicated YAML file; it never stores secrets in code,
in the main configuration file or in logs. The credentials file is a deployment artifact (see
``credentials.example.yaml``) that must be readable only by the account running the harvest.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, ValidationError, field_validator
from pydantic_core import PydanticCustomError

logger = logging.getLogger(__name__)


class Credentials(BaseModel):
    """Bhoonidhi login, read from the dedicated credentials file.

    Attributes:
        user_id: Bhoonidhi user id (e.g. ``"agrouaze"``).
        password: Bhoonidhi password. Never logged, never serialized by this library.
    """

    model_config = {"frozen": True}

    user_id: str = Field(min_length=1)
    password: str = Field(min_length=1)

    @field_validator("user_id", "password")
    @classmethod
    def _no_surrounding_whitespace(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("must not be blank")
        return stripped

    def __repr__(self) -> str:  # pragma: no cover - cosmetic guard.
        return f"Credentials(user_id={self.user_id!r}, password=***)"


def load_credentials(path: Path) -> Credentials:
    """Read and validate the Bhoonidhi credentials from a YAML file.

    The file must be a mapping with exactly the keys ``user_id`` and ``password`` (unknown keys
    fail fast, mirroring the main configuration behaviour).

    Args:
        path: path of the credentials YAML file.

    Returns:
        The validated :class:`Credentials`.

    Raises:
        FileNotFoundError: if ``path`` does not exist.
        pydantic.ValidationError: on a missing/blank value, an unknown key, or a document that
            is not a mapping.
    """
    logger.debug("Reading Bhoonidhi credentials from %s", path)

    with path.open(encoding="utf-8") as handle:
        document: Any = yaml.safe_load(handle) or {}

    if not isinstance(document, dict):
        raise ValidationError.from_exception_data(
            title=f"Credentials input ({path.name})",
            line_errors=[
                {
                    "type": PydanticCustomError(
                        "credentials_input_not_mapping",
                        "Top-level YAML document must be a mapping, got {document_type}",
                        {"document_type": type(document).__name__},
                    ),
                    "input": document,
                }
            ],
        )

    unknown_keys = set(document) - set(Credentials.model_fields)
    if unknown_keys:
        raise ValidationError.from_exception_data(
            title=f"Credentials input ({path.name})",
            line_errors=[
                {
                    "type": PydanticCustomError(
                        "credentials_input_unknown_key",
                        "Unrecognized key(s) in {path}: {keys}; expected exactly: " "{expected}",
                        {
                            "path": path.name,
                            "keys": ", ".join(sorted(unknown_keys)),
                            "expected": ", ".join(Credentials.model_fields),
                        },
                    ),
                    "input": document,
                }
            ],
        )

    return Credentials(**document)


__all__ = ["Credentials", "load_credentials"]
