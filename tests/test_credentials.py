"""Tests of the credentials file loading."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from bhoonidhi_metadata.credentials import Credentials, load_credentials


def test_load_valid(tmp_path: Path) -> None:
    path = tmp_path / "credentials.yaml"
    path.write_text('user_id: "agrouaze"\npassword: "s3cret"\n', encoding="utf-8")
    creds = load_credentials(path)
    assert creds.user_id == "agrouaze"
    assert creds.password == "s3cret"


def test_strips_whitespace(tmp_path: Path) -> None:
    path = tmp_path / "credentials.yaml"
    path.write_text('user_id: "  spaced  "\npassword: "  p  "\n', encoding="utf-8")
    creds = load_credentials(path)
    assert creds.user_id == "spaced"
    assert creds.password == "p"


def test_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_credentials(tmp_path / "absent.yaml")


def test_unknown_key_rejected(tmp_path: Path) -> None:
    path = tmp_path / "credentials.yaml"
    path.write_text("user_id: u\npassword: p\nextra: x\n", encoding="utf-8")
    with pytest.raises(ValidationError, match="extra"):
        load_credentials(path)


def test_blank_value_rejected(tmp_path: Path) -> None:
    path = tmp_path / "credentials.yaml"
    path.write_text('user_id: "   "\npassword: p\n', encoding="utf-8")
    with pytest.raises(ValidationError):
        load_credentials(path)


def test_non_mapping_rejected(tmp_path: Path) -> None:
    path = tmp_path / "credentials.yaml"
    path.write_text("- a\n- b\n", encoding="utf-8")
    with pytest.raises(ValidationError, match="mapping"):
        load_credentials(path)


def test_repr_hides_password() -> None:
    creds = Credentials(user_id="u", password="secret")
    assert "secret" not in repr(creds)
    assert "u" in repr(creds)
