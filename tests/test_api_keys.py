"""Tests for the shared API key helpers."""

import pytest

from src.utils.api_keys import match_api_key, parse_api_keys


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (None, ()),
        ("", ()),
        (" , ,", ()),
        ("one", ("one",)),
        (" one , two ,,", ("one", "two")),
    ],
)
def test_parse_api_keys_splits_on_commas_and_drops_blanks(raw, expected) -> None:
    assert parse_api_keys(raw) == expected


def test_match_api_key_gives_each_key_a_distinct_id_without_the_key() -> None:
    keys = ("first-secret", "second-secret")

    first = match_api_key("first-secret", keys)
    second = match_api_key("second-secret", keys)

    assert first is not None and second is not None
    assert first != second
    assert first == match_api_key("first-secret", keys)
    assert "secret" not in first
    assert match_api_key("", keys) is None
    assert match_api_key("first-secre", keys) is None
    assert match_api_key("é", keys) is None
