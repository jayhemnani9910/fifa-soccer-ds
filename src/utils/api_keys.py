"""API key parsing and checking shared by the batch and live APIs."""

from __future__ import annotations

import secrets


def parse_api_keys(raw: str | None) -> tuple[str, ...]:
    """Split a comma-separated ``API_KEY`` value into its non-empty keys."""
    if not raw:
        return ()
    return tuple(key.strip() for key in raw.split(",") if key.strip())


def match_api_key(supplied: str, keys: tuple[str, ...]) -> str | None:
    """Return an id for the matching key, or None when no key matches.

    Every key is compared, so the time taken does not reveal which one matched.
    The id is the key's place in the list, so the key itself is never stored with a task.
    Tasks live in memory only, so the id need not survive a change to ``API_KEY``.
    """
    supplied_bytes = supplied.encode()
    matched: int | None = None
    for index, key in enumerate(keys):
        # Bytes, not str: compare_digest raises TypeError on non-ASCII str.
        if secrets.compare_digest(supplied_bytes, key.encode()):
            matched = index
    return None if matched is None else f"key{matched}"
