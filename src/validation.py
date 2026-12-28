"""Input checks shared by routing, inference and conversation handling."""

from typing import Protocol, TypeGuard


class _SizedCache(Protocol):
    def get_seq_length(self) -> int: ...


def is_nonempty_text(value: object) -> TypeGuard[str]:
    return isinstance(value, str) and bool(value.strip())


def validate_prompt(prompt: str) -> None:
    if not is_nonempty_text(prompt):
        raise ValueError("prompt must be nonempty text")


def is_token_id(value: object) -> TypeGuard[int]:
    # bool is an int subclass, but cannot identify a token.
    return type(value) is int and value >= 0


def cache_matches_ids(token_ids: list[int] | None, cache: _SizedCache) -> TypeGuard[list[int]]:
    return (
        token_ids is not None
        and len(token_ids) == cache.get_seq_length()
        and all(is_token_id(token) for token in token_ids)
    )
