"""Answer-model contract, independent of any inference framework."""

from typing import Protocol

from src.defaults import DEFAULT_MAX_NEW_TOKENS


class AnswerModel(Protocol):
    """Generate text while preserving input caches and exposing the result cache.

    model_name is a stable, unique provenance identifier. Caches used for handoff
    expose get_seq_length(); generated caches carry tandem_model_name. For
    ConversationManager, also retain exact tandem_token_ids and the boolean
    tandem_turn_complete. Concrete cache storage belongs to the implementation.
    """

    model_name: str

    def run(
        self,
        prompt: str,
        *,
        kv_cache: object = None,
        is_suffix: bool = False,
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    ) -> str:
        """Generate from prompt, using only an uncached suffix when resuming a cache."""
        ...

    def run_tokens(
        self, tokens: list[int], *, kv_cache: object = None, max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS
    ) -> str:
        """Generate from exact uncached token IDs without retokenizing the prefix."""
        ...

    def get_kv_cache(self) -> object:
        """Return the cache from the last successful generation, if available."""
        ...
