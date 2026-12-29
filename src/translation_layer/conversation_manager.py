"""Per-conversation history and cache ownership for sequential inference."""
import logging
from typing import Protocol, cast

from src.translation_layer.inference_runner import InferenceRunner


class _ConversationCache(Protocol):
    tandem_turn_complete: bool

    def get_seq_length(self) -> int: ...


class ConversationManager:
    """Send user messages without manually handing off inference state.

    Turns are written as ChatML text, so answer models must support ChatML.
    A runner may be shared by independent managers for sequential calls.
    """

    def __init__(self, runner: InferenceRunner, *, current_model: str = "model_a"):
        runner._validate_model(current_model)
        self.runner = runner
        self.current_model = current_model
        self.history: list[dict[str, str]] = []
        self.kv_cache: _ConversationCache | None = None
        self.cached_token_ids: list[int] = []
        self.conversation_text = ""
        self.prefix_boundary = 0


    def send(self, message: str, *, max_new_tokens: int = 100) -> str:
        """Return an answer and commit history only after successful inference.

        Model switches use the runner's kv_cache_mapper when it supports the
        direction and otherwise rerun the conversation natively. For continued
        use, adapters must tag translated prefixes with exact tandem_token_ids.
        """
        if not isinstance(message, str) or not message.strip():
            raise ValueError("message must be nonempty text")
        # ChatML written as text, so instruct models answer and the text
        # matches the cached token IDs exactly.
        turn = f"<|im_start|>user\n{message}<|im_end|>\n<|im_start|>assistant\n"
        if self.kv_cache is not None:
            end = "" if self.kv_cache.tandem_turn_complete else "<|im_end|>"
            suffix = f"{end}\n{turn}"
        else:
            suffix = turn
        text = self.conversation_text + suffix
        answer, result_cache = self.runner.receive_prompt(
            message, conversation_text=text, current_model=self.current_model,
            kv_cache=self.kv_cache, is_suffix=self.kv_cache is not None,
            uncached_suffix=suffix,
            cached_token_ids=list(self.cached_token_ids),
            prefix_boundary=self.prefix_boundary, max_new_tokens=max_new_tokens,
        )
        cache = cast(_ConversationCache, result_cache)
        model = next((alias for alias, name in self.runner.model_names.items()
                      if name == getattr(cache, "tandem_model_name", None)), None)
        ids = getattr(cache, "tandem_token_ids", None)
        if (model is None or ids is None or len(ids) != cache.get_seq_length()
                or any(type(token) is not int or token < 0 for token in ids)):
            raise ValueError("conversation caches require model provenance and exact tandem_token_ids")
        self.current_model = model
        self.kv_cache = cache
        self.cached_token_ids = list(ids)
        # The cache holds the end-of-turn token, so the text must too.
        closed = "<|im_end|>" if cache.tandem_turn_complete else ""
        self.conversation_text = text + answer + closed
        self.prefix_boundary = len(self.conversation_text)
        self.history.extend([
            {"role": "user", "content": message},
            {"role": "assistant", "content": answer},
        ])
        logging.info("Current model: %s", self.current_model)
        return answer
