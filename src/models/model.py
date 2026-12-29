"""Greedy Instruct inference with explicit, copy-on-input cache handoff."""

import copy
from typing import TYPE_CHECKING, Any, cast

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

from src.defaults import DEFAULT_MAX_NEW_TOKENS
from src.validation import is_token_id, validate_prompt

if TYPE_CHECKING:
    from transformers.cache_utils import CacheLayerMixin


class Model:
    """Load a causal model and tokenizer and track the latest generated cache."""

    def __init__(
        self,
        *,
        model_name: str,
        kv_cache: Any = None,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
        revision: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.revision = revision
        self.model = (
            AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype, revision=revision)
            .to(device)
            .eval()
        )
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision)
        self.cache: Any = None
        self.generated_tokens: list[int] = []
        self._initial_cache = kv_cache

    def _validate_cache(self, cache: object) -> None:
        if not isinstance(cache, DynamicCache):
            raise ValueError("cache must be a transformers DynamicCache")
        owner = getattr(cache, "tandem_model_name", None)
        if owner is not None and owner != self.model_name:
            raise ValueError(f"cache belongs to {owner}, not {self.model_name}; translation required")
        config = self.model.config
        head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
        length = cache.get_seq_length()
        if len(cache.layers) != config.num_hidden_layers or length == 0:
            raise ValueError("incompatible cache: missing layers or empty history")
        expected = (1, config.num_key_value_heads, length, head_dim)
        for cache_layer in cache.layers:
            layer = cast("CacheLayerMixin", cache_layer)
            for tensor in (layer.keys, layer.values):
                if (
                    tensor is None
                    or tuple(tensor.shape) != expected
                    or tensor.dtype != self.model.dtype
                    or tensor.device != self.model.device
                    or not torch.isfinite(tensor).all()
                ):
                    raise ValueError("incompatible cache: tensor shape, dtype, device or values")

    def run(
        self,
        prompt: str,
        *,
        kv_cache: Any = None,
        is_suffix: bool = False,
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    ) -> str:
        """Return answer text and expose the completed cache via get_kv_cache().

        The prompt is encoded verbatim with add_special_tokens=False, so include
        any chat framing in the text. With a cache, pass only the uncached
        suffix and set is_suffix=True.
        An explicit cache overrides the single-use constructor cache.
        Empty prompts and cached requests without is_suffix raise ValueError.
        """
        validate_prompt(prompt)
        cache = kv_cache if kv_cache is not None else self._initial_cache
        if cache is not None and not is_suffix:
            raise ValueError("cached prompts must be an uncached suffix (is_suffix=True)")
        tokens = self.tokenizer.encode(prompt, add_special_tokens=False)
        answer = self.run_tokens(tokens, kv_cache=cache, max_new_tokens=max_new_tokens)
        self._initial_cache = None
        return answer

    @torch.no_grad()
    def run_tokens(
        self, tokens: list[int], *, kv_cache: Any = None, max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS
    ) -> str:
        """Run exact uncached token IDs (including chat framing) after a cache.

        Useful for split-prefix replay without retokenizing a boundary. The
        caller is responsible for the provenance of untagged external caches.
        Return decoded text. Invalid IDs, limits, or caches raise ValueError.
        """
        if not tokens or any(
            not is_token_id(token) or token >= self.model.config.vocab_size for token in tokens
        ):
            raise ValueError("tokens must be a nonempty sequence of valid token IDs")
        if type(max_new_tokens) is not int or max_new_tokens < 1:
            raise ValueError("max_new_tokens must be a positive integer")
        if kv_cache is not None:
            self._validate_cache(kv_cache)
        past = 0 if kv_cache is None else kv_cache.get_seq_length()
        if past + len(tokens) + max_new_tokens > self.model.config.max_position_embeddings:
            raise ValueError("prompt and generation exceed the model context window")
        cache = copy.deepcopy(kv_cache)
        output = self._forward(tokens, cache)
        eos = self.model.generation_config.eos_token_id
        eos = {eos} if isinstance(eos, int) else set(eos or [])
        generated = []
        for _ in range(max_new_tokens):
            token = int(output.logits[0, -1].argmax())
            generated.append(token)
            # Include even the final token (including EOS) in the returned cache.
            output = self._forward([token], output.past_key_values)
            if token in eos:
                break
        self.cache = output.past_key_values
        self.cache.tandem_model_name = self.model_name
        self.cache.tandem_model_revision = (
            self.revision
            if kv_cache is None or getattr(kv_cache, "tandem_model_revision", None) == self.revision
            else None
        )
        prefix_ids = [] if kv_cache is None else getattr(kv_cache, "tandem_token_ids", None)
        self.cache.tandem_token_ids = (
            None if prefix_ids is None else list(prefix_ids) + list(tokens) + generated
        )
        self.cache.tandem_turn_complete = generated[-1] in eos
        self.generated_tokens = generated
        return cast(str, self.tokenizer.decode(generated, skip_special_tokens=True))

    def _forward(self, tokens: list[int], cache: Any) -> Any:
        past = 0 if cache is None else cache.get_seq_length()
        device = self.model.device
        positions = torch.arange(past, past + len(tokens), device=device)
        return self.model(
            input_ids=torch.tensor([tokens], device=device),
            attention_mask=torch.ones((1, past + len(tokens)), dtype=torch.long, device=device),
            position_ids=positions[None, :],
            cache_position=positions,
            past_key_values=cache,
            use_cache=True,
        )

    def get_kv_cache(self) -> Any:
        """Return the last generated cache, or None before the first successful call."""
        return self.cache
