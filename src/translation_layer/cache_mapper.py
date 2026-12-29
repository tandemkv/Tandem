"""Cache Mapper (M14): translate a live cache with the affine map for its direction."""

import hashlib
from bisect import bisect_right
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol, cast

import torch
from huggingface_hub import hf_hub_download
from transformers import DynamicCache
from transformers.models.qwen2.modeling_qwen2 import rotate_half

from src.models.interfaces import AnswerModel
from src.translation_layer.interfaces import UnsupportedTranslationError

if TYPE_CHECKING:
    from src.models.model import Model

# Bound the temporary affine projection tensors for long prefixes.
CACHE_TRANSLATION_BATCH_SIZE = 1024
UNALIGNED_TOKEN = -1  # Leave unmatched positions at the target mean.
KV_COMPONENTS = 2  # Keys and values share the leading checkpoint axis.

SMOLLM = ("HuggingFaceTB/SmolLM2-360M-Instruct", "a10cc1512eabd3dde888204e902eca88bddb4951")
QWEN = ("Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775")
REPO = "tandemkv/paired-kv-qwen-smollm"
# (source, target) -> (checkpoint, normalization), each (path, dataset revision, SHA-256).
ModelPin = tuple[str, str]
CheckpointFile = tuple[str, str, str]
DirectionFiles = Mapping[tuple[ModelPin, ModelPin], tuple[CheckpointFile, CheckpointFile]]
DIRECTIONS: DirectionFiles = {
    (SMOLLM, QWEN): (
        (
            "experiments/ridge-32k.C70bPO/outputs/distilled-8000.pt",
            "27744a02d7d5f0abe61216612c46ec3b2a0bb52e",
            "db99621579ef552721ffdf57b5308314d32e4944f87f2038f640ff65909bb0d6",
        ),
        (
            "experiments/continuation-ada-full-tokens-32-20261029/best.pt",
            "ba8bfb17f27e5e6e10571093814c75a0c1fbef5c",
            "713c5c140c01d42b26514025c4624a74d4493fa175243e4eb202a30c852371ad",
        ),
    ),
}


def _load(path: str, revision: str, digest: str) -> dict[str, Any]:
    filename = hf_hub_download(REPO, path, repo_type="dataset", revision=revision)
    with open(filename, "rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError(f"Checkpoint checksum mismatch for {path}")
        stream.seek(0)
        return torch.load(stream, weights_only=True, map_location="cpu")


def _split(
    source: Any, target: Any, text: str, boundary: int, cached_ids: list[int]
) -> tuple[list[int], list[int], list[int]]:
    if not 0 < boundary < len(text) or source.encode(text[:boundary], add_special_tokens=False) != cached_ids:
        raise ValueError("Source token IDs must represent the exact plain-text prefix")
    encodings = [
        tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        for tokenizer in (source, target)
    ]
    # Match the offline split at the last complete boundary shared by both tokenizers.
    ends = [
        {
            end: i + 1
            for i, (start, end) in reversed(list(enumerate(encoding.offset_mapping)))
            if start < end <= boundary
        }
        for encoding in encodings
    ]
    shared = sorted(ends[0].keys() & ends[1].keys())
    if not shared:
        raise ValueError("No shared token boundary in the cached prefix")
    cut = shared[-1]
    source_count, target_count = (mapping[cut] for mapping in ends)
    source_encoding, target_encoding = encodings
    for tokenizer, encoded, count in zip((source, target), encodings, (source_count, target_count)):
        if encoded.input_ids[:count] != tokenizer.encode(text[:cut], add_special_tokens=False):
            raise ValueError("Unstable tokenization at the shared handoff boundary")
    if source_encoding.input_ids[:source_count] != cached_ids[:source_count] or target_count == len(
        target_encoding.input_ids
    ):
        raise ValueError("Handoff requires an exact cached prefix and a target suffix")
    # Repeated offsets (e.g. UTF-8 byte tokens) follow the offline aligner's
    # last source index, restricted to tokens actually retained at the cut.
    positions = {
        end: i for i, (start, end) in enumerate(source_encoding.offset_mapping[:source_count]) if end > start
    }
    alignment = []
    for start, end in target_encoding.offset_mapping[:target_count]:
        boundary_index = bisect_right(shared, end) - 1
        alignment.append(
            positions[shared[boundary_index]] if boundary_index >= 0 and end > start else UNALIGNED_TOKEN
        )
    return alignment, target_encoding.input_ids[:target_count], target_encoding.input_ids[target_count:]


@dataclass
class _Direction:
    source: "Model"
    target: "Model"
    layers: torch.Tensor
    weights: torch.Tensor
    source_mean: torch.Tensor
    source_std: torch.Tensor
    target_mean: torch.Tensor
    target_std: torch.Tensor


def _load_map(
    source: "Model", target: "Model", checkpoint_file: CheckpointFile, normalization_file: CheckpointFile
) -> _Direction:
    """Load and check one direction's affine map against its two models."""
    device = target.model.device
    checkpoint = _load(*checkpoint_file)
    norms = _load(*normalization_file)["model"]
    layers = torch.as_tensor(checkpoint["layers"], device=device)
    weights = checkpoint["weights"].to(device=device, dtype=torch.float32)

    def statistic(name: str, adapter: "Model") -> torch.Tensor:
        config = adapter.model.config
        head_dimension = config.hidden_size // config.num_attention_heads
        tensor = norms[name]
        if tensor.shape != (
            KV_COMPONENTS,
            config.num_hidden_layers * config.num_key_value_heads,
            head_dimension,
        ):
            raise ValueError(f"Incompatible {name} feature layout")
        return tensor.to(device=device, dtype=torch.float32)

    direction = _Direction(
        source=source,
        target=target,
        layers=layers,
        weights=weights,
        source_mean=statistic("source_mean", source),
        source_std=statistic("source_std", source),
        target_mean=statistic("target_mean", target),
        target_std=statistic("target_std", target),
    )
    source_config, target_config = source.model.config, target.model.config
    if (
        layers.ndim != 2
        or layers.shape[0] != target_config.num_hidden_layers
        or layers.dtype != torch.long
        or layers.min() < 0
        or layers.max() >= source_config.num_hidden_layers
    ):
        raise ValueError("Incompatible checkpoint source-layer selection")
    inputs = layers.shape[1] * source_config.num_key_value_heads * direction.source_mean.shape[-1]
    outputs = target_config.num_key_value_heads * direction.target_mean.shape[-1]
    if direction.weights.shape != (KV_COMPONENTS, target_config.num_hidden_layers, inputs + 1, outputs):
        raise ValueError("Incompatible affine weight layout")
    return direction


def _project_prefix(
    direction: _Direction, cache: Any, alignment: list[int], prefix_length: int
) -> torch.Tensor:
    source = direction.source.model
    keys = torch.stack([layer.keys[0] for layer in cache.layers])  # layer, head, token, head_dimension
    values = torch.stack([layer.values[0] for layer in cache.layers])
    positions = torch.arange(keys.size(2), device=keys.device)[None]
    cos, sin = source.model.rotary_emb(keys, positions)
    # Live source keys already include RoPE. The map was fit to pre-RoPE projections.
    keys = keys * cos - rotate_half(keys) * sin
    # Checkpoint layout is [token, key/value, layer × head, head dimension].
    features = torch.stack((keys, values)).permute(3, 0, 1, 2, 4).flatten(2, 3)
    features = features.to(direction.weights.device)
    output = direction.target_mean.expand(prefix_length, *direction.target_mean.shape).clone()
    indices = torch.tensor(alignment, device=features.device)
    for batch in (indices >= 0).nonzero().flatten().split(CACHE_TRANSLATION_BATCH_SIZE):
        if not batch.numel():
            continue
        batch_features = (features[indices[batch]].float() - direction.source_mean) / direction.source_std
        batch_features = batch_features.unflatten(-2, (-1, source.config.num_key_value_heads))[
            :, :, direction.layers
        ].flatten(-3)
        # The final weight row supplies the affine bias.
        batch_features = torch.cat((batch_features, torch.ones_like(batch_features[..., :1])), dim=-1)
        mapped = torch.einsum("brli,rlio->brlo", batch_features, direction.weights)
        output[batch] = (
            mapped.reshape(-1, *direction.target_mean.shape) * direction.target_std + direction.target_mean
        )

    return output


class _PrefixMetadata(Protocol):
    tandem_model_name: str
    tandem_model_revision: str | None
    tandem_token_ids: list[int]


class CacheMapper:
    """Load each direction's pinned map once for existing Tandem Models."""

    def __init__(self, models: Iterable["Model"], directions: DirectionFiles = DIRECTIONS) -> None:
        models_by_name = {model.model_name: model for model in models}
        self.directions: dict[tuple[str, str], _Direction] = {}
        for (source_pin, target_pin), (checkpoint_file, normalization_file) in directions.items():
            pair = source_pin[0], target_pin[0]
            if pair in self.directions:
                raise ValueError(f"Duplicate direction {pair}")
            source, target = models_by_name.get(source_pin[0]), models_by_name.get(target_pin[0])
            if (
                source is None
                or target is None
                or (source.model_name, source.revision) != source_pin
                or (target.model_name, target.revision) != target_pin
            ):
                raise ValueError(f"Direction {pair} requires its pinned model/tokenizer revisions")
            self.directions[pair] = _load_map(source, target, checkpoint_file, normalization_file)

    @torch.no_grad()
    def __call__(
        self,
        *,
        cache: Any,
        source_model: str,
        target_model: AnswerModel,
        conversation_text: str,
        cached_token_ids: list[int],
        prefix_boundary: int,
    ) -> tuple[DynamicCache, list[int]]:
        """Return the translated prefix and the remaining target token IDs.

        Unsupported pairs raise UnsupportedTranslationError. Invalid provenance,
        token boundaries, and mismatched model instances raise ValueError.
        """
        direction = self.directions.get((source_model, target_model.model_name))
        if direction is None:
            raise UnsupportedTranslationError(source_model, target_model.model_name)
        if target_model is not direction.target:
            raise ValueError("Use the target instance supplied to the mapper")
        if (
            getattr(cache, "tandem_model_revision", None) != direction.source.revision
            or getattr(cache, "tandem_model_name", None) != source_model
            or getattr(cache, "tandem_token_ids", None) != cached_token_ids
            or cache.get_seq_length() != len(cached_token_ids)
        ):
            raise ValueError("Source cache provenance or token IDs do not match")
        direction.source._validate_cache(cache)
        target_adapter = direction.target
        alignment, prefix, suffix = _split(
            direction.source.tokenizer,
            target_adapter.tokenizer,
            conversation_text,
            prefix_boundary,
            cached_token_ids,
        )
        output = _project_prefix(direction, cache, alignment, len(prefix))
        target = target_adapter.model
        config = target.config
        shaped = output.to(target.dtype).reshape(
            len(prefix), KV_COMPONENTS, config.num_hidden_layers, config.num_key_value_heads, -1
        )
        cos, sin = target.model.rotary_emb(shaped, torch.arange(len(prefix), device=target.device)[None])
        translated = DynamicCache(config=config)
        for layer in range(config.num_hidden_layers):
            key, value = (part.transpose(0, 1).unsqueeze(0) for part in shaped[:, :, layer].unbind(1))
            translated.update(key * cos + rotate_half(key) * sin, value.contiguous(), layer)
        metadata = cast(_PrefixMetadata, translated)
        metadata.tandem_model_name = target_model.model_name
        metadata.tandem_model_revision = target_adapter.revision
        metadata.tandem_token_ids = prefix
        return translated, suffix
