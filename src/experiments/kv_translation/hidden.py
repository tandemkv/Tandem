"""Hidden-state translator: predict Qwen's per-layer residual inputs, then let Qwen's own frozen input norm and
K/V projections build the cache, so every translated column is one Qwen-shaped state per layer.

Layer 0 is exact: its input is the token embedding. For layers 1 and up, the prediction is the token embedding
plus a residual read from the overlap-pooled K and V of several SmolLM layers and the embedding itself,
through a per-layer bottleneck, a depthwise convolution over neighbouring tokens, and SiLU. The header line
("Passage 1:") always keeps Qwen's own K/V, which is fixed text and so a deployable constant.
"""
import torch
from torch import nn

from mapper import capture, pool, target_embeddings

SOURCE_LAYERS = tuple(range(3, 32, 4))  # 8 evenly spaced SmolLM layers.


class HiddenTranslator(nn.Module):
    def __init__(self, source_dim, layers, hidden, width=192, kernel=5, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.down = nn.Parameter(torch.randn(layers - 1, source_dim, width, generator=g) / source_dim ** 0.5)
        self.embed = nn.Parameter(torch.randn(layers - 1, hidden, width, generator=g) / hidden ** 0.5)
        self.conv = nn.Parameter(torch.zeros(layers - 1, width, kernel))
        self.up = nn.Parameter(torch.zeros(layers - 1, width, hidden))
        self.scale = nn.Parameter(torch.ones(layers - 1))

    def forward(self, x, e):
        """x [token, source_dim] and e [token, hidden] -> predicted inputs of layers 1.. [layer, token, hidden]."""
        u = e / e.pow(2).mean(-1, keepdim=True).sqrt()
        z = torch.einsum('ti,lio->lot', x, self.down) + torch.einsum('ti,lio->lot', u, self.embed)
        layers, width, count = z.shape
        mixed = torch.nn.functional.conv1d(z.reshape(1, layers * width, count), self.conv.reshape(layers * width, 1, -1),
                                           padding=self.conv.shape[-1] // 2, groups=layers * width)
        delta = torch.einsum('lot,loh->lth', torch.nn.functional.silu(mixed.view(layers, width, count) + z), self.up)
        return self.scale[:, None, None] * e[None] + delta


def build(state):
    """A translator from a saved state dict."""
    layers, source_dim, width = state['down'].shape
    module = HiddenTranslator(source_dim, layers + 1, state['embed'].shape[1], width, state['conv'].shape[-1])
    module.load_state_dict(state)
    return module


def source_inputs(source, overlap, normalization, source_heads):
    """Overlap-pooled, normalized SmolLM K and V of SOURCE_LAYERS for each target token: [token, dims]."""
    source, alignment = pool(source, overlap)
    indices = torch.tensor(alignment, dtype=torch.long, device=source.device)
    x = (source[indices.clamp(min=0)].float() - normalization['source_mean']) / normalization['source_std']
    x = x.unflatten(-2, (-1, source_heads))[:, :, list(SOURCE_LAYERS)].flatten(1)
    return x * (indices >= 0)[:, None]


def keys_values(qwen, states):
    """Unrotated K/V features [token, role, layer-head, dim] from per-layer residual inputs [layer, token, hidden]."""
    heads, out = qwen.config.num_key_value_heads, []
    for layer, x in zip(qwen.model.layers, states):
        x = layer.input_layernorm(x)
        out.append(torch.stack((layer.self_attn.k_proj(x), layer.self_attn.v_proj(x))).unflatten(-1, (heads, -1)))
    return torch.cat(out, dim=2).permute(1, 0, 2, 3)


def translate_hidden(qwen, module, prepared, normalization, source_heads, header):
    """The translated prefix cache, with the first `header` tokens taken from Qwen itself."""
    e = target_embeddings(qwen, prepared.target_ids).float()
    x = source_inputs(prepared.source, prepared.overlap, normalization, source_heads)
    states = torch.cat((e[None], module(x, e)))
    features = keys_values(qwen, states.to(qwen.dtype))
    if header:
        features = torch.cat((capture(qwen, prepared.target_ids[:header]).to(features), features[header:]))
    return features
