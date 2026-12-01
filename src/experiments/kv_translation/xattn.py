"""Unpooled local cross-attention aligner: a residual on a frozen linear map's K/V (xattn1).

Each target token reads the last `window` source tokens it overlaps or follows, at six SmolLM layers, without
pooling them first. A small trunk seeded with Qwen's own token embedding runs blocks of (causal depthwise
convolution over target tokens, gathered cross-attention into the source window with a learned bias per
relative position, SwiGLU), then predicts a K/V change in normalized target units. A per-role, per-layer-head
gain scales the centred result. The readout starts near zero, so step 0 reproduces the base map.
"""
import math

import torch
import torch.nn.functional as F
from torch import nn

SOURCE_LAYERS = (3, 7, 11, 15, 19, 23)


def windows(rows, window, device):
    """For each target token, the last `window` source token indices up to its last overlapping one: [T, W], mask."""
    last, current = [], -1
    for row in rows:
        if row:
            current = max(i for i, _ in row)
        last.append(current)
    last = torch.tensor(last, device=device)
    index = last[:, None] - torch.arange(window - 1, -1, -1, device=device)  # Oldest to newest.
    return index.clamp(min=0), index >= 0


class Block(nn.Module):
    def __init__(self, width, heads, window, kernel=7):
        super().__init__()
        self.heads, self.kernel = heads, kernel
        self.norm1, self.conv = nn.RMSNorm(width), nn.Conv1d(width, width, kernel, groups=width)
        self.norm2 = nn.RMSNorm(width)
        self.q, self.kv = nn.Linear(width, width, bias=False), nn.Linear(width, 2 * width, bias=False)
        self.o = nn.Linear(width, width, bias=False)
        self.bias = nn.Parameter(torch.zeros(heads, window))  # Per head and relative source position.
        self.norm3 = nn.RMSNorm(width)
        self.up, self.down = nn.Linear(width, 6 * width, bias=False), nn.Linear(3 * width, width, bias=False)

    def forward(self, y, memory, index, mask):
        count, width = y.shape
        heads, dim = self.heads, width // self.heads
        x = F.pad(self.norm1(y).T[None], (self.kernel - 1, 0))  # Causal over target tokens.
        y = y + self.conv(x)[0].T
        q = self.q(self.norm2(y)).view(count, heads, 1, dim)
        k, v = self.kv(memory).chunk(2, dim=-1)
        k, v = (t[index].view(count, -1, heads, dim).transpose(1, 2) for t in (k, v))  # [T, H, W, dim]
        logits = (q @ k.transpose(-1, -2)).squeeze(2) / math.sqrt(dim) + self.bias
        weights = logits.masked_fill(~mask[:, None, :], float('-inf')).softmax(-1).nan_to_num(0.0)
        y = y + self.o((weights[:, :, None, :] @ v).reshape(count, width))
        a, b = self.up(self.norm3(y)).chunk(2, dim=-1)
        return y + self.down(F.silu(a) * b)


class Aligner(nn.Module):
    def __init__(self, source_dim, embed_dim, roles, layer_heads, head_dim, width=512, blocks=4, heads=8, window=8):
        super().__init__()
        self.config = dict(source_dim=source_dim, embed_dim=embed_dim, roles=roles, layer_heads=layer_heads,
                           head_dim=head_dim, width=width, blocks=blocks, heads=heads, window=window)
        self.window = window
        self.source = nn.Linear(source_dim, width)
        self.embed = nn.Sequential(nn.RMSNorm(embed_dim), nn.Linear(embed_dim, width))
        self.blocks = nn.ModuleList(Block(width, heads, window) for _ in range(blocks))
        self.norm = nn.RMSNorm(width)
        self.readout = nn.Linear(width, roles * layer_heads * head_dim)
        nn.init.normal_(self.readout.weight, std=0.002)
        nn.init.zeros_(self.readout.bias)
        self.gain = nn.Parameter(torch.ones(roles, layer_heads))

    def forward(self, source, rows, embeddings, normalization, source_heads, windowed=None):
        """K/V change [token, role, layer-head, dim] in normalized target units for the target tokens of `rows`.

        `windowed` is an optional precomputed windows(rows, ...) result, to keep that CPU work out of the call.
        """
        pick = lambda t: t.unflatten(-2, (-1, source_heads))[..., list(SOURCE_LAYERS), :, :]  # noqa: E731
        mean, std = pick(normalization['source_mean']), pick(normalization['source_std'])
        x = ((pick(source).float() - mean) / std).to(self.source.weight.dtype)  # [S, role, layer, head, dim]
        memory = self.source(x.transpose(1, 2).flatten(1))  # Each layer's [K; V], six layers.
        index, mask = windowed or windows(rows, self.window, memory.device)
        y = self.embed(embeddings.to(memory.dtype))
        for block in self.blocks:
            y = block(y, memory, index, mask)
        c = self.config
        return self.readout(self.norm(y)).view(len(rows), c['roles'], c['layer_heads'], c['head_dim'])


def combine(base, delta, gain, normalization):
    """Base K/V plus the change, centred and scaled by the gain: [token, role, layer-head, dim]."""
    mean, std = normalization['target_mean'], normalization['target_std']
    return ((base - mean) + delta * std) * gain[..., None] + mean


def build(state, config):
    module = Aligner(**config)
    module.load_state_dict(state)
    return module
