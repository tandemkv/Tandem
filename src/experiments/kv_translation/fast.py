"""Inference-only translation in a few batched bfloat16 kernels, for timing. Matches `mapper.translate`.

Normalization is folded into the weights once: the affine map becomes one batched matmul over every role and
target layer, the mixing residual two batched matmuls around a grouped convolution, and RoPE is applied once
to the stacked keys before the cache is filled with views. `start` maps only tokens from there on (plus a
two-token left halo for the convolution), for caches whose lead Qwen computes itself.
"""
import torch
from transformers import DynamicCache
from transformers.models.qwen2.modeling_qwen2 import rotate_half



class FastMap:
    def __init__(self, checkpoint, normalization, source_heads, dtype=torch.bfloat16):
        if checkpoint.get('coupled') or 'up' in checkpoint:
            raise ValueError('FastMap supports the affine map and the mixing residual only')
        n = {k: normalization[k].float() for k in ('source_mean', 'source_std', 'target_mean', 'target_std')}
        self.dtype, self.heads, self.shape = dtype, source_heads, n['target_mean'].shape  # [role, layer-head, dim]
        self.target_mean = n['target_mean']  # Pointwise adds stay in float32; only the matmuls run in dtype.
        roles, layers = checkpoint['weights'].shape[:2]
        sm, ss = (n[k].unflatten(-2, (-1, source_heads)).flatten(-2) for k in ('source_mean', 'source_std'))
        index = checkpoint['layers'].long().to(sm.device)  # [target layer, source layers]
        sm, ss = sm[:, index].flatten(-2), ss[:, index].flatten(-2)  # [role, target layer, inputs]
        w = checkpoint['weights'].float()
        a, b = w[..., :-1, :] / ss[..., None], w[..., -1, :] - torch.einsum('rli,rlio->rlo', sm / ss, w[..., :-1, :])
        std, mean = (n[k].reshape(roles, layers, -1) for k in ('target_std', 'target_mean'))
        self.a, self.b = (a * std[..., None, :]).to(dtype), b * std + mean
        self.layers, self.mix = index, 'mix_down' in checkpoint
        if self.mix:
            mix_layers = checkpoint['mix_layers'].long().to(sm.device)
            m = n['source_mean'].unflatten(-2, (-1, source_heads))[:, mix_layers].flatten()
            s = n['source_std'].unflatten(-2, (-1, source_heads))[:, mix_layers].flatten()
            down = checkpoint['mix_down'].float()
            self.mix_layers, self.proj = mix_layers, None
            if 'mix_proj' in checkpoint:  # Fold the normalization into the shared projection instead.
                count = len(mix_layers)
                m, s = (v.view(2, count, -1).transpose(0, 1).flatten(1) for v in (m, s))  # [source layer, K then V]
                proj = checkpoint['mix_proj'].float()
                self.proj = (proj / s[..., None]).to(dtype)
                bias = -torch.einsum('li,lip->lp', m / s, proj).flatten()
                self.down, self.down_bias = down.to(dtype), torch.einsum('i,lio->lo', bias, down).to(dtype)
            else:
                self.down, self.down_bias = (down / s[None, :, None]).to(dtype), (-torch.einsum('i,lio->lo', m / s, down)).to(dtype)
            self.conv = checkpoint['mix_conv'].to(dtype)
            scale = n['target_std'].reshape(roles, layers, -1).transpose(0, 1).flatten(1)  # [layer, role then dims]
            self.up = (checkpoint['mix_up'].float() * scale[:, None, :]).to(dtype)
            self.emb = checkpoint['mix_emb'].to(dtype) if 'mix_emb' in checkpoint else None

    @staticmethod
    def plan(rows, device, start=0):
        """The pooling plan for target tokens start.. (minus the halo): CPU work done once per tokenized prefix."""
        first = max(start - 2, 0)
        pairs = [(t, i, w) for t, row in enumerate(rows[first:]) for i, w in row]
        t, i, w = (torch.tensor(column, device=device) for column in zip(*pairs))
        valid = torch.tensor([bool(row) for row in rows[first:]], device=device)
        return t, i, w.float(), valid, first, start - first

    @torch.no_grad()
    def __call__(self, source, plan, embeddings=None):
        """Translated features [token, role, layer-head, dim] for the plan's tokens; embeddings cover the prefix."""
        t, i, w, valid, first, halo = plan
        count = len(valid)
        x = torch.zeros(count, source[0].numel(), device=source.device, dtype=self.dtype)
        x = x.index_add_(0, t, source.flatten(1)[i].to(self.dtype) * w[:, None].to(self.dtype)).view(count, *source.shape[1:])
        grouped = x.unflatten(-2, (-1, self.heads)).flatten(-2)  # [token, role, source layer, heads * dim]
        inputs = grouped[:, :, self.layers].flatten(-2)  # [token, role, target layer, inputs]
        y = torch.einsum('trli,rlio->trlo', inputs, self.a).float() + self.b
        y = torch.where(valid[:, None, None, None], y, self.target_mean.view(y.shape[1:]))  # No source: the prior.
        if self.mix:
            read = grouped[:, :, self.mix_layers]  # [token, role, source layer, heads * dim]
            if self.proj is not None:
                read = torch.einsum('tli,lip->tlp', read.transpose(1, 2).flatten(2), self.proj)
            z = (torch.einsum('ti,lio->lot', read.flatten(1), self.down)
                 + self.down_bias[..., None]) * valid[None, None]
            if self.emb is not None:
                e = embeddings[first:first + count].to(self.dtype)
                z = z + torch.einsum('ti,lio->lot', e / e.float().pow(2).mean(-1, keepdim=True).sqrt().to(self.dtype),
                                     self.emb)
            layers, width, _ = z.shape
            mixed = torch.nn.functional.conv1d(z.reshape(1, layers * width, count), self.conv.reshape(layers * width, 1, -1),
                                               padding=self.conv.shape[-1] // 2, groups=layers * width)
            delta = torch.einsum('lot,lop->tlp', torch.nn.functional.silu(mixed.view(layers, width, count) + z), self.up)
            y = y + delta.unflatten(-1, (2, -1)).transpose(1, 2).float()
        return y.reshape(count, *self.shape)[halo:]  # float32; fast_cache applies RoPE before the cast.


@torch.no_grad()
def fast_cache(model, features, lead=None):
    """A Qwen cache from unrotated features, with RoPE applied once; `lead` is an optional native cache to extend."""
    config = model.config
    layers, heads = config.num_hidden_layers, config.num_key_value_heads
    offset = lead.get_seq_length() if lead is not None else 0
    positions = torch.arange(offset, offset + len(features), device=features.device)[None]
    features = features.float()  # RoPE in float32: bfloat16 angles drift at long positions with theta 1e6.
    cos, sin = model.model.rotary_emb(features, positions)  # [1, token, dim]
    keys, values = features.unbind(1)  # [token, layer-head, dim]
    keys = keys * cos[0, :, None] + rotate_half(keys) * sin[0, :, None]
    keys, values = (t.to(model.dtype).view(len(features), layers, heads, -1).permute(1, 2, 0, 3).contiguous()
                    for t in (keys, values))
    cache = lead if lead is not None else DynamicCache(config=config)
    for layer in range(layers):
        cache.update(keys[layer][None], values[layer][None], layer)
    return cache
