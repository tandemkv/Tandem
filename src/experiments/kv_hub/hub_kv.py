# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "torch==2.9.1", "transformers==4.57.1", "accelerate==1.9.0", "safetensors==0.6.2", "huggingface-hub==0.36.0",
#   "sentencepiece==0.2.0", "protobuf==6.31.1",
# ]
# ///
"""Tandem v2 groundwork: K/V from per-layer residual inputs, for a hidden-state hub between two model families.

kv_from_hidden applies a frozen layer's input norm, K/V projections, Qwen3's per-head key norm when present, and
RoPE as the model applies it, so a rebuilt cache matches the native one. The check rebuilds each model's own cache from its hidden states
and compares it with the cache the model writes, plus the next-token logits after a short suffix.

  hub_kv.py check   -> per-model max relative error of rebuilt K/V and top-1 agreement after the suffix
"""
import argparse
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

MODELS = {  # name: (repo, revision)
    'qwen3': ('Qwen/Qwen3-4B', '1cfa9a7208912126459214e8b04321603b3df60c'),
    'mistral': ('mistralai/Mistral-7B-Instruct-v0.3', 'c170c708c41dac9275d15a8fff4eca08d52bab71'),
    'llama': ('meta-llama/Llama-3.1-8B-Instruct', '0e9e39f249a16976918f6564b8830bc894c89659'),  # Gated.
    'olmo': ('allenai/OLMo-2-1124-7B-Instruct', '470b1fba1ae01581f270116362ee4aa1b97f4c84'),
    'glm': ('zai-org/glm-4-9b-chat-hf', '8599336fc6c125203efb2360bfaf4c80eef1d1bf'),
    'qwen3_14b': ('Qwen/Qwen3-14B', '40c069824f4251a91eefaf281ebe4c544efd3e18'),  # Same tokenizer as Qwen3-4B.
}
# Config fixes applied at load. The HF conversion of GLM-4-9B-chat keeps rope_theta 10000, but the original model
# scales the RoPE base by rope_ratio 500 (zai-org/glm-4-9b-chat, modeling_chatglm.py), so the true base is 5e6.
# Hubs trained before this fix (GLM adapters up to v2glm2) were trained against rope_theta 10000.
OVERRIDES = {'glm': {'rope_theta': 5_000_000.0}}


def load(name, device='cuda', dtype=torch.bfloat16, overrides=True):
    repo, revision = MODELS[name]
    tokenizer = AutoTokenizer.from_pretrained(repo, revision=revision)
    extra = OVERRIDES.get(name, {}) if overrides else {}
    model = AutoModelForCausalLM.from_pretrained(repo, revision=revision, dtype=dtype, attn_implementation='sdpa',
                                                 **extra).to(device).eval()
    return tokenizer, model


def rotate_half(x):
    a, b = x.chunk(2, dim=-1)
    return torch.cat((-b, a), dim=-1)


def project(model, layer, x, role='k'):
    """Pre-RoPE keys, values or queries [token, heads, dim] from residual inputs x, as the layer computes them.

    Qwen3, Mistral and Llama normalize the layer input first; OLMo-2 normalizes after attention instead. Qwen3
    normalizes each key and query head; OLMo-2 normalizes the whole key and query projection before splitting heads.
    """
    block = model.model.layers[layer]
    attention, config = block.self_attn, model.config
    dim = getattr(config, 'head_dim', None) or config.hidden_size // config.num_attention_heads
    h = x.to(model.dtype)
    if hasattr(block, 'input_layernorm'):
        h = block.input_layernorm(h)
    out = getattr(attention, f'{role}_proj')(h)
    norm = getattr(attention, f'{role}_norm', None)
    if norm is not None and norm.weight.shape[0] == out.shape[-1]:
        out = norm(out)
    out = out.view(len(x), -1, dim)
    if norm is not None and norm.weight.shape[0] == dim:
        out = norm(out)
    return out


def rotate(model, layer, k, positions):
    """Keys [token, heads, dim] rotated exactly as the layer does, returned as [1, heads, token, dim].

    Each architecture's own RoPE is used: GLM rotates interleaved pairs of half of each head, OLMo-2 rotates in
    float32, and the others rotate whole heads in the model dtype.
    """
    attention = model.model.layers[layer].self_attn
    cos, sin = model.model.rotary_emb(k, positions[None])
    k = k.transpose(0, 1)[None]
    _, k = sys.modules[type(attention).__module__].apply_rotary_pos_emb(k, k, cos, sin)
    return k.to(model.dtype)


@torch.no_grad()
def kv_from_hidden(model, layer, x, positions, gain=None):
    """Rotated keys and values [1, kv heads, token, dim] for residual inputs x [token, hidden] at positions.

    gain, if given, is a log-scale [2, kv heads] applied to keys and values before RoPE (the stage-2 hub gains).
    """
    k, v = project(model, layer, x, 'k'), project(model, layer, x, 'v')
    if gain is not None:
        k, v = k * gain[0].exp()[:, None].to(k.dtype), v * gain[1].exp()[:, None].to(v.dtype)
    return rotate(model, layer, k, positions), v.to(model.dtype).transpose(0, 1)[None]


@torch.no_grad()
def residual_inputs(model, ids):
    """Each layer's residual input [layer, token, hidden] and the cache the model writes for ids."""
    out = model(input_ids=torch.tensor([ids], device=model.device), use_cache=True, output_hidden_states=True)
    return torch.stack(out.hidden_states[:-1])[:, 0], out.past_key_values


@torch.no_grad()
def check(name, prompt, suffix):
    tokenizer, model = load(name)
    ids = tokenizer(prompt, add_special_tokens=True).input_ids
    rest = tokenizer(suffix, add_special_tokens=False).input_ids
    states, native = residual_inputs(model, ids)
    positions = torch.arange(len(ids), device=model.device)
    rebuilt, worst = DynamicCache(config=model.config), 0.0
    for layer in range(model.config.num_hidden_layers):
        k, v = kv_from_hidden(model, layer, states[layer], positions)
        nk, nv = native.layers[layer].keys, native.layers[layer].values
        for a, b in ((k, nk), (v, nv)):
            worst = max(worst, ((a.float() - b.float()).norm() / b.float().norm()).item())
        rebuilt.update(k, v, layer)
    logits = []
    for cache in (native, rebuilt):
        start = cache.get_seq_length()
        pos = torch.arange(start, start + len(rest), device=model.device)
        logits.append(model(input_ids=torch.tensor([rest], device=model.device), past_key_values=cache,
                            cache_position=pos, position_ids=pos[None]).logits[0, -1].float())
    same = bool(logits[0].argmax() == logits[1].argmax())
    gap = (logits[0] - logits[1]).abs().max().item()
    print(f'{name}: layers {model.config.num_hidden_layers} tokens {len(ids)} max K/V rel err {worst:.2e} '
          f'top1 same {same} max logit gap {gap:.3f}', flush=True)
    del model
    torch.cuda.empty_cache()
    return worst, same


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command', choices=('check',))
    args = parser.parse_args()
    prompt = ('The Treaty of Westphalia, signed in 1648, ended the Thirty Years\' War and established principles '
              'of state sovereignty that shaped European diplomacy for centuries. Negotiations took place in the '
              'cities of Osnabrück and Münster, involving delegates from the Holy Roman Empire, France, Sweden, '
              'Spain, and the Dutch Republic. ') * 2
    suffix = '\nQuestion: In which year was the treaty signed?\nAnswer:'
    results = {name: check(name, prompt, suffix) for name in MODELS}
    ok = all(err < 1e-5 and same for err, same in results.values())
    print('CHECK PASSED' if ok else 'CHECK FAILED')


if __name__ == '__main__':
    main()
