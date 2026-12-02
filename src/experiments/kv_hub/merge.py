# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["torch==2.9.1"]
# ///
"""Merge hubs that each added one model to the same frozen base into one hub with every model.

Each onboarded hub keeps the base weights and gains bit-identical, so the merge is a union: the base, plus each
added model's own layers and gains. The merge fails if any shared weight differs between inputs.

  merge.py --base hub-1410.pt --add llama.pt olmo.pt glm.pt --out hub-all.pt
"""
import argparse
from pathlib import Path

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--add', type=Path, nargs='+', required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    base = torch.load(args.base, map_location='cpu', weights_only=False)
    merged = {**base, 'state': dict(base['state']), 'configs': dict(base['configs']), 'gains': dict(base['gains'])}
    merged['shape'] = dict(base.get('shape', {}), layered=list(base.get('shape', {}).get('layered', [])))
    for path in args.add:
        saved = torch.load(path, map_location='cpu', weights_only=False)
        new = [m for m in saved['configs'] if m not in base['configs']]
        assert len(new) == 1, (path, new)
        for key, value in saved['state'].items():
            if key in base['state']:
                assert torch.equal(value, base['state'][key]), (path, key)
            else:
                assert key not in merged['state'], (path, key)
                merged['state'][key] = value
        for m, gain in saved['gains'].items():
            if m in base['gains']:
                assert torch.equal(gain, base['gains'][m]), (path, m)
        merged['configs'][new[0]] = saved['configs'][new[0]]
        merged['gains'][new[0]] = saved['gains'][new[0]]
        merged['shape']['layered'] += [m for m in saved.get('shape', {}).get('layered', []) if m == new[0]]
        print(f'{path}: added {new[0]}', flush=True)
    torch.save(merged, args.out)
    print(f'merged models {list(merged["configs"])} -> {args.out}', flush=True)


if __name__ == '__main__':
    main()
