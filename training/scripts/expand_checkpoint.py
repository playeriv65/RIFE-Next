"""Add the parameters that a recipe has and a checkpoint lacks, so that `train.py --init_from` can branch into a larger network.

    python scripts/expand_checkpoint.py <run>/checkpoints/step_N OUT --recipe configs/<new>.toml

The new parameters take the network's initial values (zero for `arch.output_samples`, which leaves every output unchanged) in the
student and its EMA, and an empty AdamW state with step 0. Everything else, the RNG states and the counters included, is copied. A
parameter that the recipe lacks or that has another shape is an error."""

import argparse
import shutil
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model.factory import build_flownet
from model.recipe import load_recipe

STUDENT, EMA, OPTIMIZER = 'model.safetensors', 'custom_checkpoint_0.pkl', 'optimizer.bin'


def expand_weights(old, new):
    """`new` (a state dict of the larger network) with the tensors of `old` in place."""
    wrong = [k for k, v in old.items() if k not in new or new[k].shape != v.shape]
    if wrong:
        raise ValueError(f'the recipe has no such parameters: {wrong}')
    return {k: old.get(k, v) for k, v in new.items()}


def expand_optimizer(state, old_names, parameters):
    """AdamW state with the entries moved to the indices of `parameters` (name -> tensor, in the order of the larger network)."""
    (group,) = state['param_groups']
    if group['params'] != list(range(len(old_names))) or len(state['state']) != len(old_names):
        raise ValueError(f'expected one AdamW state for each of {len(old_names)} parameters')
    entries = dict(zip(old_names, (state['state'][i] for i in group['params'])))
    step = next(iter(entries.values()))['step']
    fresh = lambda p: {
        'step': torch.zeros_like(step),
        'exp_avg': torch.zeros_like(p),
        'exp_avg_sq': torch.zeros_like(p),
    }
    return {
        'state': {i: entries.get(k) or fresh(p) for i, (k, p) in enumerate(parameters.items())},
        'param_groups': [{**group, 'params': list(range(len(parameters)))}],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('source', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--recipe', required=True)
    args = parser.parse_args()
    net = build_flownet(load_recipe(args.recipe))
    if list(net.buffers()):
        raise ValueError('buffers are not handled')
    parameters = {k: v.detach() for k, v in net.named_parameters()}
    student = load_file(args.source / STUDENT)
    added = [k for k in parameters if k not in student]
    if not added:
        raise SystemExit(f'{args.source} already has every parameter of {args.recipe}')
    optimizer = torch.load(args.source / OPTIMIZER, map_location='cpu', weights_only=True)
    ema = torch.load(args.source / EMA, map_location='cpu', weights_only=True)
    out_student, out_ema = expand_weights(student, parameters), expand_weights(ema, parameters)
    old_names = [k for k in parameters if k in student]
    out_optimizer = expand_optimizer(optimizer, old_names, parameters)
    for i, (k, p) in enumerate(parameters.items()):
        if out_optimizer['state'][i]['exp_avg'].shape != p.shape:
            raise ValueError(f'{k}: AdamW state of another parameter')
    shutil.copytree(args.source, args.out)
    save_file(out_student, args.out / STUDENT, metadata={'format': 'pt'})
    torch.save(out_ema, args.out / EMA)
    torch.save(out_optimizer, args.out / OPTIMIZER)
    print(f'{args.out}: added {added}')


if __name__ == '__main__':
    main()
