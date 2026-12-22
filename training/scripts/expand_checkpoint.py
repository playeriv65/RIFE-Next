"""Fit a checkpoint to a recipe with more or reshaped parameters, so that `train.py --init_from` can branch into that network.

    python scripts/expand_checkpoint.py <run>/checkpoints/step_N OUT --recipe configs/<new>.toml

The new parameters take the network's initial values (zero for `arch.output_samples`, which leaves every output unchanged) in the
student and its EMA, and an empty AdamW state with step 0. The last convolution of a block that now predicts on the 1/4 grid
(`arch.block4_output_stride = 4`) becomes the 3x3 convolution whose output is the 4x4 average of the old one's, also with an empty AdamW
state. Everything else, the RNG states and the counters included, is copied. A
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


def average_lastconv(weight, bias):
    """3x3 convolution equal to `ConvTranspose2d(c, 4 n, 4, 2, 1)` + `PixelShuffle(2)` + the average over 4x4 output pixels."""
    taps = (
        weight.new_tensor([[0, 0, 0, 1], [0, 1, 1, 0], [1, 0, 0, 0]]) / 2
    )  # offset -1, 0, 1 of the input <- kernel index
    maps = weight.unflatten(1, (-1, 4)).mean(2).transpose(0, 1)
    return torch.einsum('oimn,ym,xn->oiyx', maps, taps, taps).contiguous(), bias.view(-1, 4).mean(1)


def reshape_lastconvs(old, new):
    """`old` with every `lastconv` replaced that has another shape in `new`, and the names of the replaced tensors."""
    out, replaced = dict(old), []
    for key in old:
        block, _, name = key.partition('.lastconv.0.')
        if name == 'weight' and key in new and new[key].shape[2:] == (3, 3):
            names = [f'{block}.lastconv.0.{x}' for x in ('weight', 'bias')]
            out.update(zip(names, average_lastconv(*(old[k] for k in names)), strict=True))
            replaced += names
    return out, replaced


def expand_weights(old, new):
    """`new` (a state dict of the larger network) with the tensors of `old` in place."""
    old, _ = reshape_lastconvs(old, new)
    wrong = [k for k, v in old.items() if k not in new or new[k].shape != v.shape]
    if wrong:
        raise ValueError(f'the recipe has no such parameters: {wrong}')
    return {k: old.get(k, v) for k, v in new.items()}


def expand_optimizer(state, old_names, parameters, replaced=()):
    """AdamW state with the entries moved to the indices of `parameters` (name -> tensor, in the order of the larger network), empty
    for new and `replaced` ones."""
    (group,) = state['param_groups']
    if group['params'] != list(range(len(old_names))) or len(state['state']) != len(old_names):
        raise ValueError(f'expected one AdamW state for each of {len(old_names)} parameters')
    entries = dict(zip(old_names, (state['state'][i] for i in group['params'])))
    step = next(iter(entries.values()))['step']
    entries = {k: v for k, v in entries.items() if k not in replaced}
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
    _, replaced = reshape_lastconvs(student, parameters)
    if not added and not replaced:
        raise SystemExit(f'{args.source} already fits {args.recipe}')
    optimizer = torch.load(args.source / OPTIMIZER, map_location='cpu', weights_only=True)
    ema = torch.load(args.source / EMA, map_location='cpu', weights_only=True)
    out_student, out_ema = expand_weights(student, parameters), expand_weights(ema, parameters)
    old_names = [k for k in parameters if k in student]
    out_optimizer = expand_optimizer(optimizer, old_names, parameters, replaced)
    for i, (k, p) in enumerate(parameters.items()):
        if out_optimizer['state'][i]['exp_avg'].shape != p.shape:
            raise ValueError(f'{k}: AdamW state of another parameter')
    shutil.copytree(args.source, args.out)
    save_file(out_student, args.out / STUDENT, metadata={'format': 'pt'})
    torch.save(out_ema, args.out / EMA)
    torch.save(out_optimizer, args.out / OPTIMIZER)
    print(f'{args.out}: added {added}, reshaped {replaced}')


if __name__ == '__main__':
    main()
