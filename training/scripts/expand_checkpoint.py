"""Fit a checkpoint to a recipe with other parameters, so that `train.py --init_from` can branch into that network.

    python scripts/expand_checkpoint.py <run>/checkpoints/step_N OUT --recipe configs/<new>.toml [--keep_resconvs 4 0 2 3 6]

In the student, its EMA and the EMA Encoder:
- parameters that the checkpoint lacks take the network's initial values (zero for `arch.output_samples`, which leaves every output unchanged);
- convolutions that now work on a coarser grid are computed from the old ones: the last convolution of block 4 on the 1/4 grid
  (`arch.block4_output_stride`) and the last one of the Encoder at half resolution (`arch.feature_stride`) give the average of the old output over
  the new cell, the stem of block 4 (`arch.block4_image_stem`) sums the old 3x3 taps of the channels that it reads at every second pixel;
- a block with fewer ResConv layers keeps those named by `--keep_resconvs BLOCK LAYER...`.
Tensors that are taken over unchanged keep their AdamW state, all others start with an empty one (step 0). Everything else, the RNG states and
the counters included, is copied. A checkpoint tensor without a use in the recipe is an error."""

import argparse
import shutil
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model.factory import build_encoder, build_flownet
from model.recipe import load_recipe

STUDENT, OPTIMIZER = 'model.safetensors', 'optimizer.bin'
EMA, EMA_ENCODER = 'custom_checkpoint_0.pkl', 'custom_checkpoint_1.pkl'


def average_transposed(weight, shuffle):
    """3x3 convolution weight equal to `ConvTranspose2d(c, n, 4, 2, 1)` + `PixelShuffle(sqrt(shuffle))` + the average over one input cell."""
    taps = (
        weight.new_tensor([[0, 0, 0, 1], [0, 1, 1, 0], [1, 0, 0, 0]]) / 2
    )  # input offset -1, 0, 1 <- kernel index
    maps = weight.unflatten(1, (-1, shuffle)).mean(2).transpose(0, 1)
    return torch.einsum('oimn,ym,xn->oiyx', maps, taps, taps).contiguous()


def reshaped(name, old, shape):
    """(tensor for the new parameter `name` of `shape`, names of the old ones it is computed from), or None if no rule applies."""
    if name.endswith('.lastconv.0.weight') and shape[2:] == (3, 3):
        return average_transposed(old[name], 4), [name]
    if name.endswith('.lastconv.0.bias'):
        return old[name].view(-1, 4).mean(1), [name]
    if name.endswith('cnn3.weight') and shape[2:] == (3, 3):
        return average_transposed(old[name], 1), [name]
    stem, _, part = name.rpartition('.conv0.0.')
    if part in ('images.weight', 'images.bias', 'maps.weight'):
        source = f'{stem}.conv0.0.0.' + part.split('.')[1]
        if part == 'images.bias':
            return old[source].clone(), [source]
        n = old[source].shape[1] - shape[1]
        if part == 'images.weight':
            return old[source][:, : shape[1]].clone(), [source]
        return old[source][:, n:].sum((2, 3), keepdim=True), [source]
    return None


def convert(old, new, keep=None):
    """(state dict with the names and shapes of `new` from the tensors of `old`, {name: old name} of those taken over unchanged).
    `keep` = (block, layers): the ResConv layers of a block that become its layers 0, 1, ..."""
    out, origin, used = {}, {}, set()
    prefix = f'block{keep[0]}.convblock.' if keep else None
    for name, value in new.items():
        source = name
        if keep and name.startswith(prefix):
            layer, rest = name[len(prefix) :].split('.', 1)
            source = f'{prefix}{keep[1][int(layer)]}.{rest}'
        if source in old and old[source].shape == value.shape:
            out[name], origin[name] = old[source], source
            used.add(source)
        elif (made := reshaped(name, old, value.shape)) is not None:
            out[name] = made[0]
            used.update(made[1])
        elif source in old:
            raise ValueError(
                f'{name}: no rule from {tuple(old[source].shape)} to {tuple(value.shape)}'
            )
        else:
            out[name] = value
        if out[name].shape != value.shape:
            raise ValueError(f'{name}: {tuple(out[name].shape)} instead of {tuple(value.shape)}')
    unused = [k for k in old if k not in used and not (keep and k.startswith(prefix))]
    if unused:
        raise ValueError(f'the recipe has no such parameters: {unused}')
    return out, origin


def convert_optimizer(state, old_names, parameters, origin):
    """AdamW state for `parameters` (name -> tensor, in order), from the one of the parameters `old_names`: `origin` as `convert` returns it."""
    (group,) = state['param_groups']
    if group['params'] != list(range(len(old_names))) or len(state['state']) != len(old_names):
        raise ValueError(f'expected one AdamW state for each of {len(old_names)} parameters')
    entries = dict(zip(old_names, (state['state'][i] for i in group['params'])))
    step = next(iter(entries.values()))['step']
    out = {}
    for i, (name, p) in enumerate(parameters.items()):
        if name in origin:
            out[i] = entries[origin[name]]
            if out[i]['exp_avg'].shape != p.shape:
                raise ValueError(f'{name}: AdamW state of another parameter')
        else:
            out[i] = {
                'step': torch.zeros_like(step),
                'exp_avg': torch.zeros_like(p),
                'exp_avg_sq': torch.zeros_like(p),
            }
    return {
        'state': out,
        'param_groups': [{**group, 'params': list(range(len(parameters)))}],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('source', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--recipe', required=True)
    parser.add_argument(
        '--source_recipe', required=True, help='recipe of the checkpoint (its parameter order)'
    )
    parser.add_argument('--keep_resconvs', type=int, nargs='+', metavar=('BLOCK', 'LAYER'))
    args = parser.parse_args()
    recipe = load_recipe(args.recipe)
    net, encoder = build_flownet(recipe), build_encoder(recipe)
    if list(net.buffers()):
        raise ValueError('buffers are not handled')
    parameters = {k: v.detach() for k, v in net.named_parameters()}
    keep = args.keep_resconvs and (args.keep_resconvs[0], args.keep_resconvs[1:])
    load = lambda name: torch.load(args.source / name, map_location='cpu', weights_only=True)
    student, origin = convert(load_file(args.source / STUDENT), parameters, keep)
    old_names = [k for k, _ in build_flownet(load_recipe(args.source_recipe)).named_parameters()]
    converted = {
        EMA: convert(load(EMA), parameters, keep)[0],
        EMA_ENCODER: convert(load(EMA_ENCODER), encoder.state_dict())[0],
        OPTIMIZER: convert_optimizer(load(OPTIMIZER), old_names, parameters, origin),
    }
    shutil.copytree(args.source, args.out)
    save_file(student, args.out / STUDENT, metadata={'format': 'pt'})
    for name, state in converted.items():
        torch.save(state, args.out / name)
    print(f'{args.out}: empty AdamW state for {[k for k in parameters if k not in origin]}')


if __name__ == '__main__':
    main()
