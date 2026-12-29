"""Start weights of the fine-tune: the released RGB weights in the shapes of the luma network with half-resolution features.

    python scripts/fold_luma.py <released flownet.pkl> <out.pkl> [--recipe <recipe>]

The Encoder and the student blocks of a luma network see one plane instead of three per picture (`arch.luma_input`). Every filter over a BGR
triple becomes its sum over the triple: on gray pictures, where the three planes are equal, the network computes the same as before. Teacher block
and time predictor read colour in both networks and are copied. Convolutions that work on a coarser grid in the new network are computed from the
old ones (`scripts/expand_checkpoint.py`). The result has the released format (`train.py --init_weights`).
"""

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model.factory import build_flownet
from model.recipe import load_recipe
from model.trainer import read_weights
from scripts.expand_checkpoint import convert

CONFIGS = Path(__file__).resolve().parents[1] / 'configs'


def fold(weights, target):
    """`weights` (RGB network) in the shapes of `target` (state dict of the luma network). The colour planes come first: 3 in the
    Encoder, 3 + 3 in a block."""
    folded = {}
    for name, like in target.items():
        w = weights[name]
        if w.shape != like.shape:
            planes = {2: 3, 4: 6}.get(w.shape[1] - like.shape[1])
            if planes is None or w.dim() != 4:
                raise ValueError(f'{name}: {tuple(w.shape)} does not fold to {tuple(like.shape)}')
            pictures = w[:, :planes].unflatten(1, (-1, 3)).sum(2)
            w = torch.cat((pictures, w[:, planes:]), 1)
        folded[name] = w
    return folded


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument('source')
    p.add_argument('out')
    p.add_argument(
        '--recipe',
        default=CONFIGS / 'recipe_v4.25.lite.luma_input.bspline9.block4_luma_only.aux_weight1.toml',
    )
    args = p.parse_args()
    weights = read_weights(args.source)
    build_flownet(load_recipe(CONFIGS / 'recipe_v4.25.lite.toml')).load_state_dict(
        weights, strict=True
    )
    luma = build_flownet(load_recipe(CONFIGS / 'recipe_v4.25.lite.luma_input.toml'))
    net = build_flownet(load_recipe(args.recipe))
    folded, _ = convert(
        fold(weights, luma.state_dict()), {k: v.detach() for k, v in net.named_parameters()}
    )
    net.load_state_dict(folded, strict=True)
    torch.save({'module.' + k: v for k, v in net.state_dict().items()}, args.out)


if __name__ == '__main__':
    main()
