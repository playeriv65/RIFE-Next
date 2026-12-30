"""The `flownet.pkl` of a training run -> weights of rife.py, in fp32.

python tools/from_training.py flownet.pkl weights/rife-4.25-lite-enhanced-20261223.safetensors

The parts that only training uses (teacher, time predictor) stay behind, and the factor `beta` of the ResConvs is multiplied into filter and
bias. Names are those of the model file of rife.cpp."""

import re
import sys

import torch
from safetensors.torch import save_file


def convert(state):
    state = {k.removeprefix('module.'): v for k, v in state.items()}
    out = {}
    for key, v in state.items():
        part, layer, kind = re.fullmatch(r'(encode|block\d|teacher|caltime)\.(.+)\.(weight|bias|beta)', key).groups()
        if part in ('teacher', 'caltime') or kind == 'beta':
            continue
        if part == 'encode':
            name = 'encoder.' + layer.removeprefix('cnn')
        elif m := re.fullmatch(r'conv0\.(\d)\.(0|images)', layer):
            name = f'block.{part[5:]}.entry.{m[1]}'
        elif layer == 'conv0.0.maps':
            name = f'block.{part[5:]}.maps'
        elif m := re.fullmatch(r'convblock\.(\d)\.conv', layer):
            name = f'block.{part[5:]}.res.{m[1]}'
            beta = state[f'{part}.convblock.{m[1]}.beta'].flatten()
            v = v * (beta.view(-1, 1, 1, 1) if kind == 'weight' else beta)
        elif layer == 'lastconv.0':
            name = f'block.{part[5:]}.last'
        else:
            raise ValueError(f'unknown layer {key}')
        out[f'{name}.{kind}'] = v.contiguous()
    return out


if __name__ == '__main__':
    source, target = sys.argv[1:]
    save_file(convert(torch.load(source, map_location='cpu', weights_only=True)), target, {'license': 'MIT'})
