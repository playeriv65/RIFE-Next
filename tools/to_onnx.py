"""An ONNX file (opset 18) for one level.

python tools/to_onnx.py 720/4 rife-720-4.onnx                          frames of any size
python tools/to_onnx.py 720/4 rife-1920x1080-720-4.onnx --size 1920x1080   of one size

Inputs: `first` and `second`, the two pictures [1, 3, H, W], RGB, 0 to 1, and `t`, the time [1]. Output: `middle`, the new picture."""

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rife import RIFE

WEIGHTS = ROOT / 'weights' / 'rife-4.25-lite-enhanced-20261223.safetensors'


class OneLevel(torch.nn.Module):
    def __init__(self, net, level):
        super().__init__()
        self.net, self.level = net, level

    def forward(self, first, second, t):
        return self.net(first, second, t, self.level)


def convert(net, level, path, size=None):
    h, w = size or (384, 640)
    frame = {2: torch.export.Dim('height', min=64), 3: torch.export.Dim('width', min=64)}
    made = torch.onnx.export(
        OneLevel(net, level).eval(),
        (torch.rand(1, 3, h, w), torch.rand(1, 3, h, w), torch.tensor([0.5])),
        input_names=['first', 'second', 't'],
        output_names=['middle'],
        opset_version=18,
        dynamo=True,
        dynamic_shapes=None if size else {'first': frame, 'second': frame, 't': None},
    )
    for node in made.model.graph.all_nodes():
        node.metadata_props.clear()  # stack traces of this computer
    made.save(str(path))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('level', help='lines/block')
    ap.add_argument('out', type=Path)
    ap.add_argument('--size', help='of the frames: 1920x1080; default: any')
    a = ap.parse_args()
    size = tuple(map(int, a.size.split('x')))[::-1] if a.size else None
    convert(RIFE.load(WEIGHTS), a.level, a.out, size)


if __name__ == '__main__':
    main()
