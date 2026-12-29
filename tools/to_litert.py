"""A LiteRT file (.tflite) for one size of frames and one level.

python tools/to_litert.py 1920x1080 720/3 rife-1920x1080-720-3.tflite                 for the GPU
python tools/to_litert.py 1920x1080 720/3 rife-1920x1080-720-3-cpu.tflite --cpu       built-in operators only

Inputs: the first and the second picture [1, H, W, 3], RGB, 0 to 1, and the time [1, 1, 1, 1]. Output: the new picture [1, H, W, 3].

The GPU delegate has one operator that reads a picture at computed places: the custom operator `Resampler`. The file for the GPU uses it, and only
the delegate can run it. The file for the CPU has GATHER_ND in its place, which the delegate does not take. Weights are fp16 in both. Without the last
correction of the motion (`refine`): the delegate lacks two of its operators."""

import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import rife

WEIGHTS = ROOT / 'weights' / 'rife-4.25.lite-exits.safetensors'


def resampler(x, column, row):
    """`rife.sample` as the delegate's operator: places in pixels whose centres are at 0, 1, ...; it reads 0 outside, so they are kept inside."""
    from litert_torch.backend import composite

    places = [(p - 0.5).clamp(0, n - 1) for p, n in ((column, x.shape[3]), (row, x.shape[2]))]
    op = composite.StableHLOCompositeBuilder(name='litert_custom_op.Resampler')
    x, warp = op.mark_inputs(x.permute(0, 2, 3, 1), torch.cat(places, 1).permute(0, 2, 3, 1))
    out = SAMPLE(x.permute(0, 3, 1, 2), *(p[None] + 0.5 for p in warp.unbind(3))).permute(0, 2, 3, 1)  # not in the file
    return op.mark_outputs(out).permute(0, 3, 1, 2)


SAMPLE, REDUCE = rife.sample, rife.reduce


def reduction(size, picture):
    """`rife.reduce` for frames of one size as two matrix products: there is no operator for it"""
    eye = lambda n: torch.eye(n)[None, None]
    rows, columns = (REDUCE(eye(n), (m, n))[0, 0] for n, m in zip(size, picture, strict=True))
    return lambda x, _: rows @ (columns @ x.transpose(2, 3)).transpose(2, 3)


def spline(x):
    """`rife.spline` with the edges as slices, for which there is an operator"""
    taps = torch.tensor([[[rife.PREFILTER]]] * 3) / sum(rife.PREFILTER)
    for _ in range(2):
        x = torch.cat((*[x[..., :1]] * 4, x, *[x[..., -1:]] * 4), 3)
        x = F.conv2d(x, taps, groups=3).transpose(2, 3)
    return x


class Fixed(torch.nn.Module):
    def __init__(self, net, level):
        super().__init__()
        self.net, self.level = net, level

    def forward(self, first, second, t):
        first, second = (v.permute(0, 3, 1, 2) for v in (first, second))
        return self.net(first, second, t, self.level, refine=False).permute(0, 2, 3, 1)


def convert(net, h, w, level, path, cpu=False):
    import litert_torch
    from ai_edge_litert.tools import flatbuffer_utils
    from litert_quantizer import quantizer
    from litert_quantizer.algorithm_manager import AlgorithmName
    from litert_quantizer.qtyping import TFLOperationName

    rife.reduce, rife.spline = reduction((h, w), net.picture_size(h, w, level)), spline
    rife.sample = SAMPLE if cpu else resampler
    inputs = torch.rand(1, h, w, 3), torch.rand(1, h, w, 3), torch.full((1, 1, 1, 1), 0.5)
    litert_torch.convert(Fixed(net, level).eval(), inputs).export(str(path))
    model = flatbuffer_utils.read_model(str(path))
    flatbuffer_utils.rename_custom_ops(model, {'litert_custom_op.Resampler': 'Resampler'})
    flatbuffer_utils.write_model(model, str(path))
    half = quantizer.Quantizer(str(path))
    half.add_weight_only_config('.*', TFLOperationName.ALL_SUPPORTED, 16, algorithm_key=AlgorithmName.FLOAT_CASTING)
    half.quantize().export_model(str(path), overwrite=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('size', help='of the frames: 1920x1080')
    ap.add_argument('level', help='lines/block')
    ap.add_argument('out', type=Path)
    ap.add_argument('--cpu', action='store_true')
    a = ap.parse_args()
    w, h = map(int, a.size.split('x'))
    convert(rife.RIFE.load(WEIGHTS), h, w, a.level, a.out, a.cpu)


if __name__ == '__main__':
    main()
