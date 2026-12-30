"""A LiteRT file (.tflite) of one level.

python tools/to_litert.py any all/3 rife-any-all-3.tflite                          for the GPU, frames of any size: resize_litert.py sets it
python tools/to_litert.py 1920x1080 720/3 rife-1920x1080-720-3.tflite              for the GPU, one size
python tools/to_litert.py 1024x576 720/3 rife-1024x576-720-3-cpu.tflite --cpu      for the processor, one size, built-in operators only

Inputs: the first and the second picture [1, H, W, 3], RGB, 0 to 1, and the time [1, 1, 1, 1]. Output: the new picture [1, H, W, 3].

The GPU delegate has one operator that reads a picture at computed places, the custom operator `Resampler`, which only it can run; the file for the
processor has GATHER_ND in its place. Weights are fp16. Without the last correction of the motion (`refine`): the delegate lacks two of its operators.

A file of any size has no table in its graph whose length depends on the size. What does are single numbers, the shapes of the maps. The same graph is
converted at three sizes; the numbers in which the files differ, and how they follow from width and height, are written behind the end of the file."""

import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'tools')]

from resize_litert import network_size, resized

import rife

WEIGHTS = ROOT / 'weights' / 'rife-4.25-lite-enhanced-20261223.safetensors'
SIZES = (604, 350), (1000, 730), (333, 901)  # that a file of any size is made from: no round ones, where numbers coincide


def nhwc(x):
    return x.permute(0, 2, 3, 1)


def nchw(x):
    return x.permute(0, 3, 1, 2)


def operator(name, compute, *inputs):
    """One operator in the file; `compute` only says what it does, for maps [1, H, W, C]"""
    from litert_torch.backend import composite

    op = composite.StableHLOCompositeBuilder(name=PREFIX + name)
    inputs = op.mark_inputs(*inputs)
    return op.mark_outputs(compute(*(inputs if len(inputs) > 1 and isinstance(inputs, list | tuple) else [inputs])))


PREFIX = 'litert_custom_op.'  # makes the converter write one operator of this name


def reduction(size, picture):
    """`rife.reduce` for the two frames of one size as matrix products: there is no operator for it. Each matrix is used once, for both frames side by side"""
    h, w = size[0], picture[1]
    rows, columns = (rife.reduce(torch.eye(n)[None, None], (m, n))[0, 0] for n, m in zip(size, picture, strict=True))

    def reduce(x, y):
        both = F.linear(torch.cat((x, y), 2), columns)
        both = F.linear(torch.cat((both[:, :, :h], both[:, :, h:]), 3).transpose(2, 3), rows).transpose(2, 3)
        return both[..., :w], both[..., w:]

    return reduce


def one_convolution(last):
    """ConvTranspose2d(4, stride 2, padding 1) and pixel_shuffle(2) as Conv2d(3) before DEPTH_TO_SPACE(4), whose channels are ordered row, column, map"""
    inputs = last.in_channels
    w = torch.zeros(13, 4, 4, inputs, 3, 3)
    for y in range(4):
        for x in range(4):
            i, p, j, q = y // 2, y % 2, x // 2, x % 2
            for a in range(3):
                for b in range(3):
                    u, v = i + 3 - 2 * a, j + 3 - 2 * b
                    if 0 <= u < 4 and 0 <= v < 4:
                        w[:, y, x, :, a, b] = last.weight[:, 2 * p + q :: 4, u, v].T
    conv = nn.Conv2d(inputs, 208, 3, 1, 1)
    conv.weight.data = w.permute(1, 2, 0, 3, 4, 5).reshape(208, inputs, 3, 3)
    bias = last.bias.view(13, 2, 2)[:, [0, 1, 0, 1]][:, :, [0, 1, 0, 1]]
    conv.bias.data = bias.permute(1, 2, 0).reshape(208)
    return conv


class Grid:
    """The places of all pixels of a map and its size, from a map of ones: running sums and their largest value"""

    def __init__(self, ones):
        sums = [operator(f'CUMSUM_{axis}', lambda x, axis=axis: x.cumsum(axis), nhwc(ones)) for axis in (2, 1)]
        self.column, self.row = (nchw(x) - 0.5 for x in sums)
        self.width, self.height = (nchw(operator('REDUCE_MAX', lambda x: x.amax((1, 2), keepdim=True), x)) for x in sums)


class Graph(nn.Module):
    """`RIFE.forward` with operators that the delegate takes. `reduce`: the luma of both frames -> the network's pictures"""

    def __init__(self, net, last, reduce, cpu):
        super().__init__()
        self.net, self.last, self.reduce, self.cpu = net, last, reduce, cpu
        self.lasts = nn.ModuleList(nn.Identity() if b.maps else one_convolution(b.last) for b in net.block)
        taps = torch.tensor([[[rife.PREFILTER]]] * 3) / sum(rife.PREFILTER)
        self.register_buffer('across', taps)
        self.register_buffer('down', taps.transpose(2, 3).contiguous())
        self.register_buffer('luma', torch.tensor(rife.LUMA).view(1, 3, 1, 1))

    def sample(self, x, column, row, grid, s=1):
        """`rife.sample` of a map x on the grid's 1 / s, at places on the grid. The operator has centres at 0, 1, ... and reads 0 outside"""
        limits = torch.cat((grid.width, grid.height), 1) / s - 1
        at = torch.minimum((torch.cat((column, row), 1) / s - 0.5).clamp(min=0), limits)
        compute = lambda x, at: nhwc(rife.sample(nchw(x), *(v[None] + 0.5 for v in at.unbind(3))))
        return nchw(compute(nhwc(x), nhwc(at)) if self.cpu else operator('Resampler', compute, nhwc(x), nhwc(at)))

    def block(self, k, x):
        block = self.net.block[k]
        entry = block.entry[0](x[:, :2]) + F.conv2d(x[:, 2:], block.maps.weight, stride=2) if block.maps else block.entry[0](x)
        x = F.leaky_relu(block.entry[1](F.leaky_relu(entry, 0.2)), 0.2)
        for layer in block.res:
            x = F.leaky_relu(layer(x) + x, 0.2)
        if block.maps:
            return block.last(x)

        def depth_to_space(x):
            n, h, w, _ = x.shape
            return x.view(n, h, w, 4, 4, 13).permute(0, 1, 3, 2, 4, 5).reshape(n, 4 * h, 4 * w, 13)

        return nchw(operator('DEPTH_TO_SPACE', depth_to_space, nhwc(self.lasts[k](x))))

    def motion(self, x, y, t, grid):
        """`RIFE.motion`: per block what it returns, its scale and the one of its grid"""
        column, row = grid.column, grid.row
        fx, fy = self.net.features(x), self.net.features(y)
        full = lambda x, s: self.sample(x, column, row, grid, s)
        read, flow, out = (x, y, full(fx, 2), full(fy, 2), t), None, []
        for k, s in enumerate(rife.SCALES[: self.last + 1]):
            z = torch.cat((*read, flow / s) if k else read, 1)
            if s > 1:  # bilinear: the four pixels in the middle
                z = F.avg_pool2d(z[:, :, s // 2 - 1 :, s // 2 - 1 :], 2, s)
            out.append((self.block(k, z), s, max(s, 4)))
            if k < self.last:
                made = full(out[-1][0], s)
                flow = made[:, :4] * s + (flow if k else 0)
                (cx, rx), (cy, ry) = ((column + flow[:, i : i + 1], row + flow[:, i + 1 : i + 2]) for i in (0, 2))
                moved = (self.sample(*v) for v in ((x, cx, rx, grid), (y, cy, ry, grid), (fx, cx, rx, grid, 2), (fy, cy, ry, grid, 2)))
                read = (*moved, t, made[:, 4:])
        return out

    def output(self, x, column, row, grid, around):
        """`rife.spline` and `rife.sample_spline`; `around` has 4 more places on each side, where the edge goes on"""
        x = self.sample(x, around.column - 4, around.row - 4, grid)
        x = F.conv2d(F.conv2d(x, self.across, groups=3), self.down, groups=3)
        columns, rows = (rife.pairs(torch.minimum((p - 0.5).clamp(min=0), n - 1)) for p, n in ((column, grid.width), (row, grid.height)))
        return sum(v * w * self.sample(x, c, r, grid) for v, r in rows for w, c in columns).clamp(0, 1)

    def forward(self, first, second, t):
        first, second = nchw(first), nchw(second)
        x, y = (F.conv2d(v, self.luma) for v in (first, second))
        ones = (x + 9).clamp(max=1)
        frame, around = Grid(ones), Grid(F.pad(ones - 1, (4, 4, 4, 4)) + 1)
        x, y = self.reduce(x, y)
        ones = (x + 9).clamp(max=1)
        grid = Grid(ones)
        across, down = grid.width / frame.width, grid.height / frame.height
        maps = []
        for made, s, g in self.motion(x, y, ones * t, grid):
            maps.append((self.sample(made[:, :5], frame.column * across, frame.row * down, grid, g), s))
        flow = sum(m[:, :4] * s for m, s in maps) / torch.cat((across, down) * 2, 1)
        weight = maps[-1][0][:, 4:5].sigmoid()
        places = ((frame.column + flow[:, i : i + 1], frame.row + flow[:, i + 1 : i + 2]) for i in (0, 2))
        a, b = (self.output(v, *at, frame, around) for v, at in zip((first, second), places, strict=True))
        return nhwc(a * weight + b * (1 - weight))


def with_builtin_operators(path):
    """Replaces the operators that only have a name so far, and lengths of slices that reach the end by -1"""
    from ai_edge_litert import schema_py_generated as schema
    from ai_edge_litert.tools import flatbuffer_utils

    model = flatbuffer_utils.read_model(str(path))
    graph, kinds, options = model.subgraphs[0], schema.BuiltinOperator, schema.BuiltinOptions
    tensors = graph.tensors
    shape = lambda i: list(tensors[i].shape)

    def constant(values):
        buffer, tensor = schema.BufferT(), schema.TensorT()
        buffer.data = np.frombuffer(np.asarray(values, np.int32).tobytes(), np.uint8)
        model.buffers.append(buffer)
        tensor.shape, tensor.type = np.array(np.shape(values), np.int32), schema.TensorType.INT32
        tensor.buffer, tensor.name = len(model.buffers) - 1, f'constant_{len(tensors)}'.encode()
        tensors.append(tensor)
        return len(tensors) - 1

    codes = {}

    def replace(op, kind, values=None, **fields):
        if kind not in codes:
            code = schema.OperatorCodeT()
            code.builtinCode, code.deprecatedBuiltinCode, code.version = getattr(kinds, kind), min(getattr(kinds, kind), 127), 1
            model.operatorCodes.append(code)
            codes[kind] = len(model.operatorCodes) - 1
        name = {'REDUCE_MAX': 'Reducer'}.get(kind, kind.title().replace('_', '')) + 'Options'
        op.opcodeIndex, op.customOptions = codes[kind], None
        op.builtinOptionsType, op.builtinOptions = getattr(options, name), getattr(schema, name + 'T')()
        for k, v in fields.items():
            setattr(op.builtinOptions, k, v)
        op.inputs = np.array([op.inputs[0], *([] if values is None else [constant(values)])], np.int32)

    for op in graph.operators:
        code = model.operatorCodes[op.opcodeIndex]
        name = (code.customCode or b'').decode().removeprefix(PREFIX)
        if name.startswith('CUMSUM_'):
            replace(op, 'CUMSUM', int(name[-1]))
        elif name == 'REDUCE_MAX':
            replace(op, name, [1, 2], keepDims=True)
        elif name == 'DEPTH_TO_SPACE':
            replace(op, name, blockSize=4)
        elif name == 'Resampler':
            code.customCode = b'Resampler'
        elif code.builtinCode == kinds.SLICE:
            begin, size = (model.buffers[tensors[i].buffer].data.view(np.int32) for i in op.inputs[1:])
            ends = zip(begin, size, shape(op.inputs[0]), strict=True)
            op.inputs = np.array([*op.inputs[:2], constant([-1 if b + n == whole else n for b, n, whole in ends])], np.int32)
        elif code.builtinCode == kinds.RESHAPE:  # of maps with one channel
            old, new = shape(op.inputs[0]), shape(op.outputs[0])
            for order in ([0, 3, 1, 2], [0, 2, 3, 1]):
                if len(old) == 4 and 1 in (old[1], old[3]) and new == [old[i] for i in order]:
                    replace(op, 'TRANSPOSE', order)
                    break
    flatbuffer_utils.write_model(model, str(path))


def convert_one(net, size, level, path, cpu=False):
    import litert_torch
    from litert_quantizer import quantizer
    from litert_quantizer.algorithm_manager import AlgorithmName
    from litert_quantizer.qtyping import TFLOperationName

    w, h = size
    picture = net.picture_size(h, w, level)
    larger = picture[0] >= h and picture[1] >= w
    reduce = (lambda x, y: (rife.resize(x, picture), rife.resize(y, picture))) if larger else reduction((h, w), picture)
    inputs = torch.rand(1, h, w, 3), torch.rand(1, h, w, 3), torch.full((1, 1, 1, 1), 0.5)
    litert_torch.convert(Graph(net, int(level.split('/')[1]), reduce, cpu).eval().requires_grad_(False), inputs).export(str(path))
    with_builtin_operators(path)
    half = quantizer.Quantizer(str(path))
    half.add_weight_only_config('.*', TFLOperationName.ALL_SUPPORTED, 16, algorithm_key=AlgorithmName.FLOAT_CASTING)
    half.quantize().export_model(str(path), overwrite=True)


def convert_any(net, level, path):
    assert level.startswith('all/'), 'to make the picture smaller takes tables'
    """The file at 1024 x 576, then rows of four numbers: where, of which size, by how many bits it is shifted, what is added; then how many rows"""
    files = []
    with tempfile.TemporaryDirectory() as folder:
        for size in SIZES:
            convert_one(net, size, level, Path(folder) / 'one.tflite')
            files.append((Path(folder) / 'one.tflite').read_bytes())
    numbers = np.stack([np.frombuffer(f, '<i4') for f in files])
    sizes = np.array([(w, h, network_size(w), network_size(h)) for w, h in SIZES])
    rows = []
    for i in np.flatnonzero((numbers != numbers[0]).any(0)):
        rest = numbers[:, i, None, None] - (sizes[:, :, None] >> np.arange(8))
        fits = np.argwhere((rest == rest[0]).all(0))
        of, shift = min(fits, key=lambda f: abs(rest[0, f[0], f[1]]))
        rows.append((4 * i, of, shift, rest[0, of, shift]))
    data = files[0] + np.array([*np.ravel(rows), len(rows)], '<i4').tobytes()
    for file, size in zip(files, SIZES, strict=True):
        assert resized(data, *size)[: len(file)] == file
    Path(path).write_bytes(resized(data, 1024, 576))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('size', help='of the frames: 1920x1080, or any')
    ap.add_argument('level', help='lines/block')
    ap.add_argument('out', type=Path)
    ap.add_argument('--cpu', action='store_true')
    a = ap.parse_args()
    net = rife.RIFE.load(WEIGHTS)
    if a.size == 'any':
        convert_any(net, a.level, a.out)
    else:
        convert_one(net, tuple(map(int, a.size.split('x'))), a.level, a.out, a.cpu)


if __name__ == '__main__':
    main()
