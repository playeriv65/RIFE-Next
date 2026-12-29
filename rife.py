"""RIFE 4.25 lite, fine-tuned, in one file: PyTorch alone is enough to run it.

    net = RIFE.load('weights/rife-4.25.lite-exits.safetensors')
    middle = net(first, second, t=0.5, level='720/4')        # RGB, [1, 3, H, W], 0 to 1

The network finds the motion from both pictures to the wanted moment and a blend weight; the result is sampled from the two pictures at their
full size. Graph after Practical-RIFE 4.25, https://github.com/hzwer/Practical-RIFE, MIT License, Copyright (c) 2021 hzwer; see LICENSE."""

import torch
import torch.nn.functional as F
from torch import nn

LEVELS = ('360/3', '480/3', '720/3', '720/4', '1080/3', '1080/4', 'all/4')  # most lines that the network sees / last block that runs
LUMA = (0.2126, 0.7152, 0.0722)
SCALES = (32, 16, 8, 4, 1)  # a block works on a grid of 1 / scale
WIDTHS = (192, 128, 96, 64, 24)
MULTIPLE = 4 * max(SCALES)  # width and height of the network's picture
PREFILTER = [(3**0.5 - 2) ** abs(k) for k in range(-4, 5)]


def sample(x, column, row):
    """x [1, C, h, w] at the places [1, 1, H, W], in its pixels, whose centres are at 0.5, 1.5, ...; outside of x its edge goes on."""
    grid = torch.cat((2 * column / x.shape[3] - 1, 2 * row / x.shape[2] - 1), 1).permute(0, 2, 3, 1)
    return F.grid_sample(x, grid, 'bilinear', 'border', align_corners=False)


def places(flow):
    """Columns and rows of all pixels, moved by a flow [1, 2, H, W]"""
    h, w = flow.shape[2:]
    rows, columns = (torch.arange(n, dtype=flow.dtype, device=flow.device) + 0.5 for n in (h, w))
    return columns.view(1, 1, 1, w) + flow[:, :1], rows.view(1, 1, h, 1) + flow[:, 1:2]


def resize(x, size):
    return F.interpolate(x, size=size, mode='bilinear', align_corners=False)


def reduce(x, size):
    """The network's picture of a frame: averages where it is smaller"""
    return F.interpolate(x, size=size, mode='bilinear', align_corners=False, antialias=True)


def spline(x):
    """What a cubic B-spline has to be put on so that it passes through the pixels of x"""
    taps = x.new_tensor(PREFILTER) / sum(PREFILTER)
    c = x.shape[1]
    x = F.conv2d(F.pad(x, (4, 4, 0, 0), mode='replicate'), taps.view(1, 1, 1, 9).expand(c, 1, 1, 9), groups=c)
    return F.conv2d(F.pad(x, (0, 0, 4, 4), mode='replicate'), taps.view(1, 1, 9, 1).expand(c, 1, 9, 1), groups=c)


def sample_spline(x, column, row):
    """The B-spline on x: 4 x 4 pixels, read as four bilinear samples"""

    def pairs(p, n):
        p = p.clamp(0.5, n - 0.5) - 0.5
        i = p.floor()
        f = p - i
        g = 1 - f
        far = f * f * f / 6 + 2 / 3 - g * g + g * g * g / 2  # weight of the pixels i + 1 and i + 2
        near = 1 - far
        return (near, i - 0.5 + (2 / 3 - f * f + f * f * f / 2) / near), (far, i + 1.5 + f * f * f / 6 / far)

    columns, rows = pairs(column, x.shape[3]), pairs(row, x.shape[2])
    return sum(v * w * sample(x, c, r) for v, r in rows for w, c in columns).clamp(0, 1)


class Block(nn.Module):
    """Refines flow (4 channels), blend weight (1) and what it hands to the next block (8)"""

    def __init__(self, k):
        super().__init__()
        self.scale, c, inputs = SCALES[k], WIDTHS[k], 24 if k else 11
        # At full resolution only the two pictures are read in full, all other maps at every second pixel
        self.maps = nn.Conv2d(inputs - 2, c // 2, 1, bias=False) if self.scale == 1 else None
        self.entry = nn.ModuleList((nn.Conv2d(2 if self.maps else inputs, c // 2, 3, 2, 1), nn.Conv2d(c // 2, c, 3, 2, 1)))
        self.res = nn.ModuleList(nn.Conv2d(c, c, 3, 1, 1) for _ in range(8))
        self.last = nn.Conv2d(c, 13, 3, 1, 1) if self.maps else nn.ConvTranspose2d(c, 52, 4, 2, 1)

    def forward(self, x):
        if self.maps:
            x = self.entry[0](x[:, :2]) + self.maps(x[:, 2:, ::2, ::2])
        else:
            x = self.entry[0](x)
        x = F.leaky_relu(self.entry[1](F.leaky_relu(x, 0.2)), 0.2)
        for layer in self.res:
            x = F.leaky_relu(layer(x) + x, 0.2)
        return self.last(x) if self.maps else F.pixel_shuffle(self.last(x), 2)


class RIFE(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.ModuleList(nn.Conv2d(a, b, 3, s, 1) for a, b, s in ((1, 16, 2), (16, 16, 1), (16, 16, 1), (16, 4, 1)))
        self.block = nn.ModuleList(Block(k) for k in range(5))

    @classmethod
    def load(cls, path, device='cpu'):
        from safetensors.torch import load_file

        net = cls()
        net.load_state_dict(load_file(path))
        return net.eval().requires_grad_(False).to(device)

    @staticmethod
    def picture_size(h, w, level):
        """(height, width) of the network's picture for frames of h x w"""
        lines, side = level.split('/')[0], torch.sym_min(h, w)
        most = side if lines == 'all' else torch.sym_min(int(lines), side)
        return tuple(((2 * n * most + side) // (2 * side) + MULTIPLE - 1) // MULTIPLE * MULTIPLE for n in (h, w))

    def features(self, x):
        for layer in self.encoder[:3]:
            x = F.leaky_relu(layer(x), 0.2)
        return self.encoder[3](x)

    def motion(self, x, y, t, last):
        """x, y: the network's pictures, luma. What the blocks 0 to `last` return, each on its own grid"""
        size = x.shape[2:]
        t = x * 0 + t  # a map
        fx, fy = self.features(x), self.features(y)
        read, flow, out = (x, y, resize(fx, size), resize(fy, size), t), None, []
        for block in self.block[: last + 1]:
            s = block.scale
            grid = [n // s for n in size]
            z = resize(torch.cat(read, 1), grid)
            if flow is not None:
                z = torch.cat((z, resize(flow, grid) / s), 1)
            out.append(block(z))
            if len(out) <= last:
                made = resize(out[-1], size)
                flow = made[:, :4] * s + (0 if flow is None else flow)
                (cx, rx), (cy, ry) = places(flow[:, :2]), places(flow[:, 2:])
                moved = sample(x, cx, rx), sample(y, cy, ry), sample(fx, cx / 2, rx / 2), sample(fy, cy / 2, ry / 2)
                read = (*moved, t, made[:, 4:])
        return out

    def forward(self, first, second, t=0.5, level='720/4'):
        """The picture at the time t between `first` (0) and `second` (1): RGB, [1, 3, H, W], 0 to 1"""
        h, w = size = first.shape[2:]
        nh, nw = picture = self.picture_size(h, w, level)
        last = int(level.split('/')[1])
        luma = first.new_tensor(LUMA).view(1, 3, 1, 1)
        x, y = (reduce((v * luma).sum(1, keepdim=True), picture) for v in (first, second))
        made = self.motion(x, y, t, last)
        flow = sum(resize(m[:, :4], size) * block.scale for m, block in zip(made, self.block, strict=False))
        flow = flow * flow.new_tensor((w / nw, h / nh) * 2).view(1, 4, 1, 1)
        weight = resize(made[-1][:, 4:5], size).sigmoid()
        a, b = (sample_spline(spline(v), *places(f)) for v, f in ((first, flow[:, :2]), (second, flow[:, 2:])))
        return a * weight + b * (1 - weight)
