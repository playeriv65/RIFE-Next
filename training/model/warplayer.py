import math

import torch
import torch.nn.functional as F

_GRIDS = {}


def warp(tenInput, tenFlow, mode='bilinear'):
    """Backward-warp `tenInput` by `tenFlow` (pixels) with bilinear sampling and border padding. `mode='bicubic'` is
    `grid_sample`'s a = -0.75 cubic, the counterpart of the ONNX graphs with `output_kernel='bicubic'`."""
    key = (str(tenFlow.device), tenFlow.shape[2], tenFlow.shape[3])
    if key not in _GRIDS:
        h, w = tenFlow.shape[2], tenFlow.shape[3]
        tenHorizontal = torch.linspace(-1.0, 1.0, w).view(1, 1, 1, w).expand(1, -1, h, -1)
        tenVertical = torch.linspace(-1.0, 1.0, h).view(1, 1, h, 1).expand(1, -1, -1, w)
        _GRIDS[key] = torch.cat([tenHorizontal, tenVertical], 1).to(tenFlow.device)

    tenFlow = torch.cat(
        [
            tenFlow[:, 0:1, :, :] / ((tenInput.shape[3] - 1.0) / 2.0),
            tenFlow[:, 1:2, :, :] / ((tenInput.shape[2] - 1.0) / 2.0),
        ],
        1,
    )
    g = (_GRIDS[key] + tenFlow).permute(0, 2, 3, 1)
    return torch.nn.functional.grid_sample(
        input=tenInput, grid=g, mode=mode, padding_mode='border', align_corners=True
    )


def warp_half_resolution(features, flow):
    """`warp` of maps [B, C, H / 2, W / 2] by a full-resolution flow (full-resolution pixels), sampled at full resolution: the bilinear value of the
    small map at the place of every full-resolution pixel. Zero flow gives the bilinear enlargement."""
    h, w = flow.shape[2:]
    rows = torch.arange(h, device=flow.device, dtype=flow.dtype).view(1, h, 1)
    cols = torch.arange(w, device=flow.device, dtype=flow.dtype).view(1, 1, w)
    x = (cols + 0.5 + flow[:, 0]) * 2 / w - 1
    y = (rows + 0.5 + flow[:, 1]) * 2 / h - 1
    return F.grid_sample(
        features,
        torch.stack((x, y), 3),
        mode='bilinear',
        padding_mode='border',
        align_corners=False,
    )


def catmull_rom_weights(t):
    """Weights of the pixels at -1, 0, 1, 2 for a fraction t in [0, 1), and their derivatives in t."""
    u = 1 - t
    w0, w1, w3 = -0.5 * t * u * u, 1 + t * t * (1.5 * t - 2.5), -0.5 * t * t * u
    d0, d1, d3 = -0.5 * u * (1 - 3 * t), t * (4.5 * t - 5), -0.5 * t * (2 - 3 * t)
    return (w0, w1, 1 - w0 - w1 - w3, w3), (d0, d1, -d0 - d1 - d3, d3)


def bspline_weights(t):
    """`catmull_rom_weights` of the cubic B-spline."""
    u = 1 - t
    w0, w1, w3 = u * u * u / 6, 2 / 3 + t * t * (0.5 * t - 1), t * t * t / 6
    d0, d1, d3 = -0.5 * u * u, t * (1.5 * t - 2), 0.5 * t * t
    return (w0, w1, 1 - w0 - w1 - w3, w3), (d0, d1, -d0 - d1 - d3, d3)


def _cubic_sample(image, flow, weights):
    """The sampled frames [B, C, H, W] and their derivatives in the x and y flow, for the 4-tap kernel `weights`. Compiled
    (one compiled function per kernel) because the 16 pixels of every sample would otherwise each be written out as a
    separate map."""
    b, c, h, w = image.shape
    rows = torch.arange(h, device=flow.device, dtype=flow.dtype).view(1, h, 1)
    cols = torch.arange(w, device=flow.device, dtype=flow.dtype).view(1, 1, w)
    x, y = cols + flow[:, 0], rows + flow[:, 1]
    inside_x = ((x >= 0) & (x <= w - 1))[:, None]
    inside_y = ((y >= 0) & (y <= h - 1))[:, None]
    x, y = x.clamp(0, w - 1), y.clamp(0, h - 1)
    x0, y0 = x.floor(), y.floor()
    wx, dx = weights((x - x0)[:, None])
    wy, dy = weights((y - y0)[:, None])
    x0, y0 = x0.long(), y0.long()
    pixels = image.flatten(2)
    out = slope_x = slope_y = 0
    for j in range(4):
        row = (y0 + j - 1).clamp(0, h - 1) * w
        line = line_dx = 0
        for i in range(4):
            index = (row + (x0 + i - 1).clamp(0, w - 1)).view(b, 1, -1).expand(b, c, -1)
            pixel = pixels.gather(2, index).view(b, c, h, w)
            line = line + pixel * wx[i]
            line_dx = line_dx + pixel * dx[i]
        out = out + line * wy[j]
        slope_x = slope_x + line_dx * wy[j]
        slope_y = slope_y + line * dy[j]
    kept = (out >= 0) & (out <= 1)
    return out.clamp(0, 1), slope_x * (kept & inside_x), slope_y * (kept & inside_y)


@torch.compile
def _catmull_rom_sample(image, flow):
    return _cubic_sample(image, flow, catmull_rom_weights)


@torch.compile
def _bspline_sample(coefficients, flow):
    return _cubic_sample(coefficients, flow, bspline_weights)


class _CubicWarp(torch.autograd.Function):
    """Keeps only the flow derivatives of `sample` for the backward pass: with `blurred` the mean of them and of those of the
    blurred frame."""

    @staticmethod
    def forward(ctx, image, flow, sample, blurred):
        if ctx.needs_input_grad[0]:
            raise ValueError('the cubic warps have no gradient for the image')
        out, *slopes = sample(image, flow)
        if ctx.needs_input_grad[1]:
            if blurred is not None:
                _, *wide = _catmull_rom_sample(blurred, flow)
                slopes = [(a + b) / 2 for a, b in zip(slopes, wide)]
            ctx.save_for_backward(*slopes)
        return out

    @staticmethod
    def backward(ctx, grad):
        slope_x, slope_y = ctx.saved_tensors
        flow_grad = torch.stack(((grad * slope_x).sum(1), (grad * slope_y).sum(1)), 1)
        return None, flow_grad, None, None


def warp_catmull_rom(image, flow, blurred=None):
    """Backward-warp frames in [0, 1] by `flow` (pixels) with Catmull-Rom sampling and border padding. The result is
    clipped to [0, 1], as in the fused inference kernel. `grid_sample` only offers the a = -0.75 cubic. Differentiable
    in the flow only; `blurred` (the frame after `gaussian_blur`) widens that gradient and leaves the result alone."""
    return _CubicWarp.apply(image, flow, _catmull_rom_sample, blurred)


# Interpolating with the cubic B-spline takes the frame's B-spline coefficients: the frame filtered along each axis with the
# inverse of the sampled kernel [1, 4, 1] / 6, which is proportional to (sqrt(3) - 2) ** |k|. Cut to 9 taps of unit sum.
BSPLINE9_TAPS = [(3**0.5 - 2) ** abs(k) for k in range(-4, 5)]
BSPLINE9_TAPS = [tap / sum(BSPLINE9_TAPS) for tap in BSPLINE9_TAPS]


def _filter_rows_and_columns(image, taps):
    """Frames [B, C, H, W] filtered along both axes, replicated borders. A sum instead of a convolution, which would run in TF32
    where the hardware has it."""
    h, w = image.shape[-2:]
    r = len(taps) // 2
    x = F.pad(image, (r, r, 0, 0), mode='replicate')
    x = sum(tap * x[..., k : k + w] for k, tap in enumerate(taps))
    x = F.pad(x, (0, 0, r, r), mode='replicate')
    return sum(tap * x[..., k : k + h, :] for k, tap in enumerate(taps))


@torch.compile
def bspline9_coefficients(image):
    """Coefficients of frames [B, C, H, W] for `warp_bspline`."""
    return _filter_rows_and_columns(image, BSPLINE9_TAPS)


@torch.compile
def gaussian_blur(image, sigma):
    """Frames blurred with a Gaussian of `sigma` pixels, cut at 3 sigma."""
    r = math.ceil(3 * sigma)
    taps = [math.exp(-(k * k) / (2 * sigma * sigma)) for k in range(-r, r + 1)]
    return _filter_rows_and_columns(image, [tap / sum(taps) for tap in taps])


def warp_bspline(coefficients, flow, blurred=None):
    """`warp_catmull_rom` with cubic B-spline interpolation of the frames that `coefficients` were computed from. Only the
    sampled result is clipped to [0, 1]; the coefficients exceed that range."""
    return _CubicWarp.apply(coefficients, flow, _bspline_sample, blurred)
