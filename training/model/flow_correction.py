"""Photometric correction of the two flows of an output frame, without parameters.

Both frames are sampled at the network's flows: a(x) = I0(x + F0), b(x) = I1(x + F1), luma. Moving the output pixel's content by u changes the flows by
2 t u and -2 (1 - t) u and must make a and b equal; only this difference can be seen in the two frames. One Gauss-Newton step per level on the
mean-free squared difference in 8 x 8 windows, one u per 4 x 4 cell, interpolated bilinearly; the levels are the frame averaged to 1/4, 1/2 and full
resolution, each starting from the flows corrected before it. The luma planes are the output frame's, not the network's picture.

The same arithmetic as `grid` mode of `$RIFE_RUN_ROOT/flow_refine_20261222/refine.py` (the study that chose the settings), for batches."""

import torch
import torch.nn.functional as F

LEVELS = (
    (4, 3.0),
    (2, 1.5),
    (1, 1.5),
)  # reduction of the frame, longest step in full-resolution pixels
WINDOW, CELL = 8, 4
DAMPING = 4.0  # added to the mean squared gradient, (0..255 per pixel)^2


def _sample(image, flow):
    """`image` [B, 1, H, W] at x + flow, bilinear, border replicated."""
    h, w = flow.shape[-2:]
    y = torch.arange(h, device=flow.device, dtype=flow.dtype).view(1, h, 1) + flow[:, 1]
    x = torch.arange(w, device=flow.device, dtype=flow.dtype).view(1, 1, w) + flow[:, 0]
    grid = torch.stack((2 * x / (w - 1) - 1, 2 * y / (h - 1) - 1), 3)
    return F.grid_sample(image, grid, mode='bilinear', padding_mode='border', align_corners=True)


def _gradient(x):
    p = F.pad(x, (1, 1, 1, 1), mode='replicate')
    return (p[..., 1:-1, 2:] - p[..., 1:-1, :-2]) / 2, (p[..., 2:, 1:-1] - p[..., :-2, 1:-1]) / 2


def _reduced(x, k):
    if k == 1:
        return x
    h, w = x.shape[-2:]
    return F.avg_pool2d(F.pad(x, (0, -w % k, 0, -h % k), mode='replicate'), k)


def _step(a, b, limit, t):
    """u [B, 2, H, W] in pixels of `a` and `b` [B, 1, H, W], the frames sampled at the present flows."""
    h, w = a.shape[-2:]
    a, b = (F.pad(x, (0, -w % CELL, 0, -h % CELL), mode='replicate') for x in (a, b))
    pad = (WINDOW - CELL) // 2

    def mean(x):
        return F.avg_pool2d(F.pad(x, (pad,) * 4, mode='replicate'), WINDOW, CELL)

    (ax, ay), (bx, by) = _gradient(a), _gradient(b)
    wa, wb = 2 * t, 2 * (1 - t)
    gx, gy, r = wa * ax + wb * bx, wa * ay + wb * by, a - b
    mx, my, mr = mean(gx), mean(gy), mean(r)
    gxx = mean(gx * gx) - mx * mx + DAMPING
    gyy = mean(gy * gy) - my * my + DAMPING
    gxy = mean(gx * gy) - mx * my
    ex, ey = mean(gx * r) - mx * mr, mean(gy * r) - my * mr
    det = gxx * gyy - gxy * gxy
    u = torch.cat((-(gyy * ex - gxy * ey) / det, -(gxx * ey - gxy * ex) / det), 1)
    u = u * (limit / u.norm(dim=1, keepdim=True).clamp_min(1e-6)).clamp_max(1)
    return F.interpolate(u, scale_factor=CELL, mode='bilinear', align_corners=False)[..., :h, :w]


def _inside(flow):
    """1 where both samples lie inside the frame."""
    h, w = flow.shape[-2:]
    x = torch.arange(w, device=flow.device).view(1, 1, 1, w) + flow[:, 0::2]
    y = torch.arange(h, device=flow.device).view(1, 1, h, 1) + flow[:, 1::2]
    return ((x >= 0) & (x <= w - 1) & (y >= 0) & (y <= h - 1)).all(1, keepdim=True)


class FlowCorrection:
    """Correction for one pair of frames: `y0`, `y1` [B, 1, H, W] are their luma planes in [0, 1]."""

    def __init__(self, y0, y1):
        self.planes = [(_reduced(y0 * 255, k), _reduced(y1 * 255, k)) for k, _ in LEVELS]

    @torch.no_grad()
    def shift(self, flow, t):
        """What the correction adds to `flow` [B, 4, H, W] (pixels) for the output at time `t`, a number or [B, 1, 1, 1]."""
        h, w = flow.shape[-2:]
        start = flow
        for (k, limit), (y0, y1) in zip(LEVELS, self.planes, strict=True):
            f = _reduced(flow, k) / k
            u = _step(_sample(y0, f[:, :2]), _sample(y1, f[:, 2:]), limit / k, t)
            if k > 1:
                u = F.interpolate(u, scale_factor=k, mode='bilinear', align_corners=False)
                u = u[..., :h, :w] * k
            v = torch.cat((2 * t * u, -2 * (1 - t) * u), 1)
            flow = flow + v * (_inside(flow) & _inside(flow + v))
        return flow - start

    def __call__(self, flow, t):
        """The corrected flow. No gradient runs through the solution of the correction, the one of `flow` passes unchanged."""
        return flow + self.shift(flow.detach(), t)
