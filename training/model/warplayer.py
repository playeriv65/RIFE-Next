import torch

_GRIDS = {}


def warp(tenInput, tenFlow):
    """Backward-warp `tenInput` by `tenFlow` (pixels) with bilinear sampling and border padding."""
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
        input=tenInput, grid=g, mode='bilinear', padding_mode='border', align_corners=True
    )


def catmull_rom_weights(t):
    """Weights [B, 4, H, W] of the pixels at -1, 0, 1, 2 for a fraction t in [0, 1), and their derivatives in t."""
    u = 1 - t
    w0, w1, w3 = -0.5 * t * u * u, 1 + t * t * (1.5 * t - 2.5), -0.5 * t * t * u
    d0, d1, d3 = -0.5 * u * (1 - 3 * t), t * (4.5 * t - 5), -0.5 * t * (2 - 3 * t)
    return torch.stack((w0, w1, 1 - w0 - w1 - w3, w3), 1), torch.stack(
        (d0, d1, -d0 - d1 - d3, d3), 1
    )


class _CatmullRom(torch.autograd.Function):
    """The flow derivatives are computed with the 16 pixels of the forward pass, so that the backward pass keeps two
    maps of the output size instead of the pixels, indices and weights."""

    @staticmethod
    def forward(ctx, image, flow):
        if ctx.needs_input_grad[0]:
            raise ValueError('warp_catmull_rom has no gradient for the image')
        b, c, h, w = image.shape
        rows = torch.arange(h, device=flow.device, dtype=flow.dtype).view(1, h, 1)
        cols = torch.arange(w, device=flow.device, dtype=flow.dtype).view(1, 1, w)
        x, y = cols + flow[:, 0], rows + flow[:, 1]
        inside = torch.stack(((x >= 0) & (x <= w - 1), (y >= 0) & (y <= h - 1)), 1)
        x, y = x.clamp(0, w - 1), y.clamp(0, h - 1)
        x0, y0 = x.floor(), y.floor()
        (wx, dx), (wy, dy) = catmull_rom_weights(x - x0), catmull_rom_weights(y - y0)
        taps = torch.arange(-1, 3, device=flow.device).view(1, 4, 1, 1)
        col = (x0.long()[:, None] + taps).clamp(0, w - 1)
        row = (y0.long()[:, None] + taps).clamp(0, h - 1) * w
        index = (row[:, :, None] + col[:, None]).view(b, 1, -1).expand(b, c, -1)
        pixels = image.flatten(2).gather(2, index).view(b, c, 4, 4, h, w)
        lines = (pixels * wx[:, None, None]).sum(3)
        out = (lines * wy[:, None]).sum(2)
        if ctx.needs_input_grad[1]:
            kept = (out >= 0) & (out <= 1)
            slope_x = ((pixels * dx[:, None, None]).sum(3) * wy[:, None]).sum(2)
            slope_y = (lines * dy[:, None]).sum(2)
            ctx.save_for_backward(
                slope_x * (kept & inside[:, :1]), slope_y * (kept & inside[:, 1:])
            )
        return out.clamp(0, 1)

    @staticmethod
    def backward(ctx, grad):
        slope_x, slope_y = ctx.saved_tensors
        return None, torch.stack(((grad * slope_x).sum(1), (grad * slope_y).sum(1)), 1)


def warp_catmull_rom(image, flow):
    """Backward-warp frames in [0, 1] by `flow` (pixels) with Catmull-Rom sampling and border padding. The result is
    clipped to [0, 1], as in the fused inference kernel. `grid_sample` only offers the a = -0.75 cubic. Differentiable
    in the flow only."""
    return _CatmullRom.apply(image, flow)


OUTPUT_WARPS = {'bilinear': warp, 'catmull_rom': warp_catmull_rom}
