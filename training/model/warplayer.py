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
    """Weights of the pixels at -1, 0, 1, 2 for a fraction t in [0, 1)."""
    u = 1 - t
    w0 = -0.5 * t * u * u
    w1 = 1 + t * t * (1.5 * t - 2.5)
    w3 = -0.5 * t * t * u
    return w0, w1, 1 - w0 - w1 - w3, w3


def warp_catmull_rom(image, flow):
    """Backward-warp frames in [0, 1] by `flow` (pixels) with Catmull-Rom sampling and border padding. The result is
    clipped to [0, 1], as in the fused inference kernel. `grid_sample` only offers the a = -0.75 cubic."""
    b, c, h, w = image.shape
    flow = flow.float()
    y, x = torch.meshgrid(
        torch.arange(h, device=flow.device, dtype=flow.dtype),
        torch.arange(w, device=flow.device, dtype=flow.dtype),
        indexing='ij',
    )
    x = (x + flow[:, 0]).clamp(0, w - 1)
    y = (y + flow[:, 1]).clamp(0, h - 1)
    x0, y0 = x.detach().floor(), y.detach().floor()
    wx, wy = catmull_rom_weights((x - x0)[:, None]), catmull_rom_weights((y - y0)[:, None])
    cols = [(x0.long() + i).clamp(0, w - 1) for i in range(-1, 3)]
    rows = [(y0.long() + i).clamp(0, h - 1) * w for i in range(-1, 3)]
    pixels = image.float().flatten(2)
    out = 0
    for row, wr in zip(rows, wy):
        line = 0
        for col, wc in zip(cols, wx):
            index = (row + col).flatten(1)[:, None].expand(b, c, -1)
            line = line + pixels.gather(2, index).view(b, c, h, w) * wc
        out = out + line * wr
    return out.clamp(0, 1)


OUTPUT_WARPS = {'bilinear': warp, 'catmull_rom': warp_catmull_rom}
