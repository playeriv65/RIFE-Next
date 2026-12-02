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
