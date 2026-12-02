"""Strided SSIM used as a loss (adapted from Po-Hsun-Su/pytorch-ssim, as in the author's repo)."""

from math import exp

import torch
import torch.nn.functional as F


def gaussian(window_size, sigma):
    gauss = torch.Tensor(
        [exp(-((x - window_size // 2) ** 2) / float(2 * sigma**2)) for x in range(window_size)]
    )
    return gauss / gauss.sum()


def create_window(window_size, channel):
    _1D_window = gaussian(window_size, 1.5).unsqueeze(1)
    _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
    return _2D_window.expand(channel, 1, window_size, window_size).contiguous()


class SSIM(torch.nn.Module):
    def __init__(self, window_size=3, stride=3, channel=3):
        super().__init__()
        self.window_size = window_size
        self.stride = stride
        self.channel = channel
        self.register_buffer('window', create_window(window_size, channel), persistent=False)

    def forward(self, img1, img2):
        window, ws, channel, stride = self.window, self.window_size, self.channel, self.stride
        pad = (ws - 1) // 2
        mu1 = F.conv2d(img1, window, padding=pad, groups=channel, stride=stride)
        mu2 = F.conv2d(img2, window, padding=pad, groups=channel, stride=stride)
        mu1_sq = mu1.pow(2)
        mu2_sq = mu2.pow(2)
        mu1_mu2 = mu1 * mu2
        sigma1_sq = (
            F.conv2d(img1 * img1, window, padding=pad, groups=channel, stride=stride) - mu1_sq
        )
        sigma2_sq = (
            F.conv2d(img2 * img2, window, padding=pad, groups=channel, stride=stride) - mu2_sq
        )
        sigma12 = (
            F.conv2d(img1 * img2, window, padding=pad, groups=channel, stride=stride) - mu1_mu2
        )
        C1 = 0.01**2
        C2 = 0.03**2
        ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / (
            (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)
        )
        return ssim_map.mean()
