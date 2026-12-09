import torch
from torch import nn
from torchvision import models


class _ScaleGrad(torch.autograd.Function):
    """Identity in forward; backward multiplies the gradient by `scale`."""

    @staticmethod
    def forward(ctx, x, scale):
        ctx.scale = scale
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return grad * ctx.scale, None


class VGGPerceptualLoss(nn.Module):
    """VGG19 feature L1 and Gram-matrix MSE against gt at the given layer ends.

    Inputs are fed as they come (BGR in [0, 1], no ImageNet normalisation), as in the author's
    training code. The ImageNet weights come from torchvision (TORCH_HOME cache).
    """

    # Feature gradients are ~1e-8 (means over millions of elements), below the fp16 subnormal range,
    # so the backward through the fp16 convs runs scaled by GRAD_SCALE and is unscaled at the input.
    GRAD_SCALE = 4096.0

    def __init__(
        self, indices=(2, 7, 12, 21, 30), weights=(1.0 / 32, 1.0 / 16, 1.0 / 8, 1.0 / 4, 1.0)
    ):
        super().__init__()
        self.indices = list(indices)
        self.layer_weights = list(weights)
        self.vgg_pretrained_features = models.vgg19(
            weights=models.VGG19_Weights.IMAGENET1K_V1
        ).features
        for param in self.parameters():
            param.requires_grad = False

    def features(self, x):
        """Feature maps at `indices` (conv stack in fp16 autocast on cuda, returned as fp32)."""
        feats = []
        if x.requires_grad:
            x = _ScaleGrad.apply(x, 1.0 / self.GRAD_SCALE)
        with torch.autocast('cuda', dtype=torch.float16, enabled=x.is_cuda):
            for i in range(self.indices[-1]):
                x = self.vgg_pretrained_features[i](x)
                if (i + 1) in self.indices:
                    f = x.float()
                    feats.append(_ScaleGrad.apply(f, self.GRAD_SCALE) if f.requires_grad else f)
        return feats

    @torch.no_grad()
    def reference(self, target):
        return [(f, self.gram(f)) for f in self.features(target)]

    @staticmethod
    def gram(f):
        n, c, h, w = f.shape
        flat = f.reshape(n, c, h * w)
        return torch.matmul(flat, flat.transpose(-2, -1)) / (h * w)

    def compare(self, prediction, reference):
        # Gram and feature losses stay in fp32 even with autocast feature convolutions.
        feats_x = self.features(prediction)
        loss0 = 0
        loss1 = 0
        for k, (fx, (fy, gy)) in enumerate(zip(feats_x, reference)):
            loss0 += self.layer_weights[k] * (fx - fy).abs().mean()
            loss1 += self.layer_weights[k] * ((self.gram(fx) - gy) ** 2).mean()
        return loss0, loss1

    def forward(self, prediction, target):
        return self.compare(prediction, self.reference(target))
