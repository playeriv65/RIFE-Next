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


def bands_of(h, w):
    """Row bands of >= 1024 pixels (h % bands == 0) that split the h * w reduction of a Gram matrix."""
    return (
        max(d for d in range(1, h + 1) if h % d == 0 and h // d * w >= 1024) if h * w >= 2048 else 1
    )


def band_rows(f, bands):
    """[n, c, h, w] -> [n * bands, c, h // bands * w]: each band of rows is one reduction."""
    n, c, h, w = f.shape
    return f.reshape(n, c, bands, h // bands * w).permute(0, 2, 1, 3).reshape(n * bands, c, -1)


class TapLoss(nn.Module):
    """Feature L1 and Gram-matrix MSE against gt on the taps of a frozen backbone (`taps` in subclasses).

    The convolutions run in fp16 under `torch.autocast` as in every earlier run; the Gram and the loss terms are fp32.
    The network is frozen, so only input gradients are computed. The gt features and Gram matrices are computed once
    (`reference`) and shared by every prediction of a step (`compare_many`, one batched feature pass). `l1_gain` and
    `gram_gain` scale the two returned terms (1 = the VGG19 loss as trained); `gram_weights` default to `weights`.
    """

    # Feature gradients are ~1e-8 (means over millions of elements), below the fp16 subnormal range,
    # so the backward through the fp16 convs runs scaled by GRAD_SCALE and is unscaled at the input.
    GRAD_SCALE = 4096.0

    def __init__(self, weights, gram_weights=None, l1_gain=1.0, gram_gain=1.0):
        super().__init__()
        self.layer_weights = list(weights)
        self.gram_weights = list(weights if gram_weights is None else gram_weights)
        self.l1_gain = l1_gain
        self.gram_gain = gram_gain

    def taps(self, x):
        raise NotImplementedError

    def features(self, x):
        """Feature maps at the taps (conv stack in fp16 autocast on cuda, returned as fp32)."""
        feats = []
        if x.requires_grad:
            x = _ScaleGrad.apply(x, 1.0 / self.GRAD_SCALE)
        with torch.autocast('cuda', dtype=torch.float16, enabled=x.is_cuda):
            for f in self.taps(x):
                f = f.float()
                feats.append(_ScaleGrad.apply(f, self.GRAD_SCALE) if f.requires_grad else f)
        return feats

    @torch.no_grad()
    def reference(self, target):
        return [(f, self.gram(f)) for f in self.features(target)]

    @staticmethod
    def gram(f):
        """Gram matrix [n, c, c] of feature maps [n, c, h, w], normalised by h * w. The h * w reduction is split into
        row bands whose partial products are summed (same value as one matmul up to summation order): one c x c
        output tile per sample would leave most SMs idle (c = 64 at 384x384)."""
        n, c, h, w = f.shape
        bands = bands_of(h, w)
        flat = band_rows(f, bands)
        partial = torch.bmm(flat, flat.transpose(-2, -1)).view(n, bands, c, c)
        return partial.sum(1) / (h * w)

    def compare_many(self, predictions, reference):
        """(feature L1, Gram) of several predictions against one `reference`: a single batched feature pass."""
        n = predictions[0].shape[0]
        feats = self.features(torch.cat(predictions, 0))
        return [
            self.feature_losses([f[j * n : (j + 1) * n] for f in feats], reference)
            for j in range(len(predictions))
        ]

    def compare(self, prediction, reference):
        return self.compare_many([prediction], reference)[0]

    def feature_losses(self, feats_x, reference):
        loss0 = 0
        loss1 = 0
        for k, (fx, (fy, gy)) in enumerate(zip(feats_x, reference)):
            loss0 += self.layer_weights[k] * (fx - fy).abs().mean()
            loss1 += self.gram_weights[k] * ((self.gram(fx) - gy) ** 2).mean()
        return loss0 * self.l1_gain, loss1 * self.gram_gain

    def forward(self, prediction, target):
        return self.compare(prediction, self.reference(target))


class VGGPerceptualLoss(TapLoss):
    """VGG19 feature L1 and Gram-matrix MSE against gt at the given layer ends.

    Inputs are fed as they come (BGR in [0, 1], no ImageNet normalisation), as in the author's
    training code. The ImageNet weights come from torchvision (TORCH_HOME cache). The network stops at the last layer
    in `indices`.
    """

    def __init__(
        self,
        indices=(2, 7, 12, 21, 30),
        weights=(1.0 / 32, 1.0 / 16, 1.0 / 8, 1.0 / 4, 1.0),
        **kwargs,
    ):
        super().__init__(weights, **kwargs)
        self.indices = list(indices)
        self.vgg_pretrained_features = models.vgg19(
            weights=models.VGG19_Weights.IMAGENET1K_V1
        ).features
        for param in self.parameters():
            param.requires_grad = False

    def taps(self, x):
        return self.taps_at(x, self.indices)

    def taps_at(self, x, indices):
        """Layer outputs at `indices` (stops after the last one)."""
        out = []
        for i in range(indices[-1]):
            x = self.vgg_pretrained_features[i](x)
            if (i + 1) in indices:
                out.append(x)
        return out
