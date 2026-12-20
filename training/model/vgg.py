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


def _bands(f, bands):
    n, c, h, w = f.shape
    return f.reshape(n, c, bands, h // bands * w).permute(0, 2, 1, 3).reshape(n * bands, c, -1)


def _bands_of(h, w):
    """Row bands of >= 1024 pixels (h % bands == 0) that split the h * w reduction of a Gram matrix."""
    return (
        max(d for d in range(1, h + 1) if h % d == 0 and h // d * w >= 1024) if h * w >= 2048 else 1
    )


class _GramFp16(torch.autograd.Function):
    """Unnormalised Gram matrix sum_p f[:, p] f[:, p]^T on tensor cores. The forward multiplies fp16 copies of `f`
    (lossless when `f` is an fp16 convolution output) and accumulates in fp32. The backward is G' @ f with
    G' = dG + dG^T, which is formed in fp16 after scaling each matrix to a unit maximum (the gradients are far below
    the fp16 normal range) and accumulated in fp32."""

    @staticmethod
    def forward(ctx, f, bands):
        n, c = f.shape[:2]
        flat = _bands(f, bands).half()
        ctx.save_for_backward(flat)
        ctx.shape = (tuple(f.shape), bands)
        partial = torch.bmm(flat, flat.transpose(-2, -1), out_dtype=torch.float32)
        return partial.view(n, bands, c, c).sum(1)

    @staticmethod
    def backward(ctx, grad):
        (flat,) = ctx.saved_tensors
        (n, c, h, w), bands = ctx.shape
        unit = grad.abs().amax((1, 2), keepdim=True).clamp_min(1e-38)
        scaled = (grad / unit).half()
        scaled = scaled + scaled.transpose(-2, -1)
        scaled = scaled.repeat_interleave(bands, 0)
        out = torch.bmm(scaled, flat, out_dtype=torch.float32)
        out = out * unit.repeat_interleave(bands, 0)
        out = out.view(n, bands, c, h // bands * w).permute(0, 2, 1, 3)
        return out.reshape(n, c, h, w), None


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
        # Frozen: fp16 weights and channels_last once, so every call runs tensor-core convolutions with input
        # gradients only (no weight-gradient kernels, no per-call weight casts or NCHW <-> NHWC copies).
        self.vgg_pretrained_features.to(torch.float16, memory_format=torch.channels_last)

    def features(self, x):
        """Feature maps at `indices` (conv stack in fp16, returned as fp32); layers past the last index never run."""
        feats = []
        if x.requires_grad:
            x = _ScaleGrad.apply(x, 1.0 / self.GRAD_SCALE)
        x = x.to(torch.float16, memory_format=torch.channels_last)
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
        """Gram matrix [n, c, c] of feature maps [n, c, h, w], normalised by h * w. The h * w reduction is split into
        row bands whose partial products are summed: one c x c output tile per sample would leave most SMs idle (c =
        64 at 384x384). On CUDA the products run on tensor cores (`_GramFp16`; the features are fp16 convolution
        outputs, so the fp16 copies are exact) and accumulate in fp32; elsewhere in fp32."""
        n, c, h, w = f.shape
        bands = _bands_of(h, w)
        if f.is_cuda:
            return _GramFp16.apply(f, bands) / (h * w)
        partial = torch.bmm(_bands(f, bands), _bands(f, bands).transpose(-2, -1))
        return partial.view(n, bands, c, c).sum(1) / (h * w)

    def compare(self, prediction, reference):
        return self.compare_many([prediction], reference)[0]

    def compare_many(self, predictions, reference):
        """(vgg, gram) of several predictions against one `reference`: a single batched feature pass."""
        n = predictions[0].shape[0]
        feats = self.features(torch.cat(predictions, 0))
        return [
            self.feature_losses([f[j * n : (j + 1) * n] for f in feats], reference)
            for j in range(len(predictions))
        ]

    def feature_losses(self, feats_x, reference):
        # Gram and feature losses stay in fp32.
        loss0 = 0
        loss1 = 0
        for k, (fx, (fy, gy)) in enumerate(zip(feats_x, reference)):
            loss0 += self.layer_weights[k] * (fx - fy).abs().mean()
            loss1 += self.layer_weights[k] * ((self.gram(fx) - gy) ** 2).mean()
        return loss0, loss1

    def forward(self, prediction, target):
        return self.compare(prediction, self.reference(target))
