"""Fast VGG perceptual loss: fp16 network and a tensor-core Gram. Same loss as `model.vgg`, at fp16 precision."""

import torch

from model.vgg import VGGPerceptualLoss, band_rows, bands_of


class _ScaleGrad(torch.autograd.Function):
    """Identity in forward; backward multiplies the gradient by `scale`."""

    @staticmethod
    def forward(ctx, x, scale):
        ctx.scale = scale
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return grad * ctx.scale, None


class _GramFp16(torch.autograd.Function):
    """Unnormalised Gram matrix sum_p f[:, p] f[:, p]^T on tensor cores. The forward multiplies fp16 copies of `f`
    (lossless when `f` is an fp16 convolution output) and accumulates in fp32. The backward is G' @ f with
    G' = dG + dG^T, which is formed in fp16 after scaling each matrix to a unit maximum (the gradients are far below
    the fp16 normal range) and accumulated in fp32."""

    @staticmethod
    def forward(ctx, f, bands):
        n, c = f.shape[:2]
        flat = band_rows(f, bands).half()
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


class FastVGGPerceptualLoss(VGGPerceptualLoss):
    """`VGGPerceptualLoss` with the frozen VGG in fp16 and channels_last once (tensor-core convolutions, no per-call
    weight casts or NCHW <-> NHWC copies) and the Gram matrix on tensor cores (`_GramFp16`). Needs fp16 tensor cores
    (Turing or newer); differences from the fp32 loss are at the fp16 noise floor (docs/train_speed.md)."""

    # Feature gradients are ~1e-8 (means over millions of elements), below the fp16 subnormal range,
    # so the backward through the fp16 convs runs scaled by GRAD_SCALE and is unscaled at the input.
    GRAD_SCALE = 4096.0

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.vgg_pretrained_features.to(torch.float16, memory_format=torch.channels_last)

    def features(self, x):
        """Feature maps at `indices` (conv stack in fp16, returned as fp32)."""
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

    @staticmethod
    def gram(f):
        """Gram matrix [n, c, c] of fp16-origin feature maps, normalised by h * w, on tensor cores (CUDA); fp32
        elsewhere."""
        if not f.is_cuda:
            return VGGPerceptualLoss.gram(f)
        h, w = f.shape[2:]
        return _GramFp16.apply(f, bands_of(h, w)) / (h * w)
