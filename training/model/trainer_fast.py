"""Fast training path: `Trainer` with the fp16 tensor-core VGG loss (`FastVGGPerceptualLoss`).

Everything else (fused AdamW, foreach EMA, batched losses, compiled loss arithmetic) is already in the portable
`Trainer`; what is specific to GPUs with fp16 tensor cores and to fp16 precision lives here.
"""

from model.trainer import Trainer
from model.vgg_fast import FastVGGPerceptualLoss


class FastTrainer(Trainer):
    """Refuses to run where its fast parts do not apply: without CUDA, or with a loss that replaces the VGG19 one. Other tap weights and
    gains of VGG19 (`[loss.perceptual] kind = "vgg19"`) are supported."""

    vgg_class = FastVGGPerceptualLoss

    def __init__(self, recipe, accelerator):
        if accelerator.device.type != 'cuda':
            raise RuntimeError(
                f'the fast trainer needs CUDA, not {accelerator.device}; use --trainer standard'
            )
        loss = recipe['loss']
        kind = 'milo' if 'milo' in loss else loss.get('perceptual', {'kind': 'vgg19'})['kind']
        if kind != 'vgg19':
            raise ValueError(
                f'perceptual loss {kind!r} has no fast implementation; use --trainer standard'
            )
        super().__init__(recipe, accelerator)
