"""Fast training path: `Trainer` with the fp16 tensor-core VGG loss (`FastVGGPerceptualLoss`).

Everything else (fused AdamW, foreach EMA, batched losses, compiled loss arithmetic) is already in the portable
`Trainer`; what is specific to GPUs with fp16 tensor cores and to fp16 precision lives here.
"""

from model.trainer import Trainer
from model.vgg_fast import FastVGGPerceptualLoss


class FastTrainer(Trainer):
    """Refuses to run without CUDA."""

    vgg_class = FastVGGPerceptualLoss

    def __init__(self, recipe, accelerator):
        if accelerator.device.type != 'cuda':
            raise RuntimeError(
                f'the fast trainer needs CUDA, not {accelerator.device}; use --trainer standard'
            )
        super().__init__(recipe, accelerator)
