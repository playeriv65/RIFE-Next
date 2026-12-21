"""Fast training path: `Trainer` with the fp16 tensor-core VGG loss (`FastVGGPerceptualLoss`).

Everything else (fused AdamW, foreach EMA, batched losses, compiled loss arithmetic) is already in the portable
`Trainer`; what is specific to GPUs with fp16 tensor cores and to fp16 precision lives here.
"""

from model.trainer import Trainer
from model.vgg_fast import FastVGGPerceptualLoss


class FastTrainer(Trainer):
    """Refuses to run where its fast parts do not apply: without CUDA, or with a loss that replaces the VGG19 one."""

    def __init__(self, recipe, accelerator):
        if accelerator.device.type != 'cuda':
            raise RuntimeError(
                f'the fast trainer needs CUDA, not {accelerator.device}; use --trainer standard'
            )
        replaced = {'milo', 'perceptual'} & recipe['loss'].keys()
        if replaced:
            raise ValueError(
                f'[loss] {sorted(replaced)} has no fast implementation; use --trainer standard'
            )
        super().__init__(recipe, accelerator)

    @staticmethod
    def build_vgg(indices, weights):
        return FastVGGPerceptualLoss(indices, weights)
