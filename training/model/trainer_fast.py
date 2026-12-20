"""Fast training path: `Trainer` with the fp16 tensor-core VGG loss (`FastVGGPerceptualLoss`).

Everything else (fused AdamW, foreach EMA, batched losses, compiled loss arithmetic) is already in the portable
`Trainer`; what is specific to GPUs with fp16 tensor cores and to fp16 precision lives here.
"""

from model.trainer import Trainer
from model.vgg_fast import FastVGGPerceptualLoss


class FastTrainer(Trainer):
    @staticmethod
    def build_vgg(indices, weights):
        return FastVGGPerceptualLoss(indices, weights)
