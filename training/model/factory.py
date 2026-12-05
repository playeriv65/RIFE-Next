"""Network and encoder construction from a recipe's `[arch]` table (one switch: `candidate`)."""

from model.flownet import FlownetCas, Head
from model.light_arch import CANDIDATES, Encoder, LightCas


def _light_cfg(arch):
    cfg = CANDIDATES[arch['candidate']]
    if tuple(arch['widths']) != cfg.widths:
        raise ValueError(f'arch.widths {arch["widths"]} != widths of candidate {cfg.name}')
    return cfg


def build_flownet(recipe):
    """Training graph: the released `FlownetCas`, or `LightCas` when `[arch] candidate` names a light
    candidate (`model.light_arch.CANDIDATES`)."""
    arch = recipe['arch']
    cons = recipe['loss']['cons_weight']
    if 'candidate' in arch:
        return LightCas(_light_cfg(arch), teacher_width=arch['teacher_width'], cons_weight=cons)
    return FlownetCas(widths=arch['widths'], teacher_width=arch['teacher_width'], cons_weight=cons)


def build_encoder(recipe):
    """Encoder of `build_flownet(recipe)` (the EMA copy that the feature loss runs through)."""
    arch = recipe['arch']
    return Encoder(_light_cfg(arch)) if 'candidate' in arch else Head()
