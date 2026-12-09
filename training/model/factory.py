"""Network and encoder construction from a recipe's `[arch]` table (one switch: `candidate`)."""

from model.flownet import FlownetCas, Head
from model.light_arch import CANDIDATES, Encoder, LightCas
from model.lowres_arch import CANDIDATES as LOWRES
from model.lowres_arch import Encoder as LowResEncoder
from model.lowres_arch import LowResCas


def _light_cfg(arch):
    cfg = CANDIDATES[arch['candidate']]
    if tuple(arch['widths']) != cfg.widths:
        raise ValueError(f'arch.widths {arch["widths"]} != widths of candidate {cfg.name}')
    return cfg


def build_flownet(recipe):
    """Training graph: the released `FlownetCas`, `LightCas` when `[arch] candidate` names a light candidate
    (`model.light_arch.CANDIDATES`), `LowResCas` for a low-resolution candidate (`model.lowres_arch.CANDIDATES`)."""
    arch = recipe['arch']
    cons = recipe['loss']['cons_weight']
    if arch.get('candidate') in LOWRES:
        return LowResCas(
            LOWRES[arch['candidate']], teacher_width=arch['teacher_width'], cons_weight=cons
        )
    if 'candidate' in arch:
        return LightCas(_light_cfg(arch), teacher_width=arch['teacher_width'], cons_weight=cons)
    return FlownetCas(
        widths=arch['widths'],
        teacher_width=arch['teacher_width'],
        cons_weight=cons,
        cascade=arch.get('cascade', 'full'),
    )


def build_encoder(recipe):
    """Encoder of `build_flownet(recipe)` (the EMA copy that the feature loss runs through)."""
    arch = recipe['arch']
    if arch.get('candidate') in LOWRES:
        return LowResEncoder(LOWRES[arch['candidate']])
    return Encoder(_light_cfg(arch)) if 'candidate' in arch else Head()
