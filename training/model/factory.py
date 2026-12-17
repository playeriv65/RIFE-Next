"""Network and encoder construction from a recipe's `[arch]` table (one switch: `candidate`)."""

from model.flownet import Encoder, FlowNetCascade
from model.light_arch import CANDIDATES, LightCascade
from model.light_arch import Encoder as LightEncoder
from model.lowres_arch import CANDIDATES as LOWRES
from model.lowres_arch import Encoder as LowResEncoder
from model.lowres_arch import LowResCascade


def _light_cfg(arch):
    cfg = CANDIDATES[arch['candidate']]
    if tuple(arch['widths']) != cfg.widths:
        raise ValueError(f'arch.widths {arch["widths"]} != widths of candidate {cfg.name}')
    return cfg


def build_flownet(recipe):
    """Training graph: the released `FlowNetCascade`, `LightCascade` when `[arch] candidate` names a light candidate
    (`model.light_arch.CANDIDATES`), `LowResCascade` for a low-resolution candidate (`model.lowres_arch.CANDIDATES`)."""
    arch = recipe['arch']
    cons = recipe['loss']['cons_weight']
    switches = {key: arch.get(key, False) for key in ('residual_mask', 'luma_input')}
    for key, value in switches.items():
        if not isinstance(value, bool):
            raise TypeError(f'arch.{key} must be a boolean')
        if value and 'candidate' in arch:
            raise ValueError(f'{key} requires FlowNetCascade')
    output_sampling = arch.get('output_sampling', 'bilinear')
    if output_sampling != 'bilinear' and 'candidate' in arch:
        raise ValueError('output_sampling requires FlowNetCascade')
    if arch.get('candidate') in LOWRES:
        return LowResCascade(
            LOWRES[arch['candidate']], teacher_width=arch['teacher_width'], cons_weight=cons
        )
    if 'candidate' in arch:
        return LightCascade(_light_cfg(arch), teacher_width=arch['teacher_width'], cons_weight=cons)
    return FlowNetCascade(
        widths=arch['widths'],
        teacher_width=arch['teacher_width'],
        cons_weight=cons,
        cascade=arch.get('cascade', 'full'),
        output_sampling=output_sampling,
        **switches,
    )


def build_encoder(recipe):
    """Encoder of `build_flownet(recipe)` (the EMA copy that the feature loss runs through)."""
    arch = recipe['arch']
    if arch.get('candidate') in LOWRES:
        return LowResEncoder(LOWRES[arch['candidate']])
    return (
        LightEncoder(_light_cfg(arch))
        if 'candidate' in arch
        else Encoder(arch.get('luma_input', False))
    )
