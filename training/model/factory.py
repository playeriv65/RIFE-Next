"""Network and encoder construction from a recipe's `[arch]` table (one switch: `candidate`)."""

from model.feature_pyramid import FeaturePyramidNet, PyramidEncoder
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
    switches = {
        key: arch.get(key, False)
        for key in ('residual_mask', 'luma_input', 'feature_pyramid', 'area_downsample')
    }
    for key, value in switches.items():
        if not isinstance(value, bool):
            raise TypeError(f'arch.{key} must be a boolean')
        if value and 'candidate' in arch:
            raise ValueError(f'{key} requires FlowNetCascade')
    if 'output_sampling' in arch:
        raise ValueError(
            'arch.output_sampling was removed: arch.output_kernel selects catmull_rom (default) or bspline9'
        )
    for key in (
        'depths',
        'dilations',
        'output_kernel',
        'output_samples',
        'flow_gradient_blur',
        'block4_output_stride',
        'block4_image_stem',
        'feature_stride',
    ):
        if key in arch and ('candidate' in arch or switches['feature_pyramid']):
            raise ValueError(f'arch.{key} requires FlowNetCascade')
    if arch.get('candidate') in LOWRES:
        return LowResCascade(
            LOWRES[arch['candidate']], teacher_width=arch['teacher_width'], cons_weight=cons
        )
    if 'candidate' in arch:
        return LightCascade(_light_cfg(arch), teacher_width=arch['teacher_width'], cons_weight=cons)
    if switches.pop('feature_pyramid'):
        if switches['area_downsample']:
            raise ValueError('area_downsample is not defined for feature_pyramid')
        if not switches['luma_input'] or arch.get('cascade', 'level_res') != 'level_res':
            raise ValueError('feature_pyramid requires luma_input and the level_res cascade')
        return FeaturePyramidNet(
            widths=arch['widths'],
            teacher_width=arch['teacher_width'],
            cons_weight=cons,
            residual_mask=switches['residual_mask'],
        )
    return FlowNetCascade(
        widths=arch['widths'],
        teacher_width=arch['teacher_width'],
        cons_weight=cons,
        cascade=arch.get('cascade', 'full'),
        depths=arch.get('depths', (8,) * 5),
        dilations=arch.get('dilations'),
        output_kernel=arch.get('output_kernel', 'catmull_rom'),
        output_samples=arch.get('output_samples', (1,) * 5),
        flow_gradient_blur=arch.get('flow_gradient_blur', 0),
        block4_output_stride=arch.get('block4_output_stride', 1),
        block4_image_stem=arch.get('block4_image_stem', False),
        feature_stride=arch.get('feature_stride', 1),
        **switches,
    )


def build_encoder(recipe):
    """Encoder of `build_flownet(recipe)` (the EMA copy that the feature loss runs through)."""
    arch = recipe['arch']
    if arch.get('candidate') in LOWRES:
        return LowResEncoder(LOWRES[arch['candidate']])
    if arch.get('feature_pyramid', False):
        return PyramidEncoder()
    return (
        LightEncoder(_light_cfg(arch))
        if 'candidate' in arch
        else Encoder(arch.get('luma_input', False), arch.get('feature_stride', 1))
    )
