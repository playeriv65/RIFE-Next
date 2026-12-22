"""Network and encoder construction from a training recipe."""

from model.flownet import Encoder, FlowNetCascade


def build_flownet(recipe):
    """`FlowNetCascade` with the options of the recipe's `[arch]` table. A key that it does not have is an error, so a run of a removed
    architecture cannot be read as another network: docs/experiment_log.md names the last commit with its code."""
    arch = recipe['arch']
    for key in ('luma_input', 'area_downsample', 'block4_image_stem', 'output_correction'):
        if not isinstance(arch.get(key, False), bool):
            raise TypeError(f'arch.{key} must be a boolean')
    return FlowNetCascade(cons_weight=recipe['loss']['cons_weight'], **arch)


def build_encoder(recipe):
    """Encoder of `build_flownet(recipe)` (the EMA copy that the feature loss runs through)."""
    arch = recipe['arch']
    return Encoder(arch.get('luma_input', False), arch.get('feature_stride', 1))
