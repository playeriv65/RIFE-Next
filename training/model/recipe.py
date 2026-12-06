import math
import os
import tomllib


def merge(base, override):
    out = dict(base)
    for k, v in override.items():
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_recipe(path):
    """TOML recipe; `base = "<file>"` (relative to this file) is loaded first and overridden."""
    with open(path, 'rb') as f:
        recipe = tomllib.load(f)
    base = recipe.pop('base', None)
    if base is not None:
        recipe = merge(load_recipe(os.path.join(os.path.dirname(path), base)), recipe)
    return recipe


def plan_length(epoch, steps, step_per_epoch):
    """(epochs to run, total optimizer steps) for the schedule and the stopping point.

    Without `steps` the run is `epoch` whole epochs. With `steps` it is exactly that many optimizer
    steps: epochs = ceil(steps / step_per_epoch) and the last epoch is partial.
    """
    if steps is None:
        return epoch, epoch * step_per_epoch
    return -(-steps // step_per_epoch), steps


def cons_scale(recipe, step):
    """Factor on the flow consistency loss: linear ramp 0 -> 1 over `loss.cons_warmup_steps` steps."""
    warmup = recipe['loss']['cons_warmup_steps']
    return 1.0 if warmup == 0 else min(1.0, step / warmup)


def learning_rate(recipe, step, total_steps, lr_peak=None, warmup_steps=None):
    """Linear warmup, then cosine decay of the schedule from 1 to 0; lr = lr_peak * mul + lr_floor."""
    opt = recipe['optim']
    lr_peak = opt['lr_peak'] if lr_peak is None else lr_peak
    warmup = opt['warmup_steps'] if warmup_steps is None else warmup_steps
    if step < warmup:
        mul = step / float(warmup)
    else:
        mul = math.cos((step - warmup) / (total_steps - float(warmup)) * math.pi) * 0.5 + 0.5
    return lr_peak * mul + opt['lr_floor']
