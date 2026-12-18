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


COSINE = 'cosine'
COOLDOWN_1SQRT = 'cooldown_1sqrt'
LR_SHAPES = (COSINE, COOLDOWN_1SQRT)


def cooldown_learning_rate(start_lr, step, start_step, cooldown_steps):
    """1-sqrt cooldown (Hagele et al. 2024): start_lr * (1 - sqrt((step - start_step) / cooldown_steps))."""
    return start_lr * (1.0 - math.sqrt((step - start_step) / cooldown_steps))


def scheduled_learning_rate(config, step, branch=None):
    """LR of a run described by its TrainState `config`, as a function of the absolute `step`.

    `lr_shape` (default cosine) picks the shape. Cosine is `learning_rate` over the run's total steps,
    restarted at `extend_from_epoch` if set. `cooldown_1sqrt` starts at `branch['step']` with LR
    `branch['lr']` (the source run's LR there) and reaches 0 at the run's last step.
    """
    spe = config['step_per_epoch']
    total = config.get('steps') or config['epoch_total'] * spe
    shape = config.get('lr_shape', COSINE)
    if shape == COSINE:
        offset = config.get('extend_from_epoch', 0) * spe
        return learning_rate(
            config['recipe'],
            step - offset,
            total - offset,
            config['lr_peak'],
            config['warmup_steps'],
        )
    if shape == COOLDOWN_1SQRT:
        if branch is None or total <= branch['step']:
            raise ValueError(f'{shape} needs a branch step before the last step ({total})')
        return cooldown_learning_rate(branch['lr'], step, branch['step'], total - branch['step'])
    raise ValueError(f'unknown lr_shape {shape!r}; choose from {LR_SHAPES}')
