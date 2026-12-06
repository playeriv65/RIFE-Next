"""plan_length: whole epochs without `steps`, exactly `steps` optimizer steps with it."""

import pytest

from model.recipe import learning_rate, load_recipe, plan_length


def test_whole_epochs_without_steps():
    assert plan_length(70, None, 3234) == (70, 70 * 3234)


@pytest.mark.parametrize(
    ('steps', 'step_per_epoch', 'epochs'),
    [(226380, 3234, 70), (226380, 4387, 52), (226380, 226380, 1), (10, 3, 4), (9, 3, 3)],
)
def test_steps_fix_total_and_derive_epochs(steps, step_per_epoch, epochs):
    assert plan_length(150, steps, step_per_epoch) == (epochs, steps)


def test_schedule_is_a_function_of_total_steps_only():
    """A config without `steps` and one whose `steps` equals epoch x steps/epoch share every LR."""
    recipe = load_recipe('configs/recipe_lowres_q8_bil.toml')
    total = plan_length(70, None, 3234)[1]
    assert plan_length(150, total, 4387)[1] == total
    assert learning_rate(recipe, 0, total) == recipe['optim']['lr_floor']
    assert (
        learning_rate(recipe, 2000, total)
        == recipe['optim']['lr_peak'] + recipe['optim']['lr_floor']
    )
    assert learning_rate(recipe, total, total) == pytest.approx(
        recipe['optim']['lr_floor'], abs=1e-12
    )
