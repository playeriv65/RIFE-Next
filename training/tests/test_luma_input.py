"""The luma-only student ignores chroma when it estimates flow and mask, and still blends color frames."""

from pathlib import Path

import pytest
import torch

from model.factory import build_encoder, build_flownet
from model.flownet import LUMA_BGR, luma
from model.recipe import load_recipe

CONFIGS = Path(__file__).resolve().parents[1] / 'configs'
SCALE = (8, 4, 4, 2, 1)


@pytest.mark.parametrize('cascade', ['full', 'level_res'])
def test_luma_input(cascade):
    recipe = load_recipe(CONFIGS / 'recipe_v4.25.lite.luma_input.toml')
    control = load_recipe(CONFIGS / 'recipe_v4.25.lite.stage_vgg_gram.toml')
    assert recipe == {**control, 'arch': {**control['arch'], 'luma_input': True}}
    recipe['arch'].update(widths=[8] * 5, teacher_width=8, cascade=cascade)
    torch.manual_seed(0)
    net = build_flownet(recipe).double()
    x = torch.rand(1, 9, 32, 64, dtype=torch.float64)
    # Move blue and green against each other so that Y stays put.
    chroma = x.clone()
    delta = 0.1 * torch.rand(1, 1, 32, 64, dtype=torch.float64)
    for frame in (0, 3):
        chroma[:, frame : frame + 1] += delta * LUMA_BGR[1]
        chroma[:, frame + 1 : frame + 2] -= delta * LUMA_BGR[0]
    torch.testing.assert_close(luma(chroma[:, :3]), luma(x[:, :3]))

    out, moved = net(x[:, :6], scale=SCALE), net(chroma[:, :6], scale=SCALE)
    for a, b in zip(out.flow_list, moved.flow_list):
        torch.testing.assert_close(a, b)
    torch.testing.assert_close(out.mask, moved.mask)
    assert out.merged[-1].shape[1] == 3
    assert (out.merged[-1] - moved.merged[-1]).abs().max() > 1e-3

    build_encoder(recipe).load_state_dict(net.encode.state_dict())
    trained = net(x, torch.full((1, 1, 1, 1), 0.5, dtype=torch.float64), scale=SCALE)
    sum(m.mean() for m in trained.merged + trained.teacher_merged).add(
        trained.loss_cons + trained.loss_time
    ).backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in net.parameters())
