"""Catmull-Rom sampling of the blended frames."""

from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from model.factory import build_flownet
from model.recipe import load_recipe
from model.warplayer import warp, warp_catmull_rom

CONFIGS = Path(__file__).resolve().parents[1] / 'configs'
SCALE = (8, 4, 4, 2, 1)


def test_catmull_rom_weights_and_gradient():
    x = torch.rand(2, 3, 12, 16)
    torch.testing.assert_close(warp_catmull_rom(x, torch.zeros(2, 2, 12, 16)), x)
    shift = torch.zeros(2, 2, 12, 16)
    shift[:, 0], shift[:, 1] = 2, -1
    torch.testing.assert_close(
        warp_catmull_rom(x, shift)[..., 1:, :-2], x[..., :-1, 2:], atol=1e-6, rtol=0
    )
    # Half a pixel along x: -1/16, 9/16, 9/16, -1/16.
    shift[:, 0], shift[:, 1] = 0.5, 0
    kernel = torch.tensor([-1.0, 9.0, 9.0, -1.0]).view(1, 1, 1, 4).expand(3, 1, 1, 4) / 16
    torch.testing.assert_close(
        warp_catmull_rom(x, shift)[..., 1:-2], F.conv2d(x, kernel, groups=3).clamp(0, 1)
    )
    # A ramp stays a ramp, and its gradient to the flow is the slope.
    ramp = (torch.arange(16.0) / 20).expand(1, 3, 12, 16)
    flow = torch.full((1, 2, 12, 16), 0.3, requires_grad=True)
    out = warp_catmull_rom(ramp, flow)
    torch.testing.assert_close(out[..., 1:-2], warp(ramp, flow)[..., 1:-2], atol=1e-5, rtol=0)
    out[..., 1:-2].sum().backward()
    torch.testing.assert_close(flow.grad[:, 0, :, 1:-2], torch.full((1, 12, 13), 3 / 20))


def test_catmull_rom_gradcheck():
    """Includes samples past the border and overshoot that is clipped."""
    g = torch.Generator().manual_seed(0)
    image = torch.rand(2, 3, 6, 7, generator=g, dtype=torch.float64).round()
    flow = torch.randn(2, 2, 6, 7, generator=g, dtype=torch.float64) * 4
    out = warp_catmull_rom(image, flow)
    assert (out == 0).any() and (out == 1).any()
    assert torch.autograd.gradcheck(lambda f: warp_catmull_rom(image, f), flow.requires_grad_())


@pytest.mark.parametrize('cascade', ['full', 'level_res'])
def test_only_the_blended_frames_change(cascade):
    recipe = load_recipe(CONFIGS / 'recipe_v4.25.lite.luma_input.catmull_rom.toml')
    control = load_recipe(CONFIGS / 'recipe_v4.25.lite.luma_input.toml')
    assert recipe == {**control, 'arch': {**control['arch'], 'output_sampling': 'catmull_rom'}}
    nets = []
    for r in (recipe, control):
        r['arch'].update(widths=[8] * 5, teacher_width=8, cascade=cascade)
        nets.append(build_flownet(r))
    net, bilinear = nets
    bilinear.load_state_dict(net.state_dict())
    x = torch.rand(1, 9, 32, 64)
    img0, img1 = x[:, :3], x[:, 3:6]
    out, ref = net(x[:, :6], scale=SCALE), bilinear(x[:, :6], scale=SCALE)
    for a, b in zip(out.flow_list, ref.flow_list, strict=True):
        assert torch.equal(a, b)
    assert torch.equal(out.mask, ref.mask)
    flow = out.flow_list[-1]
    want = warp_catmull_rom(img0, flow[:, :2]) * out.mask
    want = want + warp_catmull_rom(img1, flow[:, 2:]) * (1 - out.mask)
    torch.testing.assert_close(out.merged[-1], want)
    assert all((a - b).abs().max() > 1e-3 for a, b in zip(out.merged, ref.merged, strict=True))

    trained = net(x, torch.full((1, 1, 1, 1), 0.5), scale=SCALE)
    sum(m.mean() for m in trained.merged + trained.teacher_merged).add(
        trained.loss_cons + trained.loss_time
    ).backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in net.parameters())
