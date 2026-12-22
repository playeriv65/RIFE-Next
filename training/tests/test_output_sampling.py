"""Sampling of the blended frames: Catmull-Rom (default) and the cubic B-spline (`arch.output_kernel`)."""

import math
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

import model.flownet
from model.factory import build_flownet
from model.recipe import load_recipe
from model.warplayer import (
    bspline9_coefficients,
    gaussian_blur,
    warp,
    warp_bspline,
    warp_catmull_rom,
)

CONFIGS = Path(__file__).resolve().parents[1] / 'configs'
CONTROL = CONFIGS / 'recipe_v4.25.lite.luma_input.toml'
BSPLINE9 = CONFIGS / 'recipe_v4.25.lite.luma_input.bspline9.toml'
SCALE = (8, 4, 4, 2, 1)


def warp_bspline9(image, flow, blurred=None):
    return warp_bspline(bspline9_coefficients(image), flow, blurred)


WARPS = {'catmull_rom': warp_catmull_rom, 'bspline9': warp_bspline9}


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


@pytest.mark.parametrize('kernel', WARPS)
def test_gradcheck(kernel):
    """Includes samples past the border and overshoot that is clipped."""
    g = torch.Generator().manual_seed(0)
    image = torch.rand(2, 3, 6, 7, generator=g, dtype=torch.float64).round()
    flow = torch.randn(2, 2, 6, 7, generator=g, dtype=torch.float64) * 4
    out = WARPS[kernel](image, flow)
    assert (out == 0).any() and (out == 1).any()
    assert torch.autograd.gradcheck(lambda f: WARPS[kernel](image, f), flow.requires_grad_())


def bspline3(x):
    a = x.abs()
    return torch.where(a < 1, 2 / 3 - a**2 + a**3 / 2, (2 - a).clamp(min=0) ** 3 / 6)


def reference_bspline9(image, flow):
    """The sampler of the kernel comparison (`sampling_kernels_20261221/kernels.py`, `bspline3_fir9`): the prefilter is the
    numeric inverse of the sampled B-spline's frequency response, cut to 9 taps."""
    n = 8192
    w = 2 * math.pi * torch.arange(n, dtype=torch.float64) / n
    response = 2 / 3 + torch.cos(w) / 3
    taps = torch.stack([(torch.cos(w * m) / response).mean() for m in range(-4, 5)])
    taps = (taps / taps.sum()).to(image.dtype)
    b, c, h, w = image.shape
    x = F.pad(image, (4, 4, 0, 0), mode='replicate')
    x = F.conv2d(x, taps.view(1, 1, 1, 9).expand(c, 1, 1, 9), groups=c)
    x = F.pad(x, (0, 0, 4, 4), mode='replicate')
    x = F.conv2d(x, taps.view(1, 1, 9, 1).expand(c, 1, 9, 1), groups=c).flatten(2)
    col = (torch.arange(w) + flow[:, 0]).clamp(0, w - 1)
    row = (torch.arange(h)[:, None] + flow[:, 1]).clamp(0, h - 1)
    x0, y0 = col.floor(), row.floor()
    out = 0
    for j in range(-1, 3):
        for i in range(-1, 3):
            index = (y0 + j).clamp(0, h - 1) * w + (x0 + i).clamp(0, w - 1)
            pixel = x.gather(2, index.long().view(b, 1, -1).expand(b, c, -1)).view(b, c, h, w)
            out = out + pixel * (bspline3(col - x0 - i) * bspline3(row - y0 - j))[:, None]
    return out.clamp(0, 1)


@pytest.mark.parametrize(('dtype', 'atol'), [(torch.float64, 1e-12), (torch.float32, 2e-6)])
def test_bspline9_equals_the_reference_sampler(dtype, atol):
    g = torch.Generator().manual_seed(1)
    image = torch.rand(2, 3, 24, 40, generator=g, dtype=dtype)
    flow = torch.randn(2, 2, 24, 40, generator=g, dtype=dtype) * 6
    want = reference_bspline9(image, flow)
    torch.testing.assert_close(warp_bspline9(image, flow), want, atol=atol, rtol=0)


def test_bspline9_interpolates():
    """At whole pixels the frame comes back up to the cut of the prefilter (away from the replicated border), constant frames
    exactly."""
    x = torch.nn.functional.avg_pool2d(torch.rand(1, 3, 26, 34), 3, 1)
    still = torch.zeros(1, 2, 24, 32)
    inner = (..., slice(4, -4), slice(4, -4))
    torch.testing.assert_close(warp_bspline9(x, still)[inner], x[inner], atol=3e-3, rtol=0)
    flat = torch.full((1, 3, 24, 32), 0.4)
    torch.testing.assert_close(warp_bspline9(flat, still + 0.3), flat)


def small(path, **arch):
    recipe = load_recipe(path)
    recipe['arch'].update(widths=[8] * 5, teacher_width=8, **arch)
    torch.manual_seed(0)
    return build_flownet(recipe)


@pytest.mark.parametrize('cascade', ['full', 'level_res'])
@pytest.mark.parametrize('kernel', WARPS)
def test_blended_frames_use_the_output_kernel(kernel, cascade, monkeypatch):
    net = small(CONTROL, cascade=cascade, output_kernel=kernel)
    x = torch.rand(1, 9, 32, 64)
    img0, img1 = x[:, :3], x[:, 3:6]
    out = net(x[:, :6], scale=SCALE)
    warp_output = WARPS[kernel]
    flow = out.flow_list[-1]
    want = warp_output(img0, flow[:, :2]) * out.mask
    want = want + warp_output(img1, flow[:, 2:]) * (1 - out.mask)
    torch.testing.assert_close(out.merged[-1], want)

    # The prefilter runs once per frame, not once per block or teacher; every output frame goes through the kernel.
    calls = {'warp_catmull_rom': 0, 'warp_bspline': 0, 'bspline9_coefficients': 0}

    def counted(name):
        fn = getattr(model.flownet, name)

        def call(*args):
            calls[name] += 1
            return fn(*args)

        return call

    for name in calls:
        monkeypatch.setattr(model.flownet, name, counted(name))
    trained = net(x, torch.full((1, 1, 1, 1), 0.5), scale=SCALE)
    outputs = 2 * (len(trained.merged) + len(trained.teacher_merged))
    assert calls == (
        {'warp_catmull_rom': outputs, 'warp_bspline': 0, 'bspline9_coefficients': 0}
        if kernel == 'catmull_rom'
        else {'warp_catmull_rom': 0, 'warp_bspline': outputs, 'bspline9_coefficients': 2}
    )
    sum(m.mean() for m in trained.merged + trained.teacher_merged).add(
        trained.loss_cons + trained.loss_time
    ).backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in net.parameters())


def test_bspline9_changes_only_the_blended_frames():
    """Same parameters as the default network, strictly loadable; the flows and masks are the same because block inputs stay
    bilinear."""
    control, recipe = load_recipe(CONTROL), load_recipe(BSPLINE9)
    assert recipe == {**control, 'arch': {**control['arch'], 'output_kernel': 'bspline9'}}
    a, b = small(CONTROL).eval(), small(BSPLINE9).eval()
    assert (a.output_kernel, b.output_kernel) == ('catmull_rom', 'bspline9')
    b.load_state_dict(a.state_dict(), strict=True)
    x = torch.rand(1, 6, 32, 64)
    with torch.no_grad():
        p, q = a(x, scale=SCALE), b(x, scale=SCALE)
    assert all(torch.equal(f, g) for f, g in zip(p.flow_list, q.flow_list))
    assert torch.equal(p.mask, q.mask)
    assert not any(torch.allclose(f, g) for f, g in zip(p.merged, q.merged))


@pytest.mark.parametrize('kernel', WARPS)
def test_blurred_frame_widens_only_the_flow_gradient(kernel):
    """A step edge 8 px away: no own derivative (the prefilter and the kernel read 6 px), the blurred frame's points to the edge."""
    edge = (torch.arange(32.0) >= 16).float().expand(1, 3, 24, 32)
    blurred = gaussian_blur(edge, 3.0)
    flow = torch.zeros(1, 2, 24, 32, requires_grad=True)

    def slope(out):
        return torch.autograd.grad(out[..., 8].sum(), flow)[0][:, 0, :, 8]

    own, wide = WARPS[kernel](edge, flow), WARPS[kernel](edge, flow, blurred)
    assert torch.equal(own, wide)
    assert slope(own).abs().max() < 1e-6
    widened = slope(wide)
    assert (widened > 5e-3).all()
    torch.testing.assert_close(widened, slope(warp_catmull_rom(blurred, flow)) / 2)


def test_flow_gradient_blur_is_for_training_only():
    """Same outputs, other gradients; without gradients no frame is blurred."""
    a, b = small(BSPLINE9), small(BSPLINE9, flow_gradient_blur=2.0)
    x = torch.rand(1, 9, 32, 64)
    grads = []
    for net in (a, b):
        out = net(x, torch.full((1, 1, 1, 1), 0.5), scale=SCALE)
        sum((m - x[:, 6:]).abs().mean() for m in out.merged).backward()
        grads.append(net.block4.lastconv[0].weight.grad)
    assert torch.isfinite(grads[1]).all() and not torch.allclose(*grads)
    with torch.no_grad():
        p, q = a(x[:, :6], scale=SCALE), b(x[:, :6], scale=SCALE)
        assert torch.equal(p.merged[-1], q.merged[-1]) and b.output_source(x[:, :3])[1] is None


@pytest.mark.parametrize(
    ('path', 'arch', 'message'),
    [
        (CONTROL, {'output_sampling': 'bilinear'}, 'output_sampling'),
        (CONTROL, {'output_kernel': 'bilinear'}, 'unknown output_kernel'),
        (CONFIGS / 'recipe_light_e3.toml', {'output_kernel': 'bspline9'}, 'output_kernel requires'),
        (CONFIGS / 'recipe_lowres_q4_bil.toml', {'output_kernel': 'bspline9'}, 'output_kernel req'),
        (
            CONFIGS / 'recipe_v4.25.lite.luma_input.feature_pyramid.toml',
            {'output_kernel': 'bspline9'},
            'output_kernel requires',
        ),
    ],
)
def test_unsupported_output_options_are_rejected(path, arch, message):
    recipe = load_recipe(path)
    recipe['arch'].update(arch)
    with pytest.raises(ValueError, match=message):
        build_flownet(recipe)
