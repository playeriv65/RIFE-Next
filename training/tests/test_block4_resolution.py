"""Block 4 with less work at full resolution: output on the 1/4 grid (`arch.block4_output_stride`), only the images in a full-resolution stem
(`arch.block4_image_stem`), half-resolution Encoder features (`arch.feature_stride`), and the conversion of a checkpoint to them."""

from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from model.factory import build_encoder, build_flownet
from model.flownet import ImageStem
from model.recipe import load_recipe
from model.warplayer import (
    bspline9_coefficients,
    warp,
    warp_bspline,
    warp_half_resolution,
)
from scripts.expand_checkpoint import average_transposed, convert, convert_optimizer

CONFIGS = Path(__file__).resolve().parents[1] / 'configs'
FULL = CONFIGS / 'recipe_v4.25.lite.luma_input.bspline9.toml'
QUARTER = CONFIGS / 'recipe_v4.25.lite.luma_input.bspline9.block4_out4.toml'
LUMA_ONLY = CONFIGS / 'recipe_v4.25.lite.luma_input.bspline9.block4_luma_only.toml'
SCALE = (8, 4, 4, 2, 1)


def small(path, **arch):
    recipe = load_recipe(path)
    recipe['arch'].update(widths=[8] * 5, teacher_width=8, **arch)
    torch.manual_seed(0)
    return build_flownet(recipe)


def shallow():
    """4 ResConvs in block 4"""
    return small(LUMA_ONLY, depths=[8, 8, 8, 8, 4])


def converted(path, keep=None):
    """The network of `path` and the full-resolution one it is converted from."""
    net, full = shallow() if keep else small(path), small(FULL)
    net.load_state_dict(convert(full.state_dict(), net.state_dict(), keep)[0], strict=True)
    return net, full


@pytest.mark.parametrize('shuffle', [1, 4])
def test_converted_convolution_is_the_average_of_the_old_output(shuffle):
    old = nn.ConvTranspose2d(8, 4 * shuffle, 4, 2, 1).double()
    size = 2 if shuffle == 1 else 4
    x = torch.rand(2, 8, 5, 7, dtype=torch.float64)
    want = F.avg_pool2d(old(x) if shuffle == 1 else F.pixel_shuffle(old(x), 2), size)
    bias = old.bias.view(-1, shuffle).mean(1)
    got = F.conv2d(x, average_transposed(old.weight.detach(), shuffle), bias, padding=1)
    torch.testing.assert_close(got, want)


def test_quarter_output_uses_the_averaged_and_enlarged_maps():
    quarter, full = converted(QUARTER)
    x = torch.rand(1, 6, 64, 64)
    maps = []
    hook = full.block4.lastconv.register_forward_hook(lambda m, i, o: maps.append(o))
    with torch.no_grad():
        a, b = quarter(x, scale=SCALE), full(x, scale=SCALE)
        torch.testing.assert_close(a.merged[:4], b.merged[:4])
        low = F.interpolate(F.avg_pool2d(maps[0], 4), scale_factor=4, mode='bilinear')
        flow, mask = b.flow_list[3] + low[:, :4], torch.sigmoid(low[:, 4:5])
        c0, c1 = bspline9_coefficients(x[:, :3]), bspline9_coefficients(x[:, 3:])
        want = warp_bspline(c0, flow[:, :2]) * mask + warp_bspline(c1, flow[:, 2:]) * (1 - mask)
    hook.remove()
    torch.testing.assert_close(a.merged[4], want, atol=1e-5, rtol=0)
    assert not torch.allclose(a.merged[4], b.merged[4], atol=1e-3)


def test_image_stem_equals_the_old_stem_where_the_other_inputs_are_constant():
    net, full = converted(LUMA_ONLY)
    stem, old = net.block4.conv0[0], full.block4.conv0[0]
    assert isinstance(stem, ImageStem) and stem.images.weight.shape[1] == 2
    x = torch.cat((torch.rand(1, 2, 16, 24), torch.rand(1, 22, 1, 1).expand(1, 22, 16, 24)), 1)
    torch.testing.assert_close(stem(x)[..., 1:, 1:], old(x)[..., 1:, 1:])


def test_half_resolution_warp():
    """Zero flow enlarges bilinearly; a shift by whole small pixels moves the map; same values as warping an enlarged smooth map."""
    f = torch.rand(2, 4, 8, 12)
    up = F.interpolate(f, scale_factor=2, mode='bilinear', align_corners=False)
    flow = torch.zeros(2, 2, 16, 24)
    torch.testing.assert_close(warp_half_resolution(f, flow), up, atol=1e-5, rtol=0)
    flow[:, 0], flow[:, 1] = 4, -2
    torch.testing.assert_close(
        warp_half_resolution(f, flow)[..., 2:, :-4], up[..., :-2, 4:], atol=1e-5, rtol=0
    )
    ramp = (torch.arange(12.0) / 7).expand(1, 1, 8, 12)
    wide = F.interpolate(ramp, scale_factor=2, mode='bilinear', align_corners=False)
    flow = torch.full((1, 2, 16, 24), 0.3)
    inner = (..., slice(2, -2), slice(2, -4))
    torch.testing.assert_close(warp_half_resolution(ramp, flow)[inner], warp(wide, flow)[inner])


@pytest.mark.parametrize(('path', 'keep'), [(LUMA_ONLY, None), (LUMA_ONLY, (4, [0, 2, 3, 6]))])
def test_converted_network_trains(path, keep):
    net, full = converted(path, keep)
    x = torch.rand(1, 9, 64, 64)
    assert net.encode(x[:, :3]).shape == (1, 4, 32, 32)
    torch.testing.assert_close(
        net.encode(x[:, :3]), F.avg_pool2d(full.encode(x[:, :3]), 2), atol=1e-5, rtol=0
    )
    if keep:
        layers = zip(net.block4.convblock, (full.block4.convblock[k] for k in keep[1]), strict=True)
        assert all(torch.equal(a.conv.weight, b.conv.weight) for a, b in layers)
    out = net(x, torch.full((1, 1, 1, 1), 0.5), scale=SCALE)
    loss = sum((m - x[:, 6:]).abs().mean() for m in out.merged + out.teacher_merged)
    (loss + out.loss_cons + out.loss_time).backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in net.parameters())


def test_taken_over_tensors_keep_their_optimizer_state():
    net, full = shallow(), small(FULL)
    optimizer = torch.optim.AdamW(full.parameters(), lr=1e-3)
    for p in full.parameters():
        p.grad = torch.rand_like(p)
    optimizer.step()
    names, parameters = [k for k, _ in full.named_parameters()], dict(net.named_parameters())
    _, origin = convert(full.state_dict(), parameters, (4, [0, 2, 3, 6]))
    fitted = torch.optim.AdamW(net.parameters(), lr=1e-3)
    fitted.load_state_dict(convert_optimizer(optimizer.state_dict(), names, parameters, origin))
    old = dict(zip(names, full.parameters()))
    fresh = {k for k, p in parameters.items() if fitted.state[p]['step'] == 0}
    assert fresh == {
        'encode.cnn3.weight',
        'block4.conv0.0.images.weight',
        'block4.conv0.0.images.bias',
        'block4.conv0.0.maps.weight',
        'block4.lastconv.0.weight',
        'block4.lastconv.0.bias',
    }
    assert origin['block4.convblock.1.conv.weight'] == 'block4.convblock.2.conv.weight'
    for k, source in origin.items():
        got, want = fitted.state[parameters[k]]['exp_avg'], optimizer.state[old[source]]['exp_avg']
        assert torch.equal(got, want)


def test_conversion_refuses_what_it_has_no_rule_for():
    full = small(FULL).state_dict()
    with pytest.raises(ValueError, match='no rule'):
        convert(full, small(FULL).state_dict() | {
            'block0.conv0.0.0.weight': torch.zeros(1, 1, 3, 3)
        })  # fmt: skip
    with pytest.raises(ValueError, match='no such parameters'):
        convert(full, shallow().state_dict())


def test_ema_encoder_is_converted_too():
    recipe = load_recipe(LUMA_ONLY)
    old, new = build_encoder(load_recipe(FULL)), build_encoder(recipe)
    new.load_state_dict(convert(old.state_dict(), new.state_dict())[0], strict=True)
    x = torch.rand(1, 3, 32, 32)
    a, b = old(x, feat=True), new(x, feat=True)
    torch.testing.assert_close(b[:3], a[:3])
    torch.testing.assert_close(b[3], F.avg_pool2d(a[3], 2), atol=1e-5, rtol=0)


@pytest.mark.parametrize(
    ('arch', 'message'),
    [
        ({'block4_output_stride': 2}, 'no output stride'),
        ({'output_samples': [1, 1, 1, 1, 2]}, 'no output stride'),
        ({'feature_stride': 4}, 'feature_stride must be'),
        ({'cascade': 'level_res'}, 'full cascade'),
    ],
)
def test_unsupported_combinations_are_rejected(arch, message):
    with pytest.raises(ValueError, match=message):
        small(LUMA_ONLY, **arch)
