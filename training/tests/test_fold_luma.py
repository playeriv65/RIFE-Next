"""`scripts/fold_luma.py`: the folded luma network equals the RGB network on gray pictures, and the files round-trip."""

import sys

import pytest
import torch

from model.factory import build_flownet
from model.recipe import load_recipe
from model.trainer import read_weights
from scripts import fold_luma

SCALE = (32, 16, 8, 4, 1)
LUMA = 'configs/recipe_v4.25.lite.luma_input.toml'


@pytest.fixture(scope='module')
def nets(tmp_path_factory):
    """(RGB network, luma network loaded from the folded file), random weights."""
    torch.manual_seed(0)
    rgb = build_flownet(load_recipe('configs/recipe_v4.25.lite.toml')).eval()
    luma = build_flownet(load_recipe(LUMA)).eval()
    source, out = (tmp_path_factory.mktemp('fold') / n for n in ('rgb.pkl', 'luma.pkl'))
    torch.save({'module.' + k: v for k, v in rgb.state_dict().items()}, source)
    argv, sys.argv = sys.argv, ['fold_luma.py', str(source), str(out), '--recipe', LUMA]
    try:
        fold_luma.main()
    finally:
        sys.argv = argv
    luma.load_state_dict(read_weights(out), strict=True)
    return rgb, luma


def frames(net, pair):
    with torch.no_grad():
        out = net(pair, 0.5, scale=SCALE)
    return torch.stack(out.merged), torch.stack(out.flow_list)


def test_equal_on_a_gray_pair_and_different_in_colour(nets):
    planes = torch.rand(2, 1, 128, 128)
    gray = torch.cat([planes[i : i + 1].repeat(1, 3, 1, 1) for i in range(2)], 1)
    for a, b in zip(*(frames(net, gray) for net in nets)):
        torch.testing.assert_close(a, b, rtol=0, atol=2e-5 * max(1.0, a.abs().max().item()))
    colour = torch.rand(1, 6, 128, 128)
    assert (frames(nets[0], colour)[1] - frames(nets[1], colour)[1]).abs().max() > 1e-3


def test_training_only_blocks_are_copied(nets):
    rgb, luma = (n.state_dict() for n in nets)
    kept = [k for k in luma if k.startswith(('teacher.', 'caltime.'))]
    assert kept and all(torch.equal(rgb[k], luma[k]) for k in kept)


def test_unrelated_shapes_are_refused():
    with pytest.raises(ValueError, match='does not fold'):
        fold_luma.fold({'a': torch.zeros(4, 7, 3, 3)}, {'a': torch.zeros(4, 6, 3, 3)})
