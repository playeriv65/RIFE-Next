"""Contracts of current-level refinement, intermediate supervision, and early inference exits."""

import sys

import pytest
import torch
from torch import nn

from model.flownet import FlowNetCascade, FlowNetOutput
from model.trainer import Trainer
from model.vgg import VGGPerceptualLoss
from train import parse_args

WIDTHS = (8, 8, 8, 8, 8)


def test_eval_blocks_cli(monkeypatch, capsys):
    args = ['train.py', '--train_root', '.']
    monkeypatch.setattr(sys, 'argv', args)
    assert parse_args().eval_blocks == []
    monkeypatch.setattr(sys, 'argv', [*args, '--eval_blocks', '2', '3'])
    assert parse_args().eval_blocks == [2, 3]
    monkeypatch.setattr(sys, 'argv', [*args, '--eval_blocks', '2', '2'])
    with pytest.raises(SystemExit, match='2'):
        parse_args()
    assert 'unique non-negative block numbers' in capsys.readouterr().err


def small_pair():
    x = torch.rand(1, 9, 32, 64, generator=torch.Generator().manual_seed(4))
    full = FlowNetCascade(WIDTHS, 8)
    levels = FlowNetCascade(WIDTHS, 8, cascade='level_res')
    levels.load_state_dict(full.state_dict(), strict=True)
    return x, full, levels


def test_level_res_matches_full_when_no_grids_change():
    x, full, levels = small_pair()
    with torch.no_grad():
        a = full(x, 0.3, scale=(1,) * 5)
        b = levels(x, 0.3, scale=(1,) * 5)
    for aa, bb in zip(
        a.merged + a.flow_list + a.teacher_merged, b.merged + b.flow_list + b.teacher_merged
    ):
        torch.testing.assert_close(aa, bb, rtol=0, atol=0)


def test_level_res_with_real_pyramid_and_truncated_inference():
    x, full, levels = small_pair()
    scale = (8, 4, 4, 2, 1)
    out = levels(x, 0.3, scale=scale, use_pred_time=True)
    assert all(f.shape == (1, 4, 32, 64) for f in out.flow_list)
    assert all(f.shape == (1, 3, 32, 64) for f in out.merged + out.teacher_merged)
    loss = out.loss_cons + out.loss_time + sum(f.mean() for f in out.merged + out.teacher_merged)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in levels.parameters())
    with torch.no_grad():
        for network in (full, levels):
            complete = network(x[:, :6], scale=scale)
            cut = network(x[:, :6], scale=scale, max_blocks=3)
            assert len(cut.merged) == 3
            torch.testing.assert_close(cut.merged[-1], complete.merged[2], rtol=0, atol=0)


def test_added_stage_supervision_has_gradient_only_at_selected_outputs():
    class ToyPerceptual(VGGPerceptualLoss):
        def __init__(self):
            nn.Module.__init__(self)
            self.layer_weights = [1.0]

        def features(self, x):
            return [x[:, :, ::2, ::2]]

    class ToyTrainer:
        def __init__(self):
            self.recipe = {
                'loss': {
                    'l1_decay': 0.8,
                    'l1_weight': 0.1,
                    'teacher_weight': 0.1,
                    'flow_magnitude_weight': 1e-5,
                    'encode_decay': 0.8,
                    'encode_weight': 0.1,
                    'ssim_weight': 0.1,
                }
            }
            self.vgg = ToyPerceptual()

        @staticmethod
        def ssim(x, y):
            return 1 - ((x - y) ** 2).mean()

        @staticmethod
        def encoder_losses(xs, y):
            return [(x - y).abs().mean() for x in xs]

    gt = torch.rand((1, 3, 8, 8))
    frames = [torch.rand_like(gt).requires_grad_() for _ in range(7)]
    zero = torch.tensor(0.0)
    out = FlowNetOutput(
        [torch.zeros((1, 4, 8, 8))] * 5, zero, frames[:5], frames[5:], [], zero, zero
    )
    trainer = ToyTrainer()
    base = Trainer.losses(trainer, out, gt)
    trainer.recipe['loss'].update(aux_perceptual_blocks=[2, 3], aux_perceptual_weight=0.25)
    aux = Trainer.losses(trainer, out, gt)
    for k in base.keys() - {'total'}:
        torch.testing.assert_close(base[k], aux[k], rtol=0, atol=0)
    extra = aux['loss_aux_block2'] + aux['loss_aux_block3']
    torch.testing.assert_close(aux['total'], base['total'] + extra, rtol=0, atol=0)
    grads = torch.autograd.grad(extra, frames, allow_unused=True)
    assert [i for i, g in enumerate(grads) if g is not None and g.abs().sum() > 0] == [2, 3]
    trainer.recipe['loss']['aux_perceptual_ssim'] = False
    no_aux_ssim = Trainer.losses(trainer, out, gt)
    for block in (2, 3):
        key = f'loss_aux_block{block}'
        torch.testing.assert_close(
            no_aux_ssim[key] - aux[key], 0.25 * 0.1 * trainer.ssim(frames[block], gt)
        )
    assert torch.equal(no_aux_ssim['loss_ssim'], base['loss_ssim'])
