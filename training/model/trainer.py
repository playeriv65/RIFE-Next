"""Practical-RIFE v4.25 training step: losses, optimiser, EMA weights (author's model.py)."""

import os

import numpy as np
import torch
from torch.optim import AdamW

from model.factory import build_encoder, build_flownet
from model.milo import MILOLoss
from model.perceptual import build_perceptual
from model.ssim import SSIM
from model.vgg import VGGPerceptualLoss

WEIGHTS_NAME = 'flownet.pkl'


def soft_update(target, source, tau):
    for target_param, param in zip(target.parameters(), source.parameters()):
        target_param.data.copy_(target_param.data * (1.0 - tau) + param.data * tau)


def soft_update_foreach(targets, sources, tau):
    """`soft_update` on parameter lists: the same two multiplies and one add, in three kernels per dtype group."""
    with torch.no_grad():
        torch._foreach_mul_(targets, 1.0 - tau)
        torch._foreach_add_(targets, sources, alpha=tau)


def hard_update(target, source):
    for target_param, param in zip(target.parameters(), source.parameters()):
        target_param.data.copy_(param.data)


def read_weights(path):
    """Released `flownet.pkl` -> state dict without the DDP `module.` prefix (strict keys)."""
    state = torch.load(path, map_location='cpu', weights_only=True)
    if not all(k.startswith('module.') for k in state):
        raise ValueError(f'{path}: expected DDP-style keys with a `module.` prefix')
    return {k[len('module.') :]: v for k, v in state.items()}


class FusedAdamW(AdamW):
    """AdamW with the fused kernel, checkpoint-compatible with the plain AdamW in both directions: `state_dict` writes
    `fused: None` as AdamW does, and `load_state_dict` sets it True before loading, so the `step` tensors are placed
    as the fused kernel needs."""

    def __init__(self, params, **kwargs):
        super().__init__(params, fused=True, **kwargs)

    def state_dict(self):
        state = super().state_dict()
        state['param_groups'] = [{**group, 'fused': None} for group in state['param_groups']]
        return state

    def load_state_dict(self, state_dict):
        groups = [{**group, 'fused': True} for group in state_dict['param_groups']]
        super().load_state_dict({**state_dict, 'param_groups': groups})


class Trainer:
    """Student `wrapped_student` (trained, DDP), EMA copies `ema_flownet` / `ema_encoder`."""

    vgg_class = VGGPerceptualLoss

    def __init__(self, recipe, accelerator):
        self.recipe = recipe
        self.accelerator = accelerator
        self.device = accelerator.device
        opt = recipe['optim']
        loss = recipe['loss']
        student = build_flownet(recipe)
        optimizer = self.build_optimizer(student.parameters(), opt['weight_decay'])
        self.wrapped_student, self.optimizer = accelerator.prepare(student, optimizer)
        self.ema_flownet = build_flownet(recipe).to(self.device)
        self.ema_encoder = build_encoder(recipe).to(self.device)
        for module in (self.ema_flownet, self.ema_encoder):
            module.requires_grad_(False)
        self.ssim = SSIM(loss['ssim_window'], loss['ssim_stride']).to(self.device)
        self.milo = MILOLoss(loss['milo'], self.device) if 'milo' in loss else None
        if self.milo is None:
            self.vgg = self.build_perceptual(loss).to(self.device)
        self.sync_ema()
        self.window_stats = None
        accelerator.register_for_checkpointing(self.ema_flownet, self.ema_encoder)
        # The loss arithmetic is dozens of small element-wise kernels; compiled it fuses into a few (same values up to
        # fp32 rounding). Evaluation, CPU and the MILO loss (CUDA-graph scorer) keep the eager `losses`.
        compiled = self.device.type == 'cuda' and self.milo is None
        self.losses_train = torch.compile(self.losses) if compiled else self.losses
        self.ema_params = (
            [*self.ema_encoder.parameters(), *self.ema_flownet.parameters()],
            [*self.student.encode.parameters(), *self.student.parameters()],
        )

    @staticmethod
    def build_optimizer(parameters, weight_decay):
        return FusedAdamW(parameters, lr=1e-6, weight_decay=weight_decay)

    @classmethod
    def build_perceptual(cls, loss):
        """The loss module of `[loss.perceptual]`, by default VGG19 feature L1 + Gram with `vgg_weights`."""
        options = loss.get('perceptual', {'kind': 'vgg19'})
        return build_perceptual(options, loss['vgg_indices'], loss['vgg_weights'], cls.vgg_class)

    @property
    def student(self):
        return self.accelerator.unwrap_model(self.wrapped_student)

    def sync_ema(self):
        hard_update(self.ema_flownet, self.student)
        hard_update(self.ema_encoder, self.student.encode)

    def load_weights(self, path):
        """Start from released weights: student and EMA both take them (strict key match)."""
        self.student.load_state_dict(read_weights(path), strict=True)
        self.sync_ema()

    def save_weights(self, directory):
        """Write the EMA flow network as `flownet.pkl` in the released (DDP-prefixed) format."""
        state = {'module.' + k: v for k, v in self.ema_flownet.state_dict().items()}
        tmp = os.path.join(directory, WEIGHTS_NAME + '.tmp')
        torch.save(state, tmp)
        os.replace(tmp, os.path.join(directory, WEIGHTS_NAME))

    def encoder_losses(self, predictions, target):
        """Feature L1 of every prediction through the EMA encoder: one batched pass, the target's features once."""
        n = target.shape[0]
        features = self.ema_encoder(torch.cat((*predictions, target), 0), feat=True)
        return [
            sum((f[j * n : (j + 1) * n] - f[-n:].detach()).abs().mean() for f in features)
            for j in range(len(predictions))
        ]

    def losses(self, out, gt, cons_scale=1.0):
        """All loss terms of one forward with gt (dict of scalar tensors; `total` is what is
        minimised)."""
        cfg = self.recipe['loss']
        loss_l1 = 0
        for i in range(len(out.merged)):
            loss_l1 *= cfg['l1_decay']
            loss_l1 += (out.merged[i] - gt).abs().mean()
        loss_l1 *= cfg['l1_weight']
        loss_tea = (
            (out.teacher_merged[0] - gt).abs().mean() + (out.teacher_merged[1] - gt).abs().mean()
        ) * cfg['teacher_weight']
        loss_cons = (
            out.loss_cons * cons_scale
            + ((out.flow_list[-1] ** 2 + 1e-6).sum(1) ** 0.5).mean() * cfg['flow_magnitude_weight']
        )
        loss_encode = 0
        encoded = self.encoder_losses([*out.merged, *out.teacher_merged], gt)
        for i in range(len(out.merged)):
            loss_encode *= cfg['encode_decay']
            loss_encode += encoded[i]
        loss_encode += encoded[-2] + encoded[-1]
        loss_encode *= cfg['encode_weight']
        auxiliary = cfg.get('aux_perceptual_blocks', ())
        blocks = [*auxiliary, len(out.merged) - 1]
        if len(set(blocks)) != len(blocks) or any(i < 0 or i >= len(out.merged) for i in blocks):
            raise ValueError(f'invalid auxiliary perceptual blocks {auxiliary}')
        if 'milo' in cfg:
            scores = self.milo([out.merged[i] for i in blocks], gt)
            perceptual = dict(zip(blocks, scores))
            final_terms = {'loss_milo': scores[-1]}
            feature_loss = scores[-1] + loss_encode
        else:
            perceptual = {}
            if auxiliary:
                reference = self.vgg.reference(gt)
                (vgg, gram), *aux = self.vgg.compare_many(
                    [out.merged[-1], *(out.merged[i] for i in auxiliary)], reference
                )
                for i, terms in zip(auxiliary, aux):
                    perceptual[i] = sum(terms)
            else:
                vgg, gram = self.vgg(out.merged[-1], gt)
            final_terms = {'loss_vgg': vgg, 'loss_gram': gram}
            feature_loss = vgg + loss_encode + gram
        loss_ssim = -self.ssim(out.merged[-1], gt) * cfg['ssim_weight']
        aux_terms = {}
        for i in auxiliary:
            score = perceptual[i]
            if cfg.get('aux_perceptual_ssim', True):
                score = score - self.ssim(out.merged[i], gt) * cfg['ssim_weight']
            aux_terms[i] = score * cfg['aux_perceptual_weight']
        total = feature_loss + loss_tea + loss_cons + loss_l1 + loss_ssim + out.loss_time
        if aux_terms:
            total = total + sum(aux_terms.values())
        return {
            'total': total,
            'loss_l1': loss_l1,
            'loss_tea': loss_tea,
            'loss_encode': loss_encode,
            **final_terms,
            'loss_cons': loss_cons,
            'loss_time': out.loss_time,
            'loss_ssim': loss_ssim,
            **{f'loss_aux_block{i}': value for i, value in aux_terms.items()},
        }

    def train_losses(self, out, gt, cons_scale):
        # A tensor, so the compiled losses do not recompile while the consistency weight ramps.
        return self.losses_train(out, gt, torch.as_tensor(cons_scale, device=self.device))

    def update_ema(self, tau):
        soft_update_foreach(*self.ema_params, tau)

    def draw_scale(self):
        """One uniform draw from the global NumPy RNG (its state is checkpointed per rank)."""
        cfg = self.recipe['student_scale']
        p = np.random.uniform(0, 1)
        acc = 0.0
        for prob, scale in cfg['alternatives']:
            acc += prob
            if p < acc:
                return scale
        return cfg['default']

    def draw_extra(self):
        """Number of shared coarse levels of this step (`[arch] train_extra`, uniform), from the global NumPy RNG."""
        choices = self.recipe['arch']['train_extra']
        return int(choices[np.random.randint(len(choices))])

    def update(self, imgs, gt, timestep, learning_rate, cons_scale=1.0):
        """One optimiser step on a batch (imgs = cat(img0, img1), timestep shape [B,1,1,1])."""
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = learning_rate
        self.wrapped_student.train()
        scale = self.draw_scale()
        use_pred_time = bool(
            np.random.uniform(0, 1) < self.recipe['student_scale']['pred_time_prob']
        )
        extra = {'n_extra': self.draw_extra()} if 'train_extra' in self.recipe['arch'] else {}
        out = self.wrapped_student(
            torch.cat((imgs, gt), 1), timestep, scale=scale, use_pred_time=use_pred_time, **extra
        )
        losses = self.train_losses(out, gt, cons_scale)
        self.optimizer.zero_grad()
        self.accelerator.backward(losses['total'])
        grad_norm = self.accelerator.clip_grad_norm_(
            self.wrapped_student.parameters(), self.recipe['optim']['grad_clip']
        )
        # DDP all-reduces the gradients, so every rank sees the same norm and skips together. A
        # non-finite gradient would turn the weights and both EMA copies into NaN for good.
        skipped = ~torch.isfinite(grad_norm)
        if skipped.item():
            self.optimizer.zero_grad()
        else:
            self.optimizer.step()
            tau = self.recipe['optim']['ema_tau']
            self.update_ema(tau)
        flow_abs_max = torch.stack([f.detach().abs().max() for f in out.flow_list]).max()
        self.add_window_stats(grad_norm.detach(), flow_abs_max, skipped)
        info = {k: v.detach() for k, v in losses.items()}
        return out.merged[-1], {**info, 'grad_norm': grad_norm.detach(), 'skipped': skipped}

    def add_window_stats(self, grad_norm, flow_abs_max, skipped):
        """Accumulate max grad norm, max |flow| (pixels, any level) and skipped steps over the steps
        since the last `take_window_stats`."""
        new = torch.stack([grad_norm.float(), flow_abs_max.float(), skipped.float()])
        old = self.window_stats
        if old is not None:
            new = torch.stack(
                [torch.maximum(old[0], new[0]), torch.maximum(old[1], new[1]), old[2] + new[2]]
            )
        self.window_stats = new

    def take_window_stats(self):
        values = self.window_stats.tolist()
        self.window_stats = None
        return dict(zip(('grad_norm_max', 'flow_abs_max', 'skipped_window'), values))

    @torch.no_grad()
    def evaluate_batch(self, imgs, gt, timestep, scale=None):
        """Held-out pass of the EMA flow network (the released weights): fixed pyramid, true
        timestep, same loss terms as training. Returns (student prediction, teacher prediction, losses)."""
        out, losses = self.evaluation_output(imgs, gt, timestep, scale)
        return out.merged[-1], out.teacher_merged[0], losses

    @torch.no_grad()
    def evaluation_output(self, imgs, gt, timestep, scale=None):
        self.ema_flownet.eval()
        scale = self.recipe['student_scale']['default'] if scale is None else scale
        out = self.ema_flownet(torch.cat((imgs, gt), 1), timestep, scale=scale, use_pred_time=False)
        losses = self.losses(out, gt)
        return out, losses
