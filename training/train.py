"""Practical-RIFE v4.25 training on HF Accelerate (torchrun launch, DDP, step-level resume)."""

import argparse
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import sys
import time
import tomllib

import numpy as np
import torch
from accelerate import Accelerator
from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter

from dataset import FrameDataset, MixSampler, parse_mix
from model.recipe import (
    COSINE,
    LR_SHAPES,
    cons_scale,
    load_recipe,
    plan_length,
    scheduled_learning_rate,
)
from model.review import TrainingReview
from model.train_loader import TrainingLoader
from model.trainer import WEIGHTS_NAME, Trainer
from model.trainer_fast import FastTrainer

CKPT_DIR = 'checkpoints'
LATEST = 'latest'
KEEP_CHECKPOINTS = 2
DEFAULT_EPOCHS = 100


# Config keys that may differ between a run and the checkpoint it branches from (--init_from).
SCHEDULE_KEYS = frozenset({'epoch_total', 'steps', 'extend_from_epoch', 'lr_shape'})


# Differences `--init_from_allow` can admit: the loss recipe (`loss`), the architecture options (`arch`; the weights are
# still loaded with strict keys and shapes), the training pyramids (`student_scale`) and the parallel layout.
RECIPE_ALLOW = ('loss', 'arch', 'student_scale', 'reduced_picture')
BRANCH_ALLOW = (*RECIPE_ALLOW, 'world_size', 'batch_size')


def without_allowed(config, allow):
    config = dict(config)
    for key in allow:
        if key in RECIPE_ALLOW:
            config['recipe'] = {k: v for k, v in config['recipe'].items() if k != key}
        else:
            config.pop(key, None)
    return config


def config_differences(source, current, allow=()):
    """{key: (source value, current value)} for the keys outside SCHEDULE_KEYS (and `allow`) that differ."""
    source, current = without_allowed(source, allow), without_allowed(current, allow)
    keys = (source.keys() | current.keys()) - SCHEDULE_KEYS
    return {
        k: (source.get(k), current.get(k)) for k in sorted(keys) if source.get(k) != current.get(k)
    }


TRAINERS = {'fast': FastTrainer, 'standard': Trainer}


class TrainState:
    """Loop counters saved with Accelerate's save_state; the schedule is a function of `step`.

    `branch` is set when the run started from another run's checkpoint: that checkpoint's path,
    epoch, step, state config and LR at that step (the start of a cooldown_1sqrt schedule).
    """

    def __init__(self, **config):
        self.config = config
        self.epoch = 0
        self.step = 0
        self.skipped_in_a_row = self.skipped_total = 0
        self.branch = None
        self._init_from = None

    def state_dict(self):
        return {k: v for k, v in vars(self).items() if not k.startswith('_')}

    def branch_from(self, path, allow=()):
        """Start fresh from the checkpoint at `path`: refuse a run that differs from it (outside the
        schedule and the `allow` keys), record the branch point, and make the next load_state_dict accept it."""
        found = [
            state
            for name in sorted(os.listdir(path))
            if re.fullmatch(r'custom_checkpoint_\d+\.pkl', name)
            for state in [
                torch.load(os.path.join(path, name), map_location='cpu', weights_only=True)
            ]
            if isinstance(state, dict) and 'config' in state and 'step_per_epoch' in state['config']
        ]
        if len(found) != 1:
            raise SystemExit(f'--init_from {path}: expected one TrainState, found {len(found)}')
        source = found[0]
        differences = config_differences(source['config'], self.config, allow)
        if differences:
            raise SystemExit(
                f'--init_from {path} differs from this run (key: (source, current)): {differences}'
            )
        self.branch = {
            'path': os.path.abspath(path),
            'epoch': source['epoch'],
            'step': source['step'],
            'config': source['config'],
            'lr': scheduled_learning_rate(source['config'], source['step'], source.get('branch')),
        }
        self._init_from = path

    def load_state_dict(self, state):
        previous = state['config']
        if self._init_from is not None:
            previous = self.config
        else:
            self.branch = state.get('branch')
        restart = self.config.get('extend_from_epoch')
        if restart and previous != self.config:
            # Only admit the terminal checkpoint of the explicitly named prior horizon.
            expected = {**self.config, 'epoch_total': restart}
            del expected['extend_from_epoch']
            if (
                self.config['epoch_total'] > restart
                and previous == expected
                and state['epoch'] == restart
                and state['step'] == restart * previous['step_per_epoch']
            ):
                previous = self.config
        if previous != self.config:
            raise SystemExit(
                f'checkpoint config {state["config"]} != current {self.config}; use a new --log_dir'
            )
        self.epoch = state['epoch']
        self.step = state['step']
        self.skipped_in_a_row = state.get('skipped_in_a_row', 0)
        self.skipped_total = state.get('skipped_total', 0)


def save_checkpoint(accelerator, state, progress=None):
    """Publish the complete checkpoint atomically after every rank finishes writing."""
    root = os.path.join(args.log_dir, CKPT_DIR)
    name = f'step_{state.step:08d}'
    tmp = os.path.join(root, name + '.tmp')
    accelerator.wait_for_everyone()
    if accelerator.is_main_process and os.path.exists(tmp):
        shutil.rmtree(tmp)
    accelerator.wait_for_everyone()
    accelerator.save_state(tmp)
    if progress is not None:
        torch.save(progress, os.path.join(tmp, f'progress_{accelerator.process_index}.pt'))
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        final = os.path.join(root, name)
        if os.path.exists(final):
            shutil.rmtree(final)
        os.replace(tmp, final)
        with open(os.path.join(root, LATEST + '.tmp'), 'w') as f:
            f.write(name + '\n')
        os.replace(os.path.join(root, LATEST + '.tmp'), os.path.join(root, LATEST))
        done = sorted(
            (d for d in os.listdir(root) if d.startswith('step_') and d[5:].isdecimal()),
            key=lambda d: int(d[5:]),
        )
        for old in done[:-KEEP_CHECKPOINTS] if not args.keep_all_checkpoints else ():
            shutil.rmtree(os.path.join(root, old))
        print(f'checkpoint {final} epoch={state.epoch} step={state.step}', flush=True)
    accelerator.wait_for_everyone()


def file_hash(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def archive_ema(epoch, step):
    """Keep a separate, atomically published EMA export for each completed epoch."""
    if args.ema_history_root:
        run = os.path.basename(os.path.abspath(args.log_dir))
        history = os.path.join(args.ema_history_root, run)
    else:
        history = os.path.join(args.log_dir, 'ema_history')
    os.makedirs(history, exist_ok=True)
    dest = os.path.join(history, f'epoch_{epoch:04d}_step_{step:08d}.pkl')
    tmp = dest + '.tmp'
    shutil.copyfile(os.path.join(args.log_dir, WEIGHTS_NAME), tmp)
    os.replace(tmp, dest)


def latest_checkpoint():
    marker = os.path.join(args.log_dir, CKPT_DIR, LATEST)
    if not os.path.exists(marker):
        return None
    with open(marker) as f:
        path = os.path.join(args.log_dir, CKPT_DIR, f.read().strip())
    if not os.path.isdir(path):
        raise SystemExit(f'{marker} names missing checkpoint {path}')
    return path


def require_rng_restored(path, rank):
    """Accelerate logs a failed RNG restore at info level and goes on; the run would then draw other pyramids and crops
    than the one it continues."""
    name = os.path.join(path, f'random_states_{rank}.pkl')
    if not os.path.isfile(name):
        raise SystemExit(f'{path} holds no RNG state for rank {rank}: the source ran fewer ranks')
    if (
        torch.load(name, map_location='cpu', weights_only=False)['random_state']
        != random.getstate()
    ):
        raise SystemExit(f'{name}: the RNG state was not restored')


def write_run_config(recipe, accelerator, branch=None):
    """Persist a fresh run or a successfully validated resume."""
    commit = subprocess.run(
        ['git', 'rev-parse', '--short', 'HEAD'],
        check=False,
        cwd=os.path.dirname(os.path.abspath(__file__)),
        capture_output=True,
        text=True,
    ).stdout.strip()
    settings = os.path.join(args.log_dir, 'run_config.json')
    with open(settings + '.tmp', 'w') as f:
        json.dump(
            {
                'args': vars(args),
                'recipe': recipe,
                'commit': commit,
                'world_size': accelerator.num_processes,
                'device': torch.cuda.get_device_name() if torch.cuda.is_available() else 'cpu',
                'cudnn_allow_tf32': torch.backends.cudnn.allow_tf32,
                'torch': torch.__version__,
                'branch': branch,
            },
            f,
            indent=1,
        )
    os.replace(settings + '.tmp', settings)


def pause_requested(accelerator, path):
    flag = accelerator.is_main_process and os.path.isfile(path)
    request = torch.tensor(int(flag), device=accelerator.device)
    return bool(accelerator.reduce(request, 'sum').item())


def manual_stop(accelerator):
    if not args.stop_file:
        return False
    request = torch.tensor(int(os.path.exists(args.stop_file)), device=accelerator.device)
    return bool(accelerator.reduce(request, 'sum').item())


def no_time_for_epoch(accelerator, epoch_seconds):
    """True on every rank if any rank expects the next epoch to end after --stop_at."""
    if args.stop_at <= 0:
        return False
    flag = torch.tensor(
        [float(time.time() + epoch_seconds >= args.stop_at)], device=accelerator.device
    )
    return bool(accelerator.reduce(flag, 'sum').item() > 0)


def launch_proxy(epoch, step, previous):
    """Start scripts/proxy_eval.py on --proxy_gpu for the newest flownet.pkl without blocking
    training; skipped while the previous proxy run is still going. Returns the running process."""
    if previous is not None and previous.poll() is None:
        print(f'proxy eval of epoch {epoch} skipped: previous run still going', flush=True)
        return previous
    out = os.path.join(args.log_dir, 'proxy', f'epoch_{epoch:03d}')
    os.makedirs(out, exist_ok=True)
    cmd = [
        sys.executable,
        os.path.join(os.path.dirname(os.path.abspath(__file__)), 'scripts', 'proxy_eval.py'),
        '--flownet',
        os.path.join(args.log_dir, 'flownet.pkl'),
        '--out',
        out,
        '--gpu',
        str(args.proxy_gpu),
        '--meta',
        json.dumps({'epoch': epoch, 'step': step}),
    ]
    if args.proxy_numa is not None:
        cmd += ['--numa', str(args.proxy_numa)]
    with open(os.path.join(out, 'launcher.log'), 'w') as log:
        return subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)


def to_batch(data, device):
    data_gpu, timestep, _ = data
    data_gpu = data_gpu.to(device, non_blocking=True) / 255.0
    return data_gpu[:, :6], data_gpu[:, 6:9], timestep.to(device, non_blocking=True)


def validation_generator(seed, epoch, previous_interval, terminal):
    if previous_interval is None or epoch % previous_interval == 0 or terminal:
        return None
    return torch.Generator().manual_seed(seed + epoch)


@torch.no_grad()
def evaluate(trainer, val_data, lpips_fn, milo_fn, accelerator, step, epoch, writer):
    """Held-out loss terms, PSNR and LPIPS(alex) of the EMA flow network, sharded over ranks. The scores of `--eval_blocks`
    are reported as `<metric>_block<i>`, those of the last block at `--eval_last_scales` as `<metric>_block<last>_scale<s>`."""
    start = time.time()
    names = None
    sums = None
    from model.eval_review import render_review, write_review

    blocks = tuple(args.eval_blocks)
    coarse_scales = trainer.recipe['student_scale']['default'][:-1]
    review_batches = []
    review_metrics = getattr(args, 'review_metrics', hasattr(val_data, 'dataset'))
    for data in val_data:
        imgs, gt, timestep = to_batch(data, accelerator.device)
        out, losses = trainer.evaluation_output(imgs, gt, timestep)
        pred, tea = out.merged[-1], out.teacher_merged[0]
        last = f'block{len(out.merged) - 1}'
        if any(i >= len(out.merged) - 1 for i in blocks):
            raise ValueError('--eval_blocks must select intermediate outputs')
        others = {f'block{i}': out.merged[i] for i in blocks}
        for s in args.eval_last_scales:
            rerun = trainer.ema_flownet(imgs, timestep, scale=[*coarse_scales, s])
            others[f'{last}_scale{s}'] = rerun.merged[-1]
        if names is None:
            names = list(losses)
            sums = torch.zeros(
                5 + len(names) + 3 * len(others), device=accelerator.device, dtype=torch.float64
            )
        b = gt.shape[0]
        mse = ((pred - gt) ** 2).mean((1, 2, 3))
        mse_tea = ((tea - gt) ** 2).mean((1, 2, 3))
        # Frames are BGR; LPIPS expects RGB in [-1, 1].
        lp = lpips_fn(pred.flip(1) * 2 - 1, gt.flip(1) * 2 - 1).flatten()
        milo = milo_fn([pred, *others.values()], gt, per_sample=True)
        psnr = -10 * torch.log10(mse)
        block_scores = {last: torch.stack((psnr, lp, milo[0]), dim=1)}
        sums[0] += b
        sums[1] += psnr.sum()
        sums[2] += (-10 * torch.log10(mse_tea)).sum()
        sums[3] += lp.sum()
        sums[4] += milo[0].double().sum()
        for j, k in enumerate(names):
            sums[5 + j] += losses[k].double() * b
        for j, (name, frame) in enumerate(others.items()):
            offset = 5 + len(names) + 3 * j
            mse_stage = ((frame - gt) ** 2).mean((1, 2, 3))
            psnr_stage = -10 * torch.log10(mse_stage)
            lp_stage = lpips_fn(frame.flip(1) * 2 - 1, gt.flip(1) * 2 - 1).flatten()
            sums[offset] += psnr_stage.sum()
            sums[offset + 1] += lp_stage.sum()
            sums[offset + 2] += milo[j + 1].double().sum()
            if j < len(blocks):  # the review set compares blocks of one pass
                block_scores[name] = torch.stack((psnr_stage, lp_stage, milo[j + 1]), dim=1)
        if review_metrics:
            packed = torch.stack(tuple(block_scores.values())).cpu()
            review_batches.append(
                (data[2].clone(), data[1].clone(), dict(zip(block_scores, packed, strict=True)))
            )
    sums = accelerator.reduce(sums, 'sum')
    if review_metrics and torch.distributed.is_initialized():
        gathered = [None] * accelerator.num_processes if accelerator.is_main_process else None
        torch.distributed.gather_object(review_batches, gathered)
    else:
        gathered = [review_batches]
    if not accelerator.is_main_process:
        return
    n = sums[0].item()
    metrics = {
        'step': step,
        'epoch': epoch,
        'n': int(n),
        'psnr': sums[1].item() / n,
        'psnr_teacher': sums[2].item() / n,
        'lpips_alex': sums[3].item() / n,
        'milo': sums[4].item() / n,
    }
    metrics.update({k: sums[5 + j].item() / n for j, k in enumerate(names)})
    for j, name in enumerate(others):
        offset = 5 + len(names) + 3 * j
        metrics[f'psnr_{name}'] = sums[offset].item() / n
        metrics[f'lpips_alex_{name}'] = sums[offset + 1].item() / n
        metrics[f'milo_{name}'] = sums[offset + 2].item() / n
    metrics['eval_time_s'] = time.time() - start
    if review_metrics:
        dataset = val_data.dataset
        if isinstance(dataset, Subset):
            dataset = dataset.dataset
        manifest = write_review(
            args.log_dir, epoch, step, dataset, (batch for rank in gathered for batch in rank)
        )
        publish_command = getattr(args, 'review_publish_command', None)
        if publish_command or getattr(args, 'review_render', False):
            from model.review import publish_in_background

            root = render_review(args.log_dir, trainer, dataset, manifest)
            if publish_command:
                publish_in_background(root, publish_command)
    metrics['wall_time'] = time.time()
    print('eval ' + json.dumps(metrics), flush=True)
    with open(os.path.join(args.log_dir, 'eval.jsonl'), 'a') as f:
        f.write(json.dumps(metrics) + '\n')
    for k, v in metrics.items():
        if k not in ('step', 'epoch', 'n', 'eval_time_s', 'wall_time'):
            writer.add_scalar(f'eval/{k}', v, step)


def train(trainer, accelerator, recipe):
    main = accelerator.is_main_process
    writer = SummaryWriter(os.path.join(args.log_dir, 'tensorboard')) if main else None
    mix = parse_mix(args.datasets)
    dataset = FrameDataset(
        args.train_root, mix, 'train', args.dataset_policies, sample_weights=args.sample_weights
    )
    sampler = MixSampler(
        dataset,
        mix,
        accelerator.process_index,
        accelerator.num_processes,
        args.seed,
        batch_size=args.batch_size if args.whole_batches else None,
    )
    train_data = TrainingLoader(
        dataset, sampler, args.batch_size, args.num_workers, recipe.get('reduced_picture')
    )
    step_per_epoch = len(train_data)
    epochs, total_steps = plan_length(args.epoch, args.steps, step_per_epoch)
    val_mix = parse_mix(args.val_datasets) if args.val_datasets else mix
    dataset_val = FrameDataset(
        args.train_root, val_mix, 'val', args.dataset_policies, args.val_size
    )
    shard = list(range(accelerator.process_index, len(dataset_val), accelerator.num_processes))
    val_data = DataLoader(
        Subset(dataset_val, shard),
        batch_size=args.val_batch_size,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    import lpips

    from model.milo import build_milo_metric

    milo_fn = build_milo_metric(accelerator.device)
    lpips_fn = lpips.LPIPS(net='alex', verbose=False).to(accelerator.device).eval()

    if args.extend_from_epoch and (
        args.steps is not None or not 0 < args.extend_from_epoch < epochs
    ):
        raise ValueError('--extend_from_epoch requires an epoch-based run with a later final epoch')
    state = TrainState(
        **({'extend_from_epoch': args.extend_from_epoch} if args.extend_from_epoch else {}),
        **({'lr_shape': args.lr_shape} if args.lr_shape != COSINE else {}),
        recipe=recipe,
        epoch_total=epochs,
        **({'steps': args.steps} if args.steps is not None else {}),
        **({'sample_weights': file_hash(args.sample_weights)} if args.sample_weights else {}),
        batch_size=args.batch_size,
        world_size=accelerator.num_processes,
        step_per_epoch=step_per_epoch,
        datasets=args.datasets,
        val_datasets=args.val_datasets,
        lr_peak=args.lr_peak,
        warmup_steps=args.warmup_steps,
        seed=args.seed,
        init_weights=args.init_weights,
        val_size=list(args.val_size),
    )
    accelerator.register_for_checkpointing(state)
    resume = latest_checkpoint()
    branching = resume is None and args.init_from is not None
    if branching:
        state.branch_from(args.init_from, args.init_from_allow)
        # Fail before loading if the schedule cannot start at the branch point.
        scheduled_learning_rate(state.config, state.branch['step'], state.branch)
        resume = args.init_from
    loader_state = None
    if resume is not None:
        # Restores student, AdamW moments, EMA weights, Python/NumPy/torch/CUDA RNG of every rank
        # and `state`. A branch (--init_from) reads the source checkpoint and never writes to it.
        accelerator.load_state(resume)
        require_rng_restored(resume, accelerator.process_index)
        if state.epoch < epochs and state.step != state.epoch * step_per_epoch:
            progress = torch.load(
                os.path.join(resume, f'progress_{accelerator.process_index}.pt'),
                map_location='cpu',
                weights_only=True,
            )
            loader_state = progress['loader']
            if progress['window'] is not None:
                trainer.window_stats = progress['window'].to(accelerator.device)
        if main:
            write_run_config(recipe, accelerator, state.branch)
            verb = 'branched from' if branching else 'resumed from'
            print(f'{verb} {resume} epoch={state.epoch} step={state.step}', flush=True)
    else:
        if args.extend_from_epoch:
            raise ValueError(
                '--extend_from_epoch requires the completed prior checkpoint in --log_dir'
            )
        if args.init_weights:
            trainer.load_weights(args.init_weights)
        evaluate(trainer, val_data, lpips_fn, milo_fn, accelerator, 0, 0, writer)
        if args.keep_all_checkpoints:
            if main:
                trainer.save_weights(args.log_dir)
                archive_ema(0, 0)
            save_checkpoint(accelerator, state)
    review = None
    if main and args.review_fixture and args.review_interval:
        review = TrainingReview(
            args.log_dir, args.review_fixture, args.review_interval, args.review_publish_command
        )
        if loader_state is None:
            review.snapshot(
                trainer.ema_flownet,
                accelerator.device,
                recipe['student_scale']['default'],
                state.epoch,
                state.step,
                state.epoch >= epochs,
            )
            review.publish()
    if state.epoch >= epochs:
        if main:
            print(f'training already complete ({epochs} epochs)', flush=True)
        return
    if args.stop_after_epoch and state.epoch >= args.stop_after_epoch:
        if main:
            print(f'epoch {state.epoch} is complete, --stop_after_epoch reached', flush=True)
        return
    step = state.step
    if main:
        print(
            f'training... {len(dataset)} train sequences, {len(dataset_val)} val, '
            f'{step_per_epoch} steps/epoch, {total_steps} steps',
            flush=True,
        )
    window_start = step_end = time.time()
    data_wait = 0.0
    pause_file = os.path.join(args.log_dir, 'PAUSE')
    window_steps = 0
    longest_epoch = 0.0
    proxy = None
    for epoch in range(state.epoch, epochs):
        # The newest checkpoint already holds this point, so stopping here loses nothing.
        if manual_stop(accelerator):
            if main:
                print(
                    f'stop requested before epoch {epoch}; latest checkpoint retained', flush=True
                )
            return
        if no_time_for_epoch(accelerator, longest_epoch):
            if main:
                print(
                    f'stopped before epoch {epoch}: next epoch (~{longest_epoch:.0f} s) would pass '
                    '--stop_at',
                    flush=True,
                )
            return
        epoch_start = time.time()
        offset = step - epoch * step_per_epoch
        if not 0 <= offset < step_per_epoch:
            raise ValueError(f'invalid offset {offset} for epoch {epoch}')
        pausing = False
        pictures = train_data.pictures(epoch)
        for data in train_data.epoch(epoch, offset, loader_state):
            data_wait += time.time() - step_end
            imgs, gt, timestep = to_batch(data, accelerator.device)
            # Each batch is trained together with its horizontal mirror (author's train.py).
            imgs = torch.cat((imgs, imgs.flip(-1)), 0)
            gt = torch.cat((gt, gt.flip(-1)), 0)
            timestep = torch.cat((timestep, timestep.flip(-1)), 0)
            lr = scheduled_learning_rate(state.config, step, state.branch)
            picture = pictures[step - epoch * step_per_epoch]
            _, info = trainer.update(imgs, gt, timestep, lr, cons_scale(recipe, step), picture)
            step += 1
            window_steps += 1
            if info['skipped'].item():
                state.skipped_in_a_row += 1
                state.skipped_total += 1
                print(
                    f'SKIPPED step {step} rank {accelerator.process_index}: non-finite gradient '
                    f'(grad_norm {info["grad_norm"].item()}, loss {info["total"].item()}); batch: '
                    + '; '.join(dataset.describe(s) for s in data[2]),
                    flush=True,
                )
                if state.skipped_in_a_row >= args.max_skipped_steps:
                    raise SystemExit(
                        f'{state.skipped_in_a_row} consecutive non-finite steps at step {step}: the '
                        'weights have diverged, resume from the last checkpoint'
                    )
            else:
                state.skipped_in_a_row = 0
            window = trainer.take_window_stats() if step % args.log_interval == 0 else None
            if step % args.log_interval == 0:
                vals = {k: v.item() for k, v in info.items() if k != 'skipped'}
                now = time.time()
                s_per_step = (now - window_start) / window_steps
                data_wait_per_step = data_wait / window_steps
                window_start, data_wait, window_steps = now, 0.0, 0
                if main:
                    row = {
                        'step': step,
                        'epoch': epoch,
                        'lr': lr,
                        's_per_step': s_per_step,
                        'data_wait_s_per_step': data_wait_per_step,
                        'max_mem_gb': torch.cuda.max_memory_allocated() / 2**30
                        if torch.cuda.is_available()
                        else 0.0,
                        **({'picture': picture} if 'reduced_picture' in recipe else {}),
                        **vals,
                        **window,
                        'skipped_total': state.skipped_total,
                    }
                    print('train ' + json.dumps(row), flush=True)
                    with open(os.path.join(args.log_dir, 'train.jsonl'), 'a') as f:
                        f.write(json.dumps(row) + '\n')
                    for k, v in vals.items():
                        writer.add_scalar(f'loss/{k}', v, step)
                    writer.add_scalar('learning_rate', lr, step)
            pausing = pause_requested(accelerator, pause_file)
            if pausing and step < min(total_steps, (epoch + 1) * step_per_epoch):
                state.epoch, state.step = epoch, step
                save_checkpoint(
                    accelerator,
                    state,
                    {
                        'loader': train_data.state_dict(),
                        'window': trainer.window_stats,
                    },
                )
                if main:
                    os.unlink(pause_file)
                    print(f'paused at epoch {epoch} step {step}', flush=True)
                    writer.close()
                return
            step_end = time.time()
            if step == total_steps:
                break
        stopping = manual_stop(accelerator)
        if (epoch + 1) % args.eval_interval == 0 or epoch + 1 == epochs or stopping:
            # Existing validation boundaries must advance the training RNG as before.
            # Additional evaluations use their own worker seed.
            val_data.generator = validation_generator(
                args.seed, epoch + 1, args.eval_rng_interval, epoch + 1 == epochs or stopping
            )
            evaluate(trainer, val_data, lpips_fn, milo_fn, accelerator, step, epoch + 1, writer)
        if main:
            trainer.save_weights(args.log_dir)
            archive_ema(epoch + 1, step)
            if args.proxy_gpu is not None:
                proxy = launch_proxy(epoch + 1, step, proxy)
        state.epoch, state.step = epoch + 1, step
        save_checkpoint(accelerator, state)
        if review:
            review.snapshot(
                trainer.ema_flownet,
                accelerator.device,
                recipe['student_scale']['default'],
                state.epoch,
                state.step,
                state.epoch == epochs or stopping,
            )
            review.publish()
        pausing = pausing or pause_requested(accelerator, pause_file)
        finished = bool(args.stop_after_epoch) and state.epoch >= args.stop_after_epoch
        if stopping or pausing or finished:
            if main:
                if pausing:
                    os.unlink(pause_file)
                print(
                    f'stopped at epoch {state.epoch} with checkpoint at step {state.step}',
                    flush=True,
                )
            break
        longest_epoch = max(longest_epoch, time.time() - epoch_start)
        window_start = step_end = time.time()
        data_wait = 0.0
        window_steps = 0
    if proxy is not None:
        proxy.wait()


def parse_args():
    root = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--config',
        default=None,
        help='TOML run config: top-level keys are the option names below (dashes as '
        'underscores); explicit command-line options override it',
    )
    parser.add_argument(
        '--epoch', type=int, help=f'whole training epochs (default for new runs: {DEFAULT_EPOCHS})'
    )
    parser.add_argument(
        '--steps',
        default=None,
        type=int,
        help='total optimizer steps (LR schedule length and stopping point); epochs are derived '
        'and the last one is partial, --epoch is then ignored (default: --epoch whole epochs)',
    )
    parser.add_argument(
        '--batch_size',
        default=8,
        type=int,
        help='per GPU; each batch is trained together with its mirror (2x)',
    )
    parser.add_argument(
        '--whole_batches',
        action='store_true',
        help="pad each rank's epoch list to a whole number of batches (no dropped samples); needed to match "
        'the steps per epoch of runs that were padded by a launcher',
    )
    parser.add_argument(
        '--datasets', default='vimeo_triplet', help='name[:weight],... (see dataset.py)'
    )
    parser.add_argument(
        '--sample_weights',
        help='JSON lines {"dataset", "seq", "weight"} with every training sequence: how often it is drawn relative to '
        'the others of its dataset, 0 = never; the draws per dataset stay those of --datasets. Checkpoints '
        'record the hash of the file (default: equally often)',
    )
    parser.add_argument(
        '--val_datasets',
        default=None,
        help='datasets whose val sequences are evaluated (names only); default: --datasets',
    )
    parser.add_argument(
        '--train_root', default=os.environ.get('RIFE_TRAIN_ROOT'), help='default: $RIFE_TRAIN_ROOT'
    )
    parser.add_argument(
        '--dataset_policies', default=os.path.join(root, 'configs', 'datasets.toml')
    )
    parser.add_argument('--recipe', default=os.path.join(root, 'configs', 'recipe_v4.25.toml'))
    parser.add_argument(
        '--init_weights', default=None, help='released flownet.pkl to start from (student and EMA)'
    )
    parser.add_argument(
        '--log_dir', default='train_log', help='checkpoints, tensorboard, eval.jsonl'
    )
    parser.add_argument(
        '--ema_history_root',
        default=os.environ.get('RIFE_EMA_HISTORY_ROOT'),
        help='store every epoch EMA under this root and the run name (default: log_dir/ema_history)',
    )
    parser.add_argument('--keep_all_checkpoints', action='store_true')
    parser.add_argument('--num_workers', default=8, type=int)
    parser.add_argument(
        '--review_interval',
        type=int,
        default=5,
        help='save aligned held-out frames at epoch zero, every N epochs and the final epoch; zero disables',
    )
    parser.add_argument(
        '--review_fixture',
        default=os.environ.get('RIFE_REVIEW_FIXTURE'),
        help='frame-review fixture directory with manifest.json and lossless GT frames',
    )
    parser.add_argument(
        '--review_publish_command',
        default=os.environ.get('RIFE_REVIEW_PUBLISH_COMMAND'),
        help='website importer receiving base64 tar on stdin (unset: local snapshots only)',
    )
    parser.add_argument('--eval_interval', default=1, type=int, help='evaluate every N epochs')
    parser.add_argument(
        '--eval_rng_interval',
        type=int,
        help='previous evaluation interval when resuming at a new cadence, to preserve training RNG',
    )
    parser.add_argument(
        '--eval_blocks',
        default=[],
        nargs='+',
        type=int,
        help='zero-based intermediate block indices to score alongside the final output',
    )
    parser.add_argument(
        '--eval_last_scales',
        default=[],
        nargs='+',
        type=int,
        help='also score the final output with the last block at these scales (the other blocks keep the default pyramid), '
        'for a network trained at several',
    )
    parser.add_argument(
        '--val_size',
        default=[256, 384],
        nargs=2,
        type=int,
        metavar=('H', 'W'),
        help='centre crop of held-out frames; multiples of 4 x the largest pyramid scale '
        '(128 for 4.25.lite)',
    )
    parser.add_argument('--val_batch_size', default=16, type=int)
    parser.add_argument('--log_interval', default=50, type=int, help='steps between train log rows')
    parser.add_argument(
        '--max_skipped_steps',
        default=8,
        type=int,
        help='stop after this many consecutive steps skipped for a non-finite gradient',
    )
    parser.add_argument(
        '--proxy_gpu',
        default=None,
        type=int,
        help='GPU for the per-epoch proxy benchmark (scripts/proxy_eval.py, separate '
        'process; needs VFI_BENCH_REPO and RIFE_WEIGHTS_ROOT); default: off',
    )
    parser.add_argument(
        '--proxy_numa', default=None, type=int, help='NUMA node to bind the proxy run to'
    )
    parser.add_argument(
        '--extend_from_epoch',
        default=0,
        type=int,
        help='resume a completed epoch horizon and restart the LR schedule at that boundary',
    )
    parser.add_argument(
        '--init_from',
        default=None,
        help='checkpoint directory of another run (e.g. <run>/checkpoints/step_00113360): start this '
        'fresh --log_dir from its full state (student, AdamW, EMAs, RNG, counters) and continue '
        "with this run's --epoch and --lr_shape by absolute step; refused unless recipe, datasets, "
        'seed, world size, batch size and steps per epoch match; ignored once --log_dir has a '
        'checkpoint',
    )
    parser.add_argument(
        '--init_from_allow',
        nargs='*',
        default=[],
        choices=BRANCH_ALLOW,
        help="differences from the --init_from run that are admitted: 'loss' (recipe [loss] table), "
        "'arch' (recipe [arch] table; weights still load strictly), 'student_scale', 'reduced_picture' (recipe tables), 'world_size' and 'batch_size' (the optimiser and EMA state do not depend on them)",
    )
    parser.add_argument(
        '--lr_shape',
        default=COSINE,
        choices=LR_SHAPES,
        help='cosine: warmup then cosine over --epoch (by absolute step); cooldown_1sqrt: from the '
        "--init_from step, the source run's LR there x (1 - sqrt(progress)), reaching 0 at --epoch",
    )
    parser.add_argument(
        '--stop_file',
        default=None,
        help='finish this epoch and save when this file exists; touch <log_dir>/PAUSE to pause after one step',
    )
    parser.add_argument(
        '--trainer',
        choices=sorted(TRAINERS),
        default='fast',
        help='fast: fp16-weight VGG and tensor-core Gram (needs Turing or newer); standard: VGG under fp16 '
        'autocast, fp32 Gram, public PyTorch APIs only, runs anywhere. Same objective, same checkpoints '
        '(docs/train_speed.md).',
    )
    parser.add_argument('--seed', default=1234, type=int)
    parser.add_argument(
        '--stop_after_epoch',
        default=0,
        type=int,
        help='exit 0 after completing this epoch (the schedule stays that of --epoch; 0 = run to the end)',
    )
    parser.add_argument(
        '--stop_at',
        default=0,
        type=float,
        help='unix time: exit 0 at the last epoch boundary before this (0 = never)',
    )
    parser.add_argument('--lr_peak', default=None, type=float, help='default: recipe optim.lr_peak')
    parser.add_argument(
        '--warmup_steps', default=None, type=int, help='default: recipe optim.warmup_steps'
    )
    config_path = parser.parse_known_args()[0].config
    if config_path is not None:
        with open(config_path, 'rb') as f:
            config = tomllib.load(f)
        unknown = set(config) - {a.dest for a in parser._actions}
        if unknown:
            parser.error(f'{config_path}: unknown options {sorted(unknown)}')
        parser.set_defaults(**config)
    args = parser.parse_args()
    if args.epoch is None:
        args.epoch = DEFAULT_EPOCHS
        # Preserve a previous default when resuming a run created before the default changed.
        settings = os.path.join(args.log_dir, 'run_config.json')
        if os.path.isfile(os.path.join(args.log_dir, CKPT_DIR, LATEST)) and os.path.isfile(
            settings
        ):
            with open(settings) as f:
                args.epoch = json.load(f)['args']['epoch']
    if any(i < 0 for i in args.eval_blocks) or len(set(args.eval_blocks)) != len(args.eval_blocks):
        parser.error('--eval_blocks must contain unique non-negative block numbers')
    if any(s < 1 for s in args.eval_last_scales) or len(set(args.eval_last_scales)) != len(
        args.eval_last_scales
    ):
        parser.error('--eval_last_scales must contain unique positive scales')
    if args.init_from is not None and args.extend_from_epoch:
        parser.error('--init_from and --extend_from_epoch are different restarts; pick one')
    if args.lr_shape != COSINE and args.init_from is None:
        parser.error(f'--lr_shape {args.lr_shape} needs --init_from (the cooldown start)')
    if args.eval_interval <= 0 or (
        args.eval_rng_interval is not None and args.eval_rng_interval <= 0
    ):
        parser.error('evaluation intervals must be positive')
    if args.review_interval < 0:
        parser.error('--review_interval must be nonnegative')
    if args.train_root is None:
        parser.error('--train_root or RIFE_TRAIN_ROOT is required')
    return args


if __name__ == '__main__':
    args = parse_args()
    recipe = load_recipe(args.recipe)
    multiple = 4 * max(
        max(recipe['student_scale']['default']),
        *(max(sc) for _, sc in recipe['student_scale']['alternatives']),
    )
    if any(v % multiple for v in args.val_size):
        raise SystemExit(
            f'--val_size {args.val_size} must be multiples of {multiple} for this recipe'
        )
    args.lr_peak = recipe['optim']['lr_peak'] if args.lr_peak is None else args.lr_peak
    args.warmup_steps = (
        recipe['optim']['warmup_steps'] if args.warmup_steps is None else args.warmup_steps
    )
    # Accelerate reads the torchrun rank layout and creates the process group.
    # A network whose shared level count varies per step leaves a parameter unused in some steps (DDP needs the search).
    accelerator = Accelerator()
    if accelerator.num_processes != int(os.environ.get('WORLD_SIZE', '1')):
        raise SystemExit(
            f'Accelerate sees {accelerator.num_processes} processes, torchrun started '
            f'{os.environ.get("WORLD_SIZE")}: {accelerator.state.distributed_type}'
        )
    os.makedirs(args.log_dir, exist_ok=True)
    if accelerator.is_main_process and latest_checkpoint() is None and args.init_from is None:
        write_run_config(recipe, accelerator)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = True
    trainer = TRAINERS[args.trainer](recipe, accelerator)
    train(trainer, accelerator, recipe)
    accelerator.end_training()
