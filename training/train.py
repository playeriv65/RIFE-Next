import os
import cv2
import math
import time
import torch
import torch.distributed as dist
import numpy as np
import random
import argparse
import json
import shutil

from accelerate import Accelerator
from model.RIFE import Model
from dataset import *
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data.distributed import DistributedSampler

CKPT_DIR = 'checkpoints'
LATEST = 'latest'
KEEP_CHECKPOINTS = 2


class TrainState:
    """Loop counters saved with Accelerate's save_state; the schedule is a function of `step`."""

    def __init__(self, **config):
        self.config = config
        self.epoch = 0
        self.step = 0
        self.nr_eval = 0

    def state_dict(self):
        return {'config': self.config, 'epoch': self.epoch, 'step': self.step,
                'nr_eval': self.nr_eval}

    def load_state_dict(self, state):
        if state['config'] != self.config:
            raise SystemExit(f"checkpoint config {state['config']} != current {self.config}; "
                             'use a new --log_dir')
        self.epoch = state['epoch']
        self.step = state['step']
        self.nr_eval = state['nr_eval']


def save_checkpoint(accelerator, state):
    """Write <log_dir>/checkpoints/step_N atomically, then point `latest` at it.

    Called only at epoch boundaries, before the next DataLoader iterator draws its seed from the
    torch RNG, so a resumed run continues bit-for-bit like an uninterrupted one.
    """
    root = os.path.join(args.log_dir, CKPT_DIR)
    name = f'step_{state.step:08d}'
    tmp = os.path.join(root, name + '.tmp')
    accelerator.wait_for_everyone()
    if accelerator.is_main_process and os.path.exists(tmp):
        shutil.rmtree(tmp)
    accelerator.wait_for_everyone()
    accelerator.save_state(tmp)
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        final = os.path.join(root, name)
        if os.path.exists(final):
            shutil.rmtree(final)
        os.replace(tmp, final)
        with open(os.path.join(root, LATEST + '.tmp'), 'w') as f:
            f.write(name + '\n')
        os.replace(os.path.join(root, LATEST + '.tmp'), os.path.join(root, LATEST))
        done = sorted(d for d in os.listdir(root) if d.startswith('step_') and not d.endswith('.tmp'))
        for old in done[:-KEEP_CHECKPOINTS]:
            shutil.rmtree(os.path.join(root, old))
        print(f'checkpoint {final} epoch={state.epoch} step={state.step}', flush=True)
    accelerator.wait_for_everyone()


def latest_checkpoint():
    marker = os.path.join(args.log_dir, CKPT_DIR, LATEST)
    if not os.path.exists(marker):
        return None
    with open(marker) as f:
        path = os.path.join(args.log_dir, CKPT_DIR, f.read().strip())
    if not os.path.isdir(path):
        raise SystemExit(f'{marker} names missing checkpoint {path}')
    return path


def no_time_for_epoch(accelerator, epoch_seconds):
    """True on every rank if any rank expects the next epoch to end after --stop_at."""
    if args.stop_at <= 0:
        return False
    flag = torch.tensor([float(time.time() + epoch_seconds >= args.stop_at)], device=accelerator.device)
    dist.all_reduce(flag, op=dist.ReduceOp.MAX)
    return bool(flag.item())

def get_learning_rate(step):
    """Linear warmup to --lr_max, then cosine annealing to --lr_min at the last step."""
    if step < args.warmup_steps:
        mul = step / float(args.warmup_steps)
        return args.lr_max * mul
    else:
        mul = np.cos((step - args.warmup_steps) / (args.epoch * args.step_per_epoch - float(args.warmup_steps)) * math.pi) * 0.5 + 0.5
        return (args.lr_max - args.lr_min) * mul + args.lr_min

def flow2rgb(flow_map_np):
    h, w, _ = flow_map_np.shape
    rgb_map = np.ones((h, w, 3)).astype(np.float32)
    normalized_flow_map = flow_map_np / (np.abs(flow_map_np).max())
    
    rgb_map[:, :, 0] += normalized_flow_map[:, :, 0]
    rgb_map[:, :, 1] -= 0.5 * (normalized_flow_map[:, :, 0] + normalized_flow_map[:, :, 1])
    rgb_map[:, :, 2] += normalized_flow_map[:, :, 1]
    return rgb_map.clip(0, 1)

def train(model, accelerator):
    local_rank = accelerator.process_index
    if local_rank == 0:
        writer = SummaryWriter(os.path.join(args.log_dir, 'train'))
        writer_val = SummaryWriter(os.path.join(args.log_dir, 'validate'))
    else:
        writer = None
        writer_val = None
    dataset = VimeoDataset('train', args.data_root, full_trainlist=args.full_trainlist)
    sampler = DistributedSampler(dataset)
    train_data = DataLoader(dataset, batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=True, drop_last=True, sampler=sampler)
    args.step_per_epoch = train_data.__len__()
    dataset_val = VimeoDataset('validation', args.data_root)
    val_data = DataLoader(dataset_val, batch_size=16, pin_memory=True, num_workers=args.num_workers)

    state = TrainState(epoch_total=args.epoch, batch_size=args.batch_size,
                       world_size=args.world_size, step_per_epoch=args.step_per_epoch,
                       mixed_precision=args.mixed_precision, lr_max=args.lr_max,
                       lr_min=args.lr_min, warmup_steps=args.warmup_steps,
                       weight_decay=args.weight_decay, full_trainlist=args.full_trainlist)
    accelerator.register_for_checkpointing(state)
    resume = latest_checkpoint()
    if resume is not None:
        # Restores flownet, AdamW moments, Python/NumPy/torch/CUDA RNG of every rank and `state`.
        accelerator.load_state(resume)
        if local_rank == 0:
            print(f'resumed from {resume} epoch={state.epoch} step={state.step}', flush=True)
    if state.epoch >= args.epoch:
        if local_rank == 0:
            print(f'training already complete ({args.epoch} epochs)', flush=True)
        return
    step = state.step
    nr_eval = state.nr_eval
    print('training...')
    time_stamp = time.time()
    longest_epoch = 0.0
    for epoch in range(state.epoch, args.epoch):
        # The newest checkpoint already holds this point, so stopping here loses nothing.
        if no_time_for_epoch(accelerator, longest_epoch):
            if local_rank == 0:
                print(f'stopped before epoch {epoch}: next epoch (~{longest_epoch:.0f} s) would pass '
                      '--stop_at', flush=True)
            return
        epoch_start = time.time()
        sampler.set_epoch(epoch)
        for i, data in enumerate(train_data):
            data_time_interval = time.time() - time_stamp
            time_stamp = time.time()
            data_gpu, timestep = data
            data_gpu = data_gpu.to(device, non_blocking=True) / 255.
            timestep = timestep.to(device, non_blocking=True)
            imgs = data_gpu[:, :6]
            gt = data_gpu[:, 6:9]
            learning_rate = get_learning_rate(step) * args.world_size / 4
            pred, info = model.update(imgs, gt, learning_rate, training=True) # pass timestep if you are training RIFEm
            train_time_interval = time.time() - time_stamp
            time_stamp = time.time()
            if step % 200 == 1 and local_rank == 0:
                writer.add_scalar('learning_rate', learning_rate, step)
                writer.add_scalar('loss/l1', info['loss_l1'], step)
                writer.add_scalar('loss/tea', info['loss_tea'], step)
                writer.add_scalar('loss/distill', info['loss_distill'], step)
            if step % 1000 == 1 and local_rank == 0:
                gt = (gt.permute(0, 2, 3, 1).detach().cpu().numpy() * 255).astype('uint8')
                mask = (torch.cat((info['mask'], info['mask_tea']), 3).permute(0, 2, 3, 1).detach().cpu().numpy() * 255).astype('uint8')
                pred = (pred.permute(0, 2, 3, 1).detach().cpu().numpy() * 255).astype('uint8')
                merged_img = (info['merged_tea'].permute(0, 2, 3, 1).detach().cpu().numpy() * 255).astype('uint8')
                flow0 = info['flow'].permute(0, 2, 3, 1).detach().cpu().numpy()
                flow1 = info['flow_tea'].permute(0, 2, 3, 1).detach().cpu().numpy()
                for i in range(5):
                    imgs = np.concatenate((merged_img[i], pred[i], gt[i]), 1)[:, :, ::-1]
                    writer.add_image(str(i) + '/img', imgs, step, dataformats='HWC')
                    writer.add_image(str(i) + '/flow', np.concatenate((flow2rgb(flow0[i]), flow2rgb(flow1[i])), 1), step, dataformats='HWC')
                    writer.add_image(str(i) + '/mask', mask[i], step, dataformats='HWC')
                writer.flush()
            if local_rank == 0:
                print('epoch:{} {}/{} time:{:.2f}+{:.2f} loss_l1:{:.4e}'.format(epoch, i, args.step_per_epoch, data_time_interval, train_time_interval, info['loss_l1']), flush=True)
            step += 1
        nr_eval += 1
        if nr_eval % args.eval_interval == 0:
            evaluate(model, val_data, step, local_rank, writer_val)
        model.save_model(args.log_dir, local_rank)
        state.epoch, state.step, state.nr_eval = epoch + 1, step, nr_eval
        save_checkpoint(accelerator, state)
        longest_epoch = max(longest_epoch, time.time() - epoch_start)

def evaluate(model, val_data, nr_eval, local_rank, writer_val):
    loss_l1_list = []
    loss_distill_list = []
    loss_tea_list = []
    psnr_list = []
    psnr_list_teacher = []
    time_stamp = time.time()
    for i, data in enumerate(val_data):
        data_gpu, timestep = data
        data_gpu = data_gpu.to(device, non_blocking=True) / 255.        
        imgs = data_gpu[:, :6]
        gt = data_gpu[:, 6:9]
        with torch.no_grad():
            pred, info = model.update(imgs, gt, training=False)
            merged_img = info['merged_tea']
        loss_l1_list.append(info['loss_l1'].cpu().numpy())
        loss_tea_list.append(info['loss_tea'].cpu().numpy())
        loss_distill_list.append(info['loss_distill'].cpu().numpy())
        for j in range(gt.shape[0]):
            psnr = -10 * math.log10(torch.mean((gt[j] - pred[j]) * (gt[j] - pred[j])).cpu().data)
            psnr_list.append(psnr)
            psnr = -10 * math.log10(torch.mean((merged_img[j] - gt[j]) * (merged_img[j] - gt[j])).cpu().data)
            psnr_list_teacher.append(psnr)
        gt = (gt.permute(0, 2, 3, 1).cpu().numpy() * 255).astype('uint8')
        pred = (pred.permute(0, 2, 3, 1).cpu().numpy() * 255).astype('uint8')
        merged_img = (merged_img.permute(0, 2, 3, 1).cpu().numpy() * 255).astype('uint8')
        flow0 = info['flow'].permute(0, 2, 3, 1).cpu().numpy()
        flow1 = info['flow_tea'].permute(0, 2, 3, 1).cpu().numpy()
        if i == 0 and local_rank == 0:
            for j in range(10):
                imgs = np.concatenate((merged_img[j], pred[j], gt[j]), 1)[:, :, ::-1]
                writer_val.add_image(str(j) + '/img', imgs.copy(), nr_eval, dataformats='HWC')
                writer_val.add_image(str(j) + '/flow', flow2rgb(flow0[j][:, :, ::-1]), nr_eval, dataformats='HWC')
    
    eval_time_interval = time.time() - time_stamp

    if local_rank != 0:
        return
    metrics = {
        'step': nr_eval,
        'loss_l1': float(np.mean(loss_l1_list)),
        'loss_tea': float(np.mean(loss_tea_list)),
        'loss_distill': float(np.mean(loss_distill_list)),
        'psnr': float(np.mean(psnr_list)),
        'psnr_teacher': float(np.mean(psnr_list_teacher)),
        'eval_time_s': eval_time_interval,
    }
    print('eval ' + json.dumps(metrics), flush=True)
    with open(os.path.join(args.log_dir, 'eval.jsonl'), 'a') as f:
        f.write(json.dumps(metrics) + '\n')
    for key in ('loss_l1', 'psnr', 'psnr_teacher'):
        writer_val.add_scalar(key, metrics[key], nr_eval)
        
if __name__ == "__main__":    
    parser = argparse.ArgumentParser()
    parser.add_argument('--epoch', default=300, type=int)
    parser.add_argument('--batch_size', default=16, type=int, help='minibatch size')
    parser.add_argument('--data_root', default=os.environ.get('RIFE_DATA_ROOT'), help='Vimeo90K triplet root (default: $RIFE_DATA_ROOT)')
    parser.add_argument('--log_dir', default='train_log', help='checkpoints, tensorboard and eval.jsonl')
    parser.add_argument('--num_workers', default=8, type=int)
    parser.add_argument('--eval_interval', default=5, type=int, help='evaluate every N epochs')
    parser.add_argument('--stop_at', default=0, type=float,
                        help='unix time: exit 0 at the last epoch boundary before this (0 = never)')
    parser.add_argument('--mixed_precision', default='no', choices=['no', 'fp16'],
                        help='no = upstream fp32; fp16 = autocast + GradScaler (changes numerics)')
    # Defaults are the upstream code; the paper (arXiv v12, Sec. 3.4) states lr 1e-4 -> 1e-5
    # without warmup, weight decay 1e-4 and the whole train list.
    parser.add_argument('--lr_max', default=3e-4, type=float, help='LR after warmup (for 4 GPUs)')
    parser.add_argument('--lr_min', default=3e-6, type=float, help='LR at the last step (for 4 GPUs)')
    parser.add_argument('--warmup_steps', default=2000, type=int, help='linear LR warmup steps')
    parser.add_argument('--weight_decay', default=1e-3, type=float, help='AdamW weight decay')
    parser.add_argument('--full_trainlist', action='store_true',
                        help='train on all of tri_trainlist.txt; validation still reads its last 5%%, '
                             'which then overlaps training')
    args = parser.parse_args()
    if args.data_root is None:
        parser.error('--data_root or RIFE_DATA_ROOT is required')
    # Accelerate reads the torchrun rank layout and creates the process group.
    accelerator = Accelerator(mixed_precision=args.mixed_precision)
    device = accelerator.device
    args.local_rank = accelerator.local_process_index
    args.world_size = accelerator.num_processes
    if args.world_size != int(os.environ.get('WORLD_SIZE', '1')):
        raise SystemExit(f"Accelerate sees {args.world_size} processes, torchrun started "
                         f"{os.environ.get('WORLD_SIZE')}: {accelerator.state.distributed_type}")
    os.makedirs(args.log_dir, exist_ok=True)
    seed = 1234
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True
    model = Model(accelerator=accelerator, weight_decay=args.weight_decay)
    train(model, accelerator)
    accelerator.end_training()
