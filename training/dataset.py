"""Training / validation reader for the Practical-RIFE v4.25 recipe.

Layout: `$RIFE_TRAIN_ROOT/<dataset>/<seq>/<00000>.<ext>` with one `index.jsonl` per dataset, one
JSON object per sequence:
    {"seq": "<relative dir>", "n": <frames>, "ext": "jpg"|"png", "h": H, "w": W,
     "fps": <float|null>, "split": "train"|"val"}
Sampling policy per dataset lives in configs/datasets.toml. Frames are decoded with cv2, so the
network sees BGR in [0, 255] (scaled to [0, 1] on the GPU), as in the author's training code.
"""

import json
import math
import os
import random
import tomllib

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

cv2.setNumThreads(1)
INTERP = {'cubic': cv2.INTER_CUBIC, 'linear': cv2.INTER_LINEAR}


def parse_mix(spec):
    """'vimeo_triplet:1,atd12k:2' -> {'vimeo_triplet': 1.0, 'atd12k': 2.0} (weight defaults to 1)."""
    mix = {}
    for item in spec.split(','):
        name, _, weight = item.strip().partition(':')
        if name in mix:
            raise ValueError(f'dataset {name} listed twice')
        mix[name] = float(weight) if weight else 1.0
    return mix


def read_index(root, name):
    path = os.path.join(root, name, 'index.jsonl')
    with open(path) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    for row in rows:
        if row['split'] not in ('train', 'val'):
            raise ValueError(f'{path}: bad split {row["split"]!r} in {row["seq"]}')
        if row['ext'] not in ('jpg', 'png'):
            raise ValueError(f'{path}: bad ext {row["ext"]!r} in {row["seq"]}')
    return rows


def read_sample_weights(path, names, entries):
    """Weight of every entry (dataset number, index row) from a JSON-lines file {"dataset", "seq", "weight"}: how often the sequence is
    drawn relative to the others of its dataset, 0 = never. Lines of datasets outside `names` are ignored."""
    weights = {}
    with open(path) as f:
        for row in map(json.loads, f):
            key = row['dataset'], row['seq']
            if key in weights:
                raise ValueError(f'{path}: {key} listed twice')
            if not (row['weight'] >= 0 and math.isfinite(row['weight'])):
                raise ValueError(f'{path}: bad weight {row["weight"]} of {key}')
            weights[key] = row['weight']
    keys = [(names[ds_id], row['seq']) for ds_id, row in entries]
    missing = [key for key in keys if key not in weights]
    if missing:
        raise ValueError(f'{path}: no weight for {len(missing)} of {len(keys)}: {missing[:3]}')
    return np.array([weights[key] for key in keys], dtype=np.float64)


class FrameDataset(Dataset):
    """`split='train'`: augmented crops; `split='val'`: deterministic centre crop of val_size.
    `sample_weights`: file of `read_sample_weights`, None = every sequence of a dataset is drawn equally often."""

    def __init__(self, root, mix, split, policies_path, val_size=(256, 448), sample_weights=None):
        with open(policies_path, 'rb') as f:
            policies = tomllib.load(f)
        self.defaults = policies['defaults']
        self.split = split
        self.root = root
        self.val_size = tuple(val_size)
        self.names = list(mix)
        self.policies, self.entries, self.dataset_of = [], [], []
        for ds_id, name in enumerate(self.names):
            if name not in policies:
                raise ValueError(f'no section [{name}] in {policies_path}')
            policy = {**self.defaults, **policies[name]}
            self.policies.append(policy)
            rows = [r for r in read_index(root, name) if r['split'] == split]
            if not rows:
                raise ValueError(f'dataset {name} has no {split} sequences')
            for row in rows:
                if row['n'] < min(3, policy['window']):
                    raise ValueError(
                        f'{name}/{row["seq"]}: needs at least 3 frames, has {row["n"]}'
                    )
                self.entries.append((ds_id, row))
                self.dataset_of.append(ds_id)
        self.sequence_weights = None
        if sample_weights is not None:
            self.sequence_weights = read_sample_weights(sample_weights, self.names, self.entries)
            totals = np.bincount(self.dataset_of, self.sequence_weights)
            if not totals.all():
                raise ValueError(f'{sample_weights}: a dataset has only zero weights: {totals}')

    def __len__(self):
        return len(self.entries)

    def read_frame(self, ds_id, row, k):
        path = os.path.join(self.root, self.names[ds_id], row['seq'], f'{k:05d}.{row["ext"]}')
        img = cv2.imread(path)
        if img is None:
            raise FileNotFoundError(path)
        return img

    def choose_frames(self, policy, n, training):
        """Three frame numbers (img0, gt, img1) and the timestep of gt."""
        window = min(policy['window'], n)
        start = random.randint(0, n - window) if training else (n - window) // 2
        if window == 3:
            ind = [0, 1, 2]
        elif training:
            while True:
                ind = sorted(
                    random.choices(range(window), k=3)
                    if policy['allow_repeat']
                    else random.sample(range(window), 3)
                )
                if ind[0] != ind[2]:
                    break
        else:
            ind = [0, window // 2, window - 1]
        return [start + i for i in ind], (ind[1] - ind[0]) / (ind[2] - ind[0])

    def resize(self, policy, imgs):
        p = random.uniform(0, 1)
        acc = 0.0
        for rule in policy.get('resize', []):
            acc += rule['p']
            if p < acc:
                if 'scale' in rule:
                    f = random.choice(rule['scale'])
                    h, w = imgs[0].shape[:2]
                    size = (int(w * f), int(h * f))
                else:
                    size = tuple(rule['size'])
                return [cv2.resize(im, size, interpolation=INTERP[policy['interp']]) for im in imgs]
        return imgs

    def crop(self, imgs, h, w):
        ih, iw = imgs[0].shape[:2]
        x = random.randint(0, ih - h)
        y = random.randint(0, iw - w)
        return [im[x : x + h, y : y + w] for im in imgs]

    def mirror_to(self, imgs, h, w):
        """Stack horizontally mirrored copies until the frame is at least h x w."""
        out = []
        for im in imgs:
            while im.shape[0] < h:
                im = np.concatenate((im, im[:, ::-1]), 0)
            while im.shape[1] < w:
                im = np.concatenate((im, im[::-1]), 1)
            out.append(im)
        return out

    @staticmethod
    def stack_below(imgs, reverse_channels):
        """The author's height padding: each frame with a copy of itself stacked below. His first
        attempt at a sample stacks the colour-channel reversal `img[:, :, ::-1]` (not a mirror); the
        attempts after a static pair stack the horizontal flip `img[:, ::-1, :]`."""
        return [
            np.concatenate((im, im[:, :, ::-1] if reverse_channels else im[:, ::-1, :]), 0)
            for im in imgs
        ]

    def large_enough(self, index, crop):
        """Whether a sequence holds `crop` x `crop` windows at its stored size."""
        row = self.entries[index][1]
        return min(row['h'], row['w']) >= crop

    def train_sample(self, index, native_crop=None):
        """`native_crop`: a window of that size from the frames as stored (no resize, no padding), only from sequences that hold it."""
        crop = native_crop or self.defaults['crop']
        for attempt in range(len(self.entries)):
            excluded = self.sequence_weights is not None and self.sequence_weights[index] == 0
            if excluded or (native_crop and not self.large_enough(index, native_crop)):
                index = (index + 1) % len(self.entries)
                continue
            ds_id, row = self.entries[index]
            policy = self.policies[ds_id]
            frames, timestep = self.choose_frames(policy, row['n'], True)
            imgs = [self.read_frame(ds_id, row, k) for k in frames]
            if native_crop is None:
                imgs = self.resize(policy, imgs)
                if imgs[0].shape[0] < policy['mirror_pad_below']:
                    imgs = self.stack_below(imgs, reverse_channels=attempt == 0)
                imgs = self.mirror_to(imgs, crop, crop)
            diff = np.abs(imgs[0].astype(np.int16) - imgs[2]).mean() / 255.0
            if diff >= policy['min_mean_diff']:
                break
            index = (index + 1) % len(self.entries)
        else:
            raise RuntimeError('every sequence is static')
        img0, gt, img1 = self.crop(imgs, crop, crop)
        if random.uniform(0, 1) < 0.5:
            img0, gt, img1 = img0[::-1], gt[::-1], img1[::-1]
        if random.uniform(0, 1) < 0.5:
            img0, gt, img1 = img0[:, ::-1], gt[:, ::-1], img1[:, ::-1]
        if random.uniform(0, 1) < 0.5:
            img0, img1 = img1, img0
            timestep = 1 - timestep
        return img0, gt, img1, timestep, [index, *frames]

    def val_sample(self, index):
        ds_id, row = self.entries[index]
        frames, timestep = self.choose_frames(self.policies[ds_id], row['n'], False)
        h, w = self.val_size
        imgs = self.mirror_to([self.read_frame(ds_id, row, k) for k in frames], h, w)
        top, left = (imgs[0].shape[0] - h) // 2, (imgs[0].shape[1] - w) // 2
        img0, gt, img1 = (im[top : top + h, left : left + w] for im in imgs)
        return img0, gt, img1, timestep, [index, *frames]

    def __getitem__(self, index):
        """`index`: an entry, or (entry, native crop) for `train_sample`."""
        if self.split == 'train':
            index, native_crop = index if isinstance(index, tuple) else (index, None)
            img0, gt, img1, timestep, sample = self.train_sample(index, native_crop)
        else:
            img0, gt, img1, timestep, sample = self.val_sample(index)
        img0, img1, gt = (torch.from_numpy(im.copy()).permute(2, 0, 1) for im in (img0, img1, gt))
        return (
            torch.cat((img0, img1, gt), 0),
            torch.tensor(timestep, dtype=torch.float32).reshape(1, 1, 1),
            torch.tensor(sample),
        )

    def describe(self, sample):
        """'dataset/sequence frames a,b,c' of one `sample` row [entry index, frame x3] (3rd item of
        `__getitem__`); the entry index is the one `train_sample` ended on after skipping static ones."""
        ds_id, row = self.entries[int(sample[0])]
        return (
            f'{self.names[ds_id]}/{row["seq"]} frames {",".join(str(int(k)) for k in sample[1:])}'
        )


class MixSampler(Sampler):
    """Per-epoch sample list of a weighted dataset mix, sharded over ranks.

    Dataset `d` with weight `w` contributes round(w * len(d)) draws per epoch: floor(w) full
    passes plus a random subset for the fraction. With `dataset.sequence_weights` the number of
    draws per dataset stays the same and they are shared out in proportion to the weights. The list
    depends only on (seed, epoch), so a resumed run sees the same samples as an uninterrupted one.
    """

    def __init__(self, dataset, weights, rank, world_size, seed, batch_size=None):
        self.batch_size = batch_size
        self.dataset_of = np.asarray(dataset.dataset_of)
        self.sequence_weights = dataset.sequence_weights
        self.weights = [weights[name] for name in dataset.names]
        self.rank, self.world_size, self.seed, self.epoch = rank, world_size, seed, 0
        counts = [int((self.dataset_of == d).sum()) for d in range(len(self.weights))]
        self.total = sum(round(w * c) for w, c in zip(self.weights, counts))

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        size = (self.total + self.world_size - 1) // self.world_size
        if self.batch_size:  # whole batches: the wrap-around padding below fills the last one
            size = (size + self.batch_size - 1) // self.batch_size * self.batch_size
        return size

    def draw(self, rng, keep=None):
        """Entries of one epoch's mix in random order; `keep` limits it to these entries."""
        parts = []
        for d, w in enumerate(self.weights):
            idx = np.flatnonzero(
                (self.dataset_of == d) if keep is None else (self.dataset_of == d) & keep
            )
            if self.sequence_weights is not None:
                parts.append(self.weighted_draws(rng, idx, round(w * len(idx))))
                continue
            extra = round(w * len(idx)) - int(w) * len(idx)
            parts.append(np.tile(idx, int(w)))
            if extra > 0:
                parts.append(rng.choice(idx, size=extra, replace=False))
        order = np.concatenate(parts)
        rng.shuffle(order)
        return order

    def weighted_draws(self, rng, idx, count):
        """`count` draws from `idx`, each entry its expected number of times rounded down or up (systematic sampling
        in a random order)."""
        idx = rng.permutation(idx)
        bounds = np.cumsum(self.sequence_weights[idx])
        bounds = np.floor(bounds * (count / bounds[-1]) + rng.random())
        bounds[-1] = count
        return np.repeat(idx, np.diff(bounds, prepend=0).astype(int))

    def __iter__(self):
        order = self.draw(np.random.default_rng((self.seed, self.epoch)))
        pad = len(self) * self.world_size - len(order)
        order = np.concatenate((order, order[:pad]))
        return iter(order[self.rank :: self.world_size].tolist())
