"""Resume the shuffled training stream without decoding previously consumed batches."""

import random
from dataclasses import dataclass
from itertools import islice

import numpy as np
import torch
from torch.utils.data import BatchSampler, DataLoader, default_collate, get_worker_info


@dataclass
class AugmentationState:
    """Keep pin_memory from traversing the 625 integers in Python's RNG state."""

    rng: tuple


def collate_training(samples):
    # FrameDataset uses Python random for all stochastic transformations. Capture
    # the state at the end of THIS batch, not after any prefetched batches.
    batch = default_collate(samples)
    return batch, AugmentationState(random.getstate()) if get_worker_info() else None


class ReducedPictures:
    """Which steps train the network on a reduced picture (`[reduced_picture]` of the recipe) and with which samples.

    With `probability` a step replaces its batch by `batch_fraction` of the samples with `crop` x `crop` windows at the stored size of the frames
    (sequences that are too small are left out); the network sees them reduced to one of `sizes`. All of it is a function of (seed, epoch, step in
    the epoch), the same on every rank and after a resume. The other steps keep their sequences and pyramid draws; their crops change, because the
    workers' augmentation streams run through all batches."""

    def __init__(self, dataset, sampler, batch_size, probability, crop, sizes, batch_fraction):
        self.sampler, self.crop, self.sizes = sampler, crop, sizes
        self.probability = probability
        self.batch = batch_size * batch_fraction
        if self.batch != int(self.batch) or self.batch < 1:
            raise ValueError(f'{batch_fraction} of batch {batch_size} is not a whole batch')
        self.batch = int(self.batch)
        self.keep = np.array([dataset.large_enough(i, crop) for i in range(len(dataset))])
        if not self.keep.any():
            raise ValueError(f'no training sequence holds {crop} x {crop} windows')

    def plan(self, epoch, steps):
        """[steps]: the size of the network's picture, 0 = an ordinary step."""
        rng = np.random.default_rng((self.sampler.seed, epoch, self.crop))
        sizes = rng.choice(self.sizes, steps)
        return np.where(rng.random(steps) < self.probability, sizes, 0)

    def batches(self, epoch, count):
        """This rank's batches of (entry, crop) for the first `count` reduced steps of an epoch."""
        s = self.sampler
        rng = np.random.default_rng((s.seed, epoch, self.crop, 1))
        need, parts = count * self.batch * s.world_size, []
        while sum(map(len, parts)) < need:
            parts.append(s.draw(rng, self.keep))
        order = np.concatenate(parts)[:need] if parts else np.empty(0, int)
        mine = order.reshape(count, self.batch, s.world_size)[:, :, s.rank]
        return [[(int(i), self.crop) for i in batch] for batch in mine]


class TrainingBatches(BatchSampler):
    """Seek by completed batches, preserving the original epoch length and shuffle."""

    offset = 0
    reduced = None

    def __iter__(self):
        batches = super().__iter__()
        if self.reduced is not None:
            batches = self.with_reduced(batches)
        return islice(batches, self.offset, None)

    def with_reduced(self, batches):
        epoch = self.sampler.epoch
        plan = self.reduced.plan(epoch, len(self))
        replacements = iter(self.reduced.batches(epoch, np.count_nonzero(plan)))
        for size, batch in zip(plan, batches, strict=True):
            yield next(replacements) if size else batch


@dataclass
class WorkerStreams:
    offset: int
    states: list

    def __call__(self, worker_id):
        # PyTorch dispatches batches round-robin, starting again at worker 0.
        original = (worker_id + self.offset) % len(self.states)
        if self.states[original] is None:
            random.seed(get_worker_info().seed - worker_id + original)
        else:
            random.setstate(self.states[original])


class TrainingLoader:
    def __init__(self, dataset, sampler, batch_size, num_workers, reduced_picture=None):
        """`reduced_picture`: the recipe's table for `ReducedPictures`."""
        self.batches = TrainingBatches(sampler, batch_size, drop_last=True)
        if reduced_picture is not None:
            self.batches.reduced = ReducedPictures(dataset, sampler, batch_size, **reduced_picture)
        self.loader = DataLoader(
            dataset,
            batch_sampler=self.batches,
            num_workers=num_workers,
            pin_memory=True,
            collate_fn=collate_training,
        )

    def __len__(self):
        return len(self.batches)

    def pictures(self, epoch):
        """Per step of an epoch the size of the network's picture, 0 = the crop itself."""
        reduced = self.batches.reduced
        return [0] * len(self) if reduced is None else reduced.plan(epoch, len(self)).tolist()

    def state_dict(self):
        return {'workers': self.states, 'seed_state': self.seed_state}

    def epoch(self, epoch, offset, saved):
        self.batches.sampler.set_epoch(epoch)
        self.batches.offset = offset
        workers = self.loader.num_workers
        if offset:
            self.states = saved['workers']
            if len(self.states) != workers:
                raise ValueError('mid-epoch resume requires the same --num_workers')
            self.seed_state = saved['seed_state']
            # Recreate the original worker base seed without advancing this rank's RNG.
            self.loader.generator = torch.Generator().set_state(self.seed_state)
            self.loader.worker_init_fn = WorkerStreams(offset, self.states) if workers else None
        else:
            self.states = [None] * workers
            self.seed_state = torch.get_rng_state()
            self.loader.generator = None
            self.loader.worker_init_fn = None
        for i, (batch, state) in enumerate(self.loader, offset):
            if state is not None:
                self.states[i % workers] = state.rng
            yield batch
