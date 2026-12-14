"""Resume the shuffled training stream without decoding previously consumed batches."""

import random
from dataclasses import dataclass
from itertools import islice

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


class TrainingBatches(BatchSampler):
    """Seek by completed batches, preserving the original epoch length and shuffle."""

    offset = 0

    def __iter__(self):
        return islice(super().__iter__(), self.offset, None)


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
    def __init__(self, dataset, sampler, batch_size, num_workers):
        self.batches = TrainingBatches(sampler, batch_size, drop_last=True)
        self.loader = DataLoader(
            dataset,
            batch_sampler=self.batches,
            num_workers=num_workers,
            pin_memory=True,
            collate_fn=collate_training,
        )

    def __len__(self):
        return len(self.batches)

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
