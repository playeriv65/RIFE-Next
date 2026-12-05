"""Tiny synthetic datasets in the training layout (frames + index.jsonl) for CPU tests."""

import json
import os

import cv2
import numpy as np

POLICIES = """
[defaults]
crop = 64
mirror_pad_below = 64
min_mean_diff = 0.0
interp = "linear"
allow_repeat = false

[vimeo_triplet]
window = 3
resize = [{ p = 0.5, scale = [1.5, 2.0] }]

[seven]
window = 7
"""


def make_dataset(root, name, n_seq, n_frames, val=2, h=80, w=96, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_seq):
        seq = f's{i:03d}'
        os.makedirs(os.path.join(root, name, seq))
        base = rng.integers(0, 255, (h, w, 3), dtype=np.uint8)
        for k in range(n_frames):
            frame = np.roll(base, shift=3 * k, axis=1)
            cv2.imwrite(os.path.join(root, name, seq, f'{k:05d}.png'), frame)
        rows.append(
            {
                'seq': seq,
                'n': n_frames,
                'ext': 'png',
                'h': h,
                'w': w,
                'fps': None,
                'split': 'val' if i >= n_seq - val else 'train',
            }
        )
    with open(os.path.join(root, name, 'index.jsonl'), 'w') as f:
        f.writelines(json.dumps(row) + '\n' for row in rows)


def make_root(root, crop=64):
    """Datasets of frames a little larger than `crop` and a policy file cropping to it."""
    h, w = crop + 16, crop + 32
    make_dataset(root, 'vimeo_triplet', 12, 3, h=h, w=w)
    make_dataset(root, 'seven', 6, 7, h=h, w=w, seed=1)
    policies = os.path.join(root, 'datasets.toml')
    with open(policies, 'w') as f:
        f.write(
            POLICIES.replace('crop = 64', f'crop = {crop}').replace(
                'mirror_pad_below = 64', f'mirror_pad_below = {crop}'
            )
        )
    return policies
